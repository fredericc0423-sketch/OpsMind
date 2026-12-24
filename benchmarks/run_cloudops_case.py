import os
import json
import asyncio
import re

from pathlib import Path
from time import perf_counter
from uuid import uuid4

from pydantic import BaseModel, Field

from langchain_core.messages import (
    AIMessage,
    SystemMessage,
    HumanMessage,
    ToolMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.prebuilt import ToolNode

from app.llm import get_llm
from app.cloudops_adapter import get_cloudops_adapter

from app.cloudops_contract import (
    build_contract_prompt,
    validate_diagnosis
)


MAX_TOOL_CALLS = 20
MAX_ABNORMAL_PODS = 3
MAX_AGENT_ROUNDS = 20
MAX_NO_PROGRESS = 2

AGENT_VARIANTS = {
    "v1_recorded",
    "dedup",
    "correction",
    "v2"
}

DEDUPE_TOOLS = {
    "DescribeResource",
    "GetClusterConfiguration",
    "GetErrorLogs",
    "GetAppYAML",
    "GetResources",
    "GetAlerts"
}


class StructuredOutputError(RuntimeError):
    pass


class Prediction(BaseModel):
    fault_object: str = Field(min_length=1)
    root_cause: str = Field(min_length=1)
    evidence: str = Field(min_length=1)


class Diagnosis(BaseModel):
    top_3_predictions: list[Prediction] = Field(
        min_length=1,
        max_length=3
    )


# 1. 工具调用签名

def tool_signature(call):

    return (
        call["name"],
        json.dumps(
            call.get("args", {}),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":")
        )
    )


# 2. 工具去重与预算控制

def select_calls(
    calls,
    completed_signatures,
    remaining,
    deduplicate
):

    accepted = []
    duplicates = []
    over_budget = []

    selected = set()

    for call in calls:

        signature = tool_signature(call)

        if (
            deduplicate
            and call["name"] in DEDUPE_TOOLS
            and (
                signature in completed_signatures
                or signature in selected
            )
        ):
            duplicates.append(call)

        elif len(accepted) >= remaining:

            over_budget.append(call)

        else:

            accepted.append(call)
            selected.add(signature)

    return accepted, duplicates, over_budget


# 3. 增量保存审计数据

def append_audit(path, event, **data):

    if path is None:
        return

    with Path(path).open(
        "a",
        encoding="utf-8"
    ) as handle:

        handle.write(
            json.dumps(
                {
                    "event": event,
                    **data
                },
                ensure_ascii=False
            ) + "\n"
        )

        handle.flush()
        os.fsync(handle.fileno())


def message_data(message):

    return message.model_dump(mode="json")


# 4. 工具调用次数

def count_calls(messages):

    return sum(
        len(getattr(message, "tool_calls", []))
        for message in messages
    )


# 5. 文本截断

def clip_text(text, limit):
    text = str(text)
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    marker = "\n[Content truncated]\n"
    if limit <= len(marker):
        return text[:limit]
    head = (limit - len(marker)) // 2
    tail = limit - len(marker) - head
    return text[:head] + marker + text[-tail:]


# 6. 统一工具返回格式

def observation_text(content):

    if isinstance(content, list):

        return "\n".join(
            observation_text(item)
            for item in content
        )

    if isinstance(content, dict):

        for key in (
            "text",
            "content",
            "output",
            "result"
        ):

            if key in content:
                return observation_text(
                    content[key]
                )

        return json.dumps(
            content,
            ensure_ascii=False
        )

    if isinstance(content, str):

        stripped = content.strip()

        if stripped.startswith(("{", "[")):

            try:
                return observation_text(
                    json.loads(stripped)
                )

            except json.JSONDecodeError:
                pass

    return str(content)


# 7. 筛选异常 Pod

def find_abnormal_pods(content):
    text = observation_text(content)
    abnormal_pods = []
    for line in text.splitlines():
        parts = line.split()
        # Accept ordinary and namespace-prefixed kubectl pod tables.
        for index in (1, 2):
            if len(parts) <= index + 2:
                continue
            match = re.fullmatch(r"(\d+)/(\d+)", parts[index])
            if not match:
                continue
            ready, total = map(int, match.groups())
            name = parts[index - 1]
            status = parts[index + 1]
            restart = re.match(r"^\d+", parts[index + 2])
            if restart is None:
                break
            if (
                ready < total
                or int(restart.group()) > 0
                or status != "Running"
            ) and name not in abnormal_pods:
                abnormal_pods.append(name)
            break
    return abnormal_pods


# 8. V1 证据收集方法

def collect_evidence(messages, limit=3500):

    observations = []

    for message in messages:

        if isinstance(message, ToolMessage):

            content = observation_text(
                message.content
            )

            observations.append(
                f"Tool: {message.name}\n"
                f"Status: {message.status}\n"
                f"Result:\n"
                f"{clip_text(content, 1800)}"
            )

    evidence = "\n\n".join(observations)

    return clip_text(evidence, limit)


# 9. V2 结构化证据记忆

def observation_kind(message):
    """Conservative cache eligibility; error responses are still evidence."""
    if getattr(message, "status", None) != "success":
        return "tool_error"

    def explicit_error(value):
        if isinstance(value, dict):
            if value.get("isError") is True or value.get("is_error") is True:
                return True
            if value.get("error") and not any(
                key in value for key in ("result", "output", "data")
            ):
                return True
            return any(
                explicit_error(value[key])
                for key in ("content", "result", "output")
                if key in value
            )
        if isinstance(value, list):
            return any(explicit_error(item) for item in value)
        if isinstance(value, str):
            value = value.strip()
            if value.startswith(("{", "[")):
                try:
                    return explicit_error(json.loads(value))
                except (ValueError, TypeError):
                    pass
        return False

    if explicit_error(message.content) or explicit_error(
        getattr(message, "artifact", None)
    ):
        return "tool_error"

    text = observation_text(message.content).strip()
    if not text:
        return "empty"
    # Do not classify arbitrary application log ERROR lines as tool failures.
    if re.match(
        r"(?i)^(?:error from server\b|error:\s|rpc error:\s|"
        r"failed to (?:execute|connect|retrieve|fetch)\b|"
        r"command execution failed\b)",
        text
    ):
        return "tool_error"
    return "success"


def collect_tool_ledger(messages):
    """Separate concise inventory, independent of observation clipping."""
    by_id = {
        call["id"]: call
        for message in messages
        for call in getattr(message, "tool_calls", [])
    }
    rows = {}
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        call = by_id.get(message.tool_call_id)
        if call is None:
            continue
        signature = tool_signature(call)
        status = observation_kind(message)
        rows.setdefault(signature, []).append(status)
    if not rows:
        return "No prior tool observations."
    return "\n".join(
        f"{name} args={clip_text(args, 1000)} | "
        f"observations={len(statuses)} | last={statuses[-1]} | "
        f"successful={'success' in statuses}"
        for (name, args), statuses in rows.items()
    )


def collect_memory(messages, limit):
    """Give MCP and runbook evidence separate character budgets."""
    calls = {
        call["id"]: call
        for message in messages
        for call in getattr(message, "tool_calls", [])
    }
    entries = []
    rag_entries = []
    seen = set()

    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        call = calls.get(message.tool_call_id)
        if call is None:
            continue
        sig = tool_signature(call)
        status = observation_kind(message)
        content = observation_text(message.content)
        if call["name"] == "search_runbook":
            if status == "success":
                rag_entries.append(content)
            else:
                entries.append((call, status, content))
            continue
        # Preserve differing observations and any error/retry history.
        identity = (sig, status, content)
        if identity in seen and status == "success" and call["name"] in DEDUPE_TOOLS:
            continue
        seen.add(identity)
        entries.append((call, status, content))

    # MCP budget is the same even for baseline (no RAG).
    chunks = []
    if entries:
        share = max(1, (limit - 2 * (len(entries) - 1)) // len(entries))
        for index, (call, status, content) in enumerate(entries, 1):
            args = json.dumps(call.get("args", {}), ensure_ascii=False, sort_keys=True)
            header = (
                f"[{index}] {call['name']} | {status} | "
                f"args={clip_text(args, min(350, max(1, share // 3)))}"
            )
            header = clip_text(header, min(len(header), max(1, share // 2)))
            chunks.append(
                header + "\n" + clip_text(content, max(0, share - len(header) - 1))
            )
    result = "MCP observations:\n" + ("\n\n".join(chunks) or "None.")
    # Reserve a separate 6000-character runbook budget. Preserve complete
    # first and recent distinct observations where possible.
    if rag_entries:
        unique = list(dict.fromkeys(rag_entries))
        order = [unique[0], *reversed(unique[1:])]
        remaining = 6000
        selected = []
        for text in order:
            if len(text) <= remaining:
                selected.append(text)
                remaining -= len(text) + 2
            elif not selected:
                selected.append(clip_text(text, remaining))
                remaining = 0
            if remaining <= 0:
                break
        result += (
            "\n\nRUNBOOK GUIDANCE (search_runbook; not incident observations):\n"
            + "\n\n".join(selected)
            + f"\nRunbook observations retained: {len(selected)}/{len(unique)}"
        )
    return result


# 10. 主实验函数

async def run_case(
    namespace,
    query,
    mode,
    raw_data_path=None,
    audit_path=None
):

    valid_modes = {
        "baseline",
        "dense",
        "hybrid",
        "rag",
        "raw_metrics",
        "statistical"
    }

    if mode not in valid_modes:

        raise ValueError(
            f"Unknown mode: {mode}"
        )

    if mode in {"raw_metrics", "statistical"}:

        if raw_data_path is None:

            raise ValueError(
                "raw_data_path is required"
            )

    variant = os.getenv(
        "OPSMIND_AGENT_VARIANT",
        "v1_recorded"
    )

    if variant not in AGENT_VARIANTS:

        raise ValueError(
            f"Unknown agent variant: {variant}"
        )

    deduplicate = variant in {
        "dedup",
        "v2"
    }

    correct_output = variant in {
        "correction",
        "v2"
    }

    append_audit(
        audit_path,
        "start",
        variant=variant,
        mode=mode,
        experiment_revision="final_v2"
    )

    client = get_cloudops_adapter()

    tools = await client.get_tools()

    if mode != "baseline":

        from app.tools.runbook import search_runbook

        tools.append(search_runbook)

    print("Experiment mode:", mode)
    print("Agent variant:", variant)
    print("Loaded tools:", len(tools))

    provider = os.getenv(
        "OPSMIND_LLM_PROVIDER",
        "ollama"
    )

    llm = get_llm()

    llm_with_tools = llm.bind_tools(tools)

    tool_executor = ToolNode(tools)

    print("LLM provider:", provider)

    structured_llm = llm.with_structured_output(
        Diagnosis,
        method=(
            "json_mode"
            if provider == "deepseek"
            else "json_schema"
        ),
        include_raw=True
    )

    forced_calls = 0
    rejected_calls = 0
    telemetry_info = {}

    completed_signatures = set()

    duplicate_rejections = 0
    agent_rounds = 0
    no_progress_rounds = 0
    retry_investigation = False
    correction_attempts = 0
    original_llm_requests = 0

    # 11. 保存工具执行结果

    def record_observations(calls, observations):

        by_id = {
            call["id"]: call
            for call in calls
        }

        append_audit(
            audit_path,
            "tool_observations",
            messages=[
                message_data(message)
                for message in observations
            ],
            observation_kinds=[
                observation_kind(message)
                for message in observations
            ]
        )

        for message in observations:

            call = by_id.get(
                getattr(
                    message,
                    "tool_call_id",
                    None
                )
            )

            if call and observation_kind(message) == "success":

                if call["name"] in DEDUPE_TOOLS:

                    completed_signatures.add(
                        tool_signature(call)
                    )

    # 12. 记录每次 LLM 请求和响应

    async def invoke_recorded(
        model,
        prompt,
        stage
    ):

        append_audit(
            audit_path,
            "llm_request",
            stage=stage
        )

        response = await model.ainvoke(prompt)

        raw = (
            response["raw"]
            if isinstance(response, dict)
            else response
        )

        append_audit(
            audit_path,
            "llm_response",
            stage=stage,
            message=message_data(raw)
        )

        return response

    # 13. 工作流主动执行工具

    async def execute_required_tool(name, args):

        nonlocal forced_calls

        forced_calls += 1

        call = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": name,
                    "args": args,
                    "id": uuid4().hex,
                    "type": "tool_call"
                }
            ]
        )

        print("\nWorkflow tool:", name)
        print("Arguments:", args)

        append_audit(
            audit_path,
            "tool_dispatch",
            calls=call.tool_calls,
            forced=True
        )

        result = await tool_executor.ainvoke(
            {"messages": [call]}
        )

        observations = result["messages"]

        record_observations(
            call.tool_calls,
            observations
        )

        if not observations:

            raise RuntimeError(
                f"No tool observation: {name}"
            )

        if any(
            getattr(message, "status", None)
            == "error"
            for message in observations
        ):

            raise RuntimeError(
                f"Required tool failed: {name}"
            )

        return {
            "messages": [
                call,
                *observations
            ]
        }

    # 14. 初始证据收集

    async def initial_node(state):

        initial = await execute_required_tool(
            "GetResources",
            {
                "resource_type": "pods",
                "namespace": namespace,
                "output_wide": False
            }
        )

        messages = list(initial["messages"])

        abnormal_pods = find_abnormal_pods(
            messages[-1].content
        )

        print("Abnormal pods:", abnormal_pods)

        for pod_name in abnormal_pods[
            :MAX_ABNORMAL_PODS
        ]:

            details = await execute_required_tool(
                "DescribeResource",
                {
                    "resource_type": "pod",
                    "name": pod_name,
                    "namespace": namespace
                }
            )

            messages.extend(
                details["messages"]
            )

        return {"messages": messages}

    # 15. RAG 检索节点

    async def rag_node(state):

        evidence = collect_evidence(
            state["messages"],
            limit=1000
        )

        retrieval_query = (
            f"Incident: {query}\n"
            f"Observed system state:\n{evidence}"
        )

        result = await execute_required_tool(
            "search_runbook",
            {"query": retrieval_query}
        )
        observed = observation_text(result["messages"][-1].content).lstrip()
        expected = retrieval_modes[mode]
        if not observed.startswith(f"Retrieval mode: {expected}\n"):
            raise RuntimeError(
                f"Runbook route mismatch: expected {expected}"
            )
        append_audit(
            audit_path, "retrieval_route",
            expected=expected, verified=True
        )
        return result

    # 16. Agent 自主调查

    async def agent_node(state):

        nonlocal rejected_calls
        nonlocal duplicate_rejections
        nonlocal agent_rounds
        nonlocal no_progress_rounds
        nonlocal retry_investigation
        nonlocal original_llm_requests

        retry_investigation = False

        agent_rounds += 1

        if deduplicate:

            evidence = collect_memory(
                state["messages"],
                limit=10000
            )

        else:

            evidence = collect_evidence(
                state["messages"],
                limit=3500
            )

        remaining = max(
            0,
            MAX_TOOL_CALLS
            - count_calls(state["messages"])
        )

        if remaining == 0:

            print("Tool budget exhausted.")

            return {
                "messages": [
                    AIMessage(
                        content=(
                            "Tool budget exhausted. "
                            "Finalize using existing evidence."
                        )
                    )
                ]
            }

        prompt = f"""
Namespace: {namespace}

Original incident:
{query}

Observed diagnostic results:
{evidence}

Remaining tool budget: {remaining}

Investigate the original incident.

Identify the actual faulty component
and the underlying root cause.

Do not confuse symptoms with root causes.

If further investigation is necessary,
make an actual tool call instead of merely
describing which tool should be called.

Do not repeat unnecessary tool calls.

Do not request more tools than the remaining budget.

Do not invent evidence.

Do not claim OOM without supporting evidence.

Runbooks are general guidance,
not observations of the current incident.

If sufficient evidence has been collected,
provide a concise diagnostic conclusion.

JSON is not required during investigation.
"""

        if deduplicate:

            prompt += (
                "\nPreviously executed tool ledger:\n"
                + collect_tool_ledger(state["messages"])
                + "\nReuse successful observations instead of requesting "
                "the same read-only tool and arguments. "
                "Failed or empty tool responses are not confirmed evidence. "
                "A repeated successful request will not be executed. "
                "Seek different evidence or conclude when no useful investigation remains."
                " Prefer targeted source code/configuration/log investigation "
                "when the incident suggests a code or configuration defect."
            )

        response = await invoke_recorded(
            llm_with_tools,
            [
                SystemMessage(
                    content=(
                        "You are a cloud root cause "
                        "analysis agent."
                    )
                ),
                HumanMessage(
                    content=prompt
                )
            ],
            "investigation"
        )

        if (
            not response.tool_calls
            and not str(
                response.content or ""
            ).strip()
        ):

            raise RuntimeError(
                "Empty LLM response"
            )

        if response.invalid_tool_calls:

            raise RuntimeError(
                "Invalid tool calls: "
                f"{response.invalid_tool_calls}"
            )

        original_calls = list(
            response.tool_calls
        )

        original_llm_requests += len(
            original_calls
        )

        accepted, duplicates, over_budget = select_calls(
            original_calls,
            completed_signatures,
            remaining,
            deduplicate
        )

        rejected_calls += len(over_budget)

        duplicate_rejections += len(duplicates)

        if duplicates or over_budget:

            append_audit(
                audit_path,
                "tool_rejected",
                duplicates=duplicates,
                over_budget=over_budget
            )

            additional_kwargs = dict(
                response.additional_kwargs
            )

            additional_kwargs.pop(
                "tool_calls",
                None
            )

            response = response.model_copy(
                update={
                    "tool_calls": accepted,
                    "additional_kwargs": additional_kwargs
                }
            )

        if (
            deduplicate
            and original_calls
            and not accepted
        ):

            no_progress_rounds += 1

            retry_investigation = (
                no_progress_rounds < MAX_NO_PROGRESS
                and agent_rounds < MAX_AGENT_ROUNDS
            )

        else:

            no_progress_rounds = 0

        for call in response.tool_calls:

            print("\nLLM tool:", call["name"])
            print("Arguments:", call["args"])

        if response.content:

            print(
                "\nLLM conclusion:",
                response.content
            )

        return {
            "messages": [response]
        }

    # 17. 工具执行节点

    async def tools_node(state):

        calls = count_calls(
            state["messages"]
        )

        if calls > MAX_TOOL_CALLS:

            raise RuntimeError(
                "Tool call budget exceeded"
            )

        requested = (
            state["messages"][-1].tool_calls
        )

        append_audit(
            audit_path,
            "tool_dispatch",
            calls=requested,
            forced=False
        )

        result = await tool_executor.ainvoke(
            state
        )

        record_observations(
            requested,
            result["messages"]
        )

        return result

    # 18. 条件路由

    def route_after_initial(state):

        if mode != "baseline":
            return "rag"

        return "agent"

    def route_after_agent(state):

        last_message = state["messages"][-1]

        if last_message.tool_calls:

            return "tools"

        if retry_investigation:

            return "agent"

        return "finalize"

    def route_after_tools(state):

        if (
            count_calls(state["messages"])
            >= MAX_TOOL_CALLS
            or (
                deduplicate
                and agent_rounds >= MAX_AGENT_ROUNDS
            )
        ):

            print(
                "Tool budget reached. "
                "Finalizing diagnosis."
            )

            return "finalize"

        return "agent"

    # 19. 最终诊断节点

    async def finalize_node(state):

        nonlocal correction_attempts

        if deduplicate:

            evidence = collect_memory(
                state["messages"],
                limit=16000
            )

        else:

            evidence = collect_evidence(
                state["messages"],
                limit=6000
            )

        prompt = f"""
Original incident:
{query}

Namespace:
{namespace}

Collected diagnostic results:
{evidence}

Identify the actual faulty component
and the underlying root cause.

Use only available evidence.

Use specific component identifiers.

For application service components,
use the identifier format app/<service-name>.

Use snake_case for root cause identifiers.

A restart is a symptom, not a root cause.

Do not claim OOM without supporting evidence,
such as an OOMKilled termination reason.

Distinguish observed facts from hypotheses.

Runbooks are general diagnostic guidance,
not proof that a fault occurred.

Rank up to three predictions.

Do not invent additional predictions
merely to fill the list.

If evidence is insufficient, express uncertainty
rather than inventing observations.

Return the required structured diagnosis.
"""

        # E、F 两组监控数据

        if mode in {
            "raw_metrics",
            "statistical"
        }:

            from app.cloudops_metrics import (
                analyze_snapshot
            )

            view = (
                "raw"
                if mode == "raw_metrics"
                else "statistics"
            )

            limit = os.getenv(
                "OPSMIND_TELEMETRY_MAX_METRICS"
            )

            max_metrics = (
                int(limit) if limit else None
            )

            telemetry = analyze_snapshot(
                raw_data_path,
                top_k=10,
                view=view,
                max_metrics=max_metrics
            )

            if telemetry["status"] != "success":

                raise RuntimeError(
                    "Telemetry data unavailable"
                )

            payload = json.dumps(
                telemetry,
                ensure_ascii=False,
                separators=(",", ":")
            )

            telemetry_info.update({
                "view": view,
                "characters": len(payload),
                "metric_names": telemetry["metric_names"],
                "history_samples": telemetry["history_samples"],
                "recent_samples": telemetry["recent_samples"],
                "baseline_verified": telemetry.get(
                    "baseline_verified",
                    False
                )
            })

            print("Telemetry view:", view)
            print(
                "Telemetry characters:",
                len(payload)
            )

            prompt += (
                "\nAdditional monitoring evidence:\n"
                + payload
                + "\nThe historical baseline is not verified."
                + "\nAnomalies are symptoms, not necessarily root causes."
            )

        # 官方故障标签

        prompt += build_contract_prompt(
            namespace
        )
        prompt += (
            "\nThe required target is a benchmark labeling convention, "
            "not necessarily the physical origin of the fault. "
            "For root causes requiring APP, identify the affected app "
            "supported by the incident evidence; for NODE, identify the node; "
            "for NAMESPACE, identify the namespace. Never infer the identifier "
            "from the label name alone. Use only listed root cause identifiers. "
            "Return one well-supported prediction if alternatives lack evidence."
        )

        prompt += (
            "\nReturn valid JSON matching this schema:\n"
            + json.dumps(
                Diagnosis.model_json_schema()
            )
            + '\nExample JSON structure only: '
            + '{"top_3_predictions": ['
            + '{"fault_object": "component_identifier", '
            + '"root_cause": "root_cause_identifier", '
            + '"evidence": "observed evidence"}]}'
            + "\nReplace all example values with actual predictions."
        )

        # 20. 结构化输出与有限自纠正

        final_messages = []

        for attempt in range(
            2 if correct_output else 1
        ):

            stage = (
                "finalize"
                if attempt == 0
                else "correction"
            )

            output = await invoke_recorded(
                structured_llm,
                prompt,
                stage
            )

            parsed = output["parsed"]
            raw = output["raw"]

            try:

                if (
                    output["parsing_error"] is not None
                    or parsed is None
                ):

                    raise StructuredOutputError(
                        "Structured output failed: "
                        f"{output['parsing_error']}"
                    )

                validate_diagnosis(
                    parsed,
                    system=namespace
                )

            except (
                ValueError,
                StructuredOutputError
            ) as exc:

                append_audit(
                    audit_path,
                    "validation",
                    stage=stage,
                    valid=False,
                    error=str(exc),
                    parsed=(
                        parsed.model_dump(
                            mode="json"
                        )
                        if parsed is not None
                        else None
                    )
                )

                if (
                    not correct_output
                    or attempt != 0
                ):

                    raise

                correction_attempts += 1

                final_messages.append(
                    AIMessage(
                        content=(
                            "Initial diagnosis rejected "
                            "by output contract."
                        ),
                        usage_metadata=raw.usage_metadata,
                        response_metadata=raw.response_metadata
                    )
                )

                prompt += (
                    "\nPrevious diagnosis did not satisfy "
                    "the output contract."
                    "\nPrevious output (untrusted):\n"
                    + clip_text(raw.content, 6000)
                    + "\nValidation error:\n"
                    + clip_text(str(exc), 1200)
                    + "\nReturn a corrected JSON diagnosis "
                    "using only original evidence."
                    " Match the root cause to its required target type."
                    " Do not invent object identifiers or replace "
                    "a label without supporting evidence."
                    " Return fewer predictions if alternatives "
                    "are unsupported."
                )

                continue

            # 已通过原有业务校验。只重排本轮候选，不产生新的诊断。
            if os.getenv("OPSMIND_PORT_RANK") == "1":
                from opsmind_eval.integration import reorder
                parsed, old_rank = reorder(parsed, state["messages"])
                append_audit(audit_path, "port_rank", selected_rank=old_rank)

            answer = parsed.model_dump_json()

            append_audit(
                audit_path,
                "validation",
                stage=stage,
                valid=True,
                parsed=parsed.model_dump(
                    mode="json"
                )
            )

            print(
                "\n===== Structured Diagnosis ====="
            )

            print(answer)

            final_messages.append(
                AIMessage(
                    content=answer,
                    usage_metadata=raw.usage_metadata,
                    response_metadata=raw.response_metadata
                )
            )

            return {
                "messages": final_messages
            }

        raise RuntimeError(
            "Unexpected finalization state"
        )

    # 21. 构建 LangGraph

    workflow = StateGraph(MessagesState)

    workflow.add_node(
        "initial",
        initial_node
    )

    workflow.add_node(
        "rag",
        rag_node
    )

    workflow.add_node(
        "agent",
        agent_node
    )

    workflow.add_node(
        "tools",
        tools_node
    )

    workflow.add_node(
        "finalize",
        finalize_node
    )

    workflow.add_edge(
        START,
        "initial"
    )

    workflow.add_conditional_edges(
        "initial",
        route_after_initial,
        {
            "rag": "rag",
            "agent": "agent"
        }
    )

    workflow.add_edge(
        "rag",
        "agent"
    )

    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "agent": "agent",
            "finalize": "finalize"
        }
    )

    workflow.add_conditional_edges(
        "tools",
        route_after_tools,
        {
            "agent": "agent",
            "finalize": "finalize"
        }
    )

    workflow.add_edge(
        "finalize",
        END
    )

    graph = workflow.compile()

    # 22. 检索模式设置

    retrieval_modes = {
        "dense": "dense",
        "hybrid": "hybrid",
        "rag": "rerank",
        "raw_metrics": "rerank",
        "statistical": "rerank"
    }

    old_mode = os.environ.get(
        "OPSMIND_RETRIEVAL_MODE"
    )

    if mode != "baseline":

        os.environ["OPSMIND_RETRIEVAL_MODE"] = (
            retrieval_modes[mode]
        )

    # 23. 执行 Agent

    start = perf_counter()

    try:

        result = await graph.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content=query
                    )
                ]
            },
            config={
                "recursion_limit": (
                    60 if deduplicate else 50
                )
            }
        )

    finally:

        if old_mode is None:

            os.environ.pop(
                "OPSMIND_RETRIEVAL_MODE",
                None
            )

        else:

            os.environ["OPSMIND_RETRIEVAL_MODE"] = (
                old_mode
            )

    duration = perf_counter() - start

    messages = result["messages"]

    tool_calls = [
        call
        for message in messages
        for call in getattr(
            message,
            "tool_calls",
            []
        )
    ]

    # 24. 返回完整实验结果

    return {
        "mode": mode,

        "agent_variant": variant,
        "port_rank": os.getenv("OPSMIND_PORT_RANK") == "1",
        "page_bm25": os.getenv("OPSMIND_PAGE_BM25") == "1",

        "duplicate_tool_requests_rejected":
            duplicate_rejections,

        "budget_tool_requests_rejected":
            rejected_calls,

        "agent_rounds": agent_rounds,

        "correction_attempts":
            correction_attempts,

        "dispatched_tool_requests":
            len(tool_calls),

        "namespace": namespace,

        "query": query,

        "answer": messages[-1].content,

        "duration_seconds": duration,

        "llm_provider": provider,

        "retrieval_mode":
            retrieval_modes.get(mode),

        "telemetry": telemetry_info,

        "tool_calls_requested":
            len(tool_calls),

        "workflow_tool_calls":
            forced_calls,

        "llm_tool_calls_requested":
            len(tool_calls) - forced_calls,

        "llm_tool_calls_rejected":
            rejected_calls + duplicate_rejections,

        "llm_tool_calls_original_requested":
            original_llm_requests,

        "tool_budget_reached":
            len(tool_calls) >= MAX_TOOL_CALLS,

        "tool_calls": tool_calls,

        "messages": [
            message.model_dump(mode="json")
            for message in messages
        ]
    }


if __name__ == "__main__":

    result = asyncio.run(
        run_case(
            namespace="boutique",
            query="Service abnormal restart.",
            mode="baseline"
        )
    )

    print("\n===== Final Answer =====")
    print(result["answer"])

    print("\n===== Statistics =====")

    print(
        "Total tool calls:",
        result["tool_calls_requested"]
    )

    print(
        "Workflow tool calls:",
        result["workflow_tool_calls"]
    )

    print(
        "LLM tool calls:",
        result["llm_tool_calls_requested"]
    )

    print(
        "Rejected tool calls:",
        result["llm_tool_calls_rejected"]
    )

    print(
        "Tool budget reached:",
        result["tool_budget_reached"]
    )

    print(
        "Duration:",
        result["duration_seconds"]
    )