import ast
import json
import os
import re

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent


def load_functions(
    file,
    names,
    namespace
):

    tree = ast.parse(
        (HERE / file).read_text(
            encoding="utf-8-sig"
        )
    )

    selected = [

        node

        for node in tree.body

        if (
            isinstance(
                node,
                ast.FunctionDef
            )
            and node.name in names
        )

        or (
            isinstance(
                node,
                ast.Assign
            )
            and any(
                isinstance(t, ast.Name)
                and t.id in names
                for t in node.targets
            )
        )
    ]

    module = ast.Module(
        body=selected,
        type_ignores=[]
    )

    exec(
        compile(
            module,
            file,
            "exec"
        ),
        namespace
    )


class ToolMessage:

    def __init__(
        self,
        tool_call_id,
        content,
        status="success"
    ):

        self.tool_call_id = tool_call_id

        self.content = content

        self.status = status


def main():

    ns = {
        "json": json,
        "os": os,
        "re": re,
        "Path": Path,
        "ToolMessage": ToolMessage
    }

    load_functions(
        "run_cloudops_case.py",
        {
            "DEDUPE_TOOLS",
            "tool_signature",
            "select_calls",
            "append_audit",
            "collect_memory",
            "collect_tool_ledger",
            "observation_kind",
            "find_abnormal_pods",
            "clip_text",
            "observation_text"
        },
        ns
    )

    load_functions(
        "run_cloudops_batch.py",
        {
            "summarize_audit"
        },
        ns
    )

    signature = ns["tool_signature"]

    select = ns["select_calls"]

    a = {
        "name": "DescribeResource",
        "args": {
            "name": "x",
            "namespace": "n"
        },
        "id": "1"
    }

    same = {
        "name": "DescribeResource",
        "args": {
            "namespace": "n",
            "name": "x"
        },
        "id": "2"
    }

    b = {
        "name": "DescribeResource",
        "args": {
            "name": "y"
        },
        "id": "3"
    }

    rag = {
        "name": "search_runbook",
        "args": {
            "query": "q"
        },
        "id": "4"
    }

    rag2 = dict(
        rag,
        id="5"
    )

    # 测试1：参数顺序不影响签名

    assert signature(a) == signature(same)

    # 测试2：阻止已成功执行的重复工具

    assert select(
        [same, b],
        {signature(a)},
        1,
        True
    ) == (
        [b],
        [same],
        []
    )

    # 测试3：阻止同一批次内的重复调用

    assert select(
        [a, same, b],
        set(),
        2,
        True
    ) == (
        [a, b],
        [same],
        []
    )

    # 测试4：V1模式只限制预算

    assert select(
        [a, same],
        set(),
        1,
        False
    ) == (
        [a],
        [],
        [same]
    )

    # 测试5：不自动去重 RAG 查询

    assert select(
        [rag, rag2],
        set(),
        2,
        True
    ) == (
        [rag, rag2],
        [],
        []
    )

    # 测试6：预算耗尽

    assert select(
        [a],
        set(),
        0,
        True
    ) == (
        [],
        [],
        [a]
    )

    # 测试7：证据记忆保留中间信息

    msgs = [
        SimpleNamespace(
            tool_calls=[a, b, rag]
        ),

        ToolMessage(
            "1",
            "first"
        ),

        ToolMessage(
            "3",
            "middle"
        ),

        ToolMessage(
            "4",
            "last"
        )
    ]

    memory = ns["collect_memory"](
        msgs,
        2000
    )

    assert all(
        x in memory
        for x in [
            "first",
            "middle",
            "last",
            "DescribeResource",
            "search_runbook"
        ]
    )

    # Final version: error-like results must not enter the dedup cache.
    classify = ns["observation_kind"]
    assert classify(ToolMessage("1", "Error: unsupported selector")) == "tool_error"
    assert classify(ToolMessage("1", "Error from server (NotFound): pod x")) == "tool_error"
    assert classify(ToolMessage("1", [{"type": "text", "text": "Error: failed"}])) == "tool_error"
    assert classify(ToolMessage("1", {"isError": True, "content": "not found"})) == "tool_error"
    assert classify(ToolMessage("1", "")) == "empty"
    assert classify(ToolMessage("1", "2026-01-01 ERROR request timeout")) == "success"
    assert ns["find_abnormal_pods"](
        "NAME READY STATUS RESTARTS AGE\n"
        "a 0/1 Running 0 5m\n"
        "b 1/1 Running 0 5m\n"
        "c 1/1 Running 2 5m"
    ) == ["a", "c"]
    assert "namespace" in ns["collect_tool_ledger"](msgs)
    long_mcp = [
        SimpleNamespace(tool_calls=[a, rag]),
        ToolMessage("1", "x" * 10000),
        ToolMessage("4", "runbook-important-evidence")
    ]
    memory = ns["collect_memory"](long_mcp, 1000)
    assert "runbook-important-evidence" in memory
    assert "RUNBOOK GUIDANCE" in memory
    assert len(ns["clip_text"]("x" * 100, 15)) == 15

    # 测试8：审计日志与Token统计

    with TemporaryDirectory() as directory:

        p = (
            Path(directory)
            / "audit.jsonl"
        )

        log = ns["append_audit"]

        log(
            p,
            "llm_request",
            stage="finalize"
        )

        log(
            p,
            "llm_response",
            stage="finalize",
            message={
                "content": "bad",
                "usage_metadata": {
                    "input_tokens": 100,
                    "output_tokens": 20
                }
            }
        )

        log(
            p,
            "validation",
            valid=False,
            error="bad"
        )

        log(
            p,
            "llm_request",
            stage="correction"
        )

        log(
            p,
            "llm_response",
            stage="correction",
            message={
                "content": "ok",
                "usage_metadata": {
                    "input_tokens": 150,
                    "output_tokens": 30,
                    "input_token_details": {
                        "cache_read": 70
                    }
                }
            }
        )

        log(
            p,
            "validation",
            valid=True
        )

        log(
            p,
            "tool_dispatch",
            calls=[a, rag]
        )

        log(
            p,
            "tool_rejected",
            duplicates=[same],
            over_budget=[b]
        )

        # 模拟异常中断造成的不完整日志

        with p.open("a") as f:

            f.write("{incomplete")

        summary = ns["summarize_audit"](p)

        assert summary["llm_responses"] == 2

        assert summary["input_tokens"] == 250

        assert summary["output_tokens"] == 50

        assert summary["cache_read_tokens"] == 70

        assert summary["correction_requests"] == 1

        assert summary["validation_failures"] == 1

        assert summary["validation_successes"] == 1

        assert summary["tool_dispatches"] == 2

        assert summary["mcp_dispatches"] == 1

        assert summary["rag_dispatches"] == 1

        assert summary["duplicate_rejections"] == 1

        assert summary["budget_rejections"] == 1

        assert summary["malformed_lines"] == 1

    print(
        "Offline helper checks passed. "
        "No LLM or MCP was called."
    )


if __name__ == "__main__":

    main()