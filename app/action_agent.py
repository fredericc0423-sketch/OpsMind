import json

from app.verification import verify_after_action

import sqlite3

from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver

import uuid

from typing import NotRequired

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.types import Command


from app.graph import AgentState, llm, tools

from app.tools.actions import simulate_restart

from app.approval_flow import (
    approval_node,
    execute_node,
    reject_node
)


# 1. 定义状态
class ActionState(AgentState):

    action_used: NotRequired[bool]
    action_result: NotRequired[str]

    action_service: NotRequired[str]

    verification_pending: NotRequired[bool]

    verification_scenario: NotRequired[str]

    verification_result: NotRequired[dict]


# 2. 配置工具
READ_TOOL_NAMES = {
    "get_cpu_metrics",
    "search_logs",
    "search_runbook"
}

read_tools = [
    item for item in tools
    if item.name in READ_TOOL_NAMES
]

all_tools = read_tools + [simulate_restart]

read_model = llm.bind_tools(read_tools)

action_model = llm.bind_tools(all_tools)


# 3. Agent 节点
def agent_node(state: ActionState):

    if state.get("action_used", False):
        model = read_model
    else:
        model = action_model

    response = model.invoke(state["messages"])

    return {
        "messages": [response]
    }


# 4. 判断应该进入哪个节点
def route_after_agent(state: ActionState):

    last_message = state["messages"][-1]

    calls = last_message.tool_calls

    if not calls:
        return END

    if any(
        call["name"] == "simulate_restart"
        for call in calls
    ):
        return "approval"

    return "tools"


# 5. 人工审批节点
def approval_gate(state: ActionState):

    calls = state["messages"][-1].tool_calls

    # 防止重复申请
    if state.get("action_used", False):

        return {
            "messages": [
                ToolMessage(
                    content="本次任务的处置申请已结束",
                    tool_call_id=call["id"]
                )
                for call in calls
            ]
        }

    # 简化第一版审批：
    # 每次只允许单独申请一个操作
    if len(calls) != 1:

        return {
            "messages": [
                ToolMessage(
                    content=(
                        "处置申请不能与其他工具混合调用，"
                        "请先完成只读查询，再单独申请操作"
                    ),
                    tool_call_id=call["id"]
                )
                for call in calls
            ]
        }

    call = calls[0]

    args = call["args"]

    service = args.get("service_name")
    reason = args.get("reason")

    # 服务白名单与参数验证
    if (
        service not in (
            "order-service",
            "payment-service",
            "user-service"
        )
        or not isinstance(reason, str)
        or not reason.strip()
    ):

        return {
            "messages": [
                ToolMessage(
                    content="处置申请参数非法，禁止执行",
                    tool_call_id=call["id"]
                )
            ]
        }

    action = {
        "service_name": service,
        "reason": reason
    }

    # 6. 调用上一课的人机审批逻辑
    decision = approval_node(action)

    if decision["approved"] is True:

        result = execute_node(action)

        return {
            "action_used": True,

            "action_service": service,

            "action_result": result["result"],

            "verification_pending": True
        }

    result = reject_node(action)

    return {
        "action_used": True,

        "action_result": result["result"],

        "verification_pending": False,

        "messages": [
            ToolMessage(
                content=result["result"],
                tool_call_id=call["id"]
            )
        ]
    }

def route_after_approval(state: ActionState):

    if state.get("verification_pending", False):

        return "verification"

    return "agent"


def verification_node(state: ActionState):

    service = state["action_service"]

    scenario = state.get(
        "verification_scenario",
        "recovered"
    )

    result = verify_after_action(
        service_name=service,
        scenario=scenario
    )

    calls = state["messages"][-1].tool_calls

    call = calls[0]

    tool_result = {
        "action_result": state["action_result"],
        "verification": result
    }

    return {
        "verification_pending": False,

        "verification_result": result,

        "messages": [
            ToolMessage(
                content=json.dumps(
                    tool_result,
                    ensure_ascii=False
                ),
                tool_call_id=call["id"]
            )
        ]
    }


# 8. 构建 Graph
workflow = StateGraph(ActionState)

workflow.add_node("agent", agent_node)

workflow.add_node(
    "tools",
    ToolNode(read_tools)
)

workflow.add_node(
    "approval",
    approval_gate
)

workflow.add_node(
    "verification",
    verification_node
)

workflow.add_edge(START, "agent")

workflow.add_conditional_edges(
    "agent",
    route_after_agent,
    {
        "approval": "approval",
        "tools": "tools",
        END: END
    }
)

workflow.add_edge("tools", "agent")

workflow.add_conditional_edges(
    "approval",
    route_after_approval,
    {
        "verification": "verification",
        "agent": "agent"
    }
)

workflow.add_edge(
    "verification",
    "agent"
)

BASE_DIR = Path(__file__).resolve().parents[1]

RUNTIME_DIR = BASE_DIR / "runtime"

RUNTIME_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_PATH = (
    RUNTIME_DIR / "checkpoints.sqlite"
)

checkpoint_conn = sqlite3.connect(
    str(CHECKPOINT_PATH),
    check_same_thread=False
)

memory = SqliteSaver(checkpoint_conn)

action_graph = workflow.compile(
    checkpointer=memory
)


# 9. 系统提示词
SYSTEM_PROMPT = """
你是 OpsMind 故障诊断 Agent。

请使用日志、监控和 Runbook 分析故障。

当前监控和日志均为演示数据；仅允许模拟处置，不会影响真实服务。

遵守以下规则：

1. 优先调用只读工具获取证据。
2. 不得编造监控数据。
3. 只有用户明确要求申请模拟重启时，
   才可以调用 simulate_restart。
4. 不要将处置工具与其他工具一起调用。
5. 必须等待人工审批结果。
6. 如果申请被拒绝，不得再次申请。
7. 必须根据实际工具结果描述操作状态。
8. 不得声称真实服务已经重启。
9. 必须区分操作执行成功和故障恢复成功。
10. 故障恢复状态必须依据 verification 返回结果。
11. not_recovered 表示模拟指标仍存在异常，应提出后续排查建议。
12. unknown 表示无法确认恢复状态，不得声称故障已经解决。
13. 所有处置后监控数据均为模拟数据，不得描述为真实生产监控结果。
"""


# 10. 本地交互入口
def main():

    question = input(
        "请输入故障问题："
    )

    config = {
        "configurable": {
            "thread_id": f"action-{uuid.uuid4().hex}"
        },
        "recursion_limit": 20
    }

    initial_state = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question)
        ],
        "action_used": False
    }

    result = action_graph.invoke(
        initial_state,
        config=config
    )

    while result.get("__interrupt__"):

        approval_request = (
            result["__interrupt__"][0].value
        )

        print("\n收到人工审批请求：")
        print(approval_request)

        while True:

            choice = input(
                "是否批准模拟操作？(y/n)："
            ).strip().lower()

            if choice in ("y", "n"):
                break

            print("请输入 y 或 n")

        approved = choice == "y"

        result = action_graph.invoke(
            Command(resume=approved),
            config=config
        )

    print("\nAgent 最终回答：")
    print(result["messages"][-1].content)

    print("\n实际操作记录：")
    print(result.get("action_result", "没有执行处置操作"))


if __name__ == "__main__":
    main()
