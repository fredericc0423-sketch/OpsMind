from typing import TypedDict, NotRequired

from langgraph.types import interrupt


# 1. 定义工作流状态
class ApprovalState(TypedDict):

    service_name: str
    reason: str

    approved: NotRequired[bool]
    result: NotRequired[str]


# 2. 人工审批节点
def approval_node(state: ApprovalState):

    decision = interrupt({
        "action": "simulate_restart",
        "service": state["service_name"],
        "reason": state["reason"],
        "message": "是否批准模拟重启？"
    })

    return {
        "approved": decision is True
    }


# 3. 批准后的模拟操作
def execute_node(state: ApprovalState):

    service = state["service_name"]

    return {
        "result": f"已模拟重启 {service}，未操作真实服务"
    }


# 4. 拒绝后的处理
def reject_node(state: ApprovalState):

    return {
        "result": "操作被人工拒绝，未执行重启"
    }
