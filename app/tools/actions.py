from langchain_core.tools import tool


@tool
def simulate_restart(service_name: str, reason: str) -> str:
    """
    申请模拟重启指定服务，必须经过人工审批。
    service_name 是需要重启的服务名称。
    reason 是申请重启的原因。
    不会重启任何真实服务。
    """

    raise RuntimeError("该工具只能通过人工审批节点处理")