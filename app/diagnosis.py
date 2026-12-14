from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from app.llm import get_llm
from app.diagnosis_schema import Diagnosis


EXTRACTION_PROMPT = """
你是故障诊断结果提取器，不是故障诊断专家。

你的任务是将 Agent 已经生成的回答转换为结构化数据。

必须遵守：

1. 只能提取原回答明确表达的信息。
2. 不允许利用自身知识补充或推断新的故障根因。
3. 只有原回答明确确认某个组件的具体底层根因，
   才能将 diagnosis_status 设置为 diagnosed。
4. 如果原回答只是提出可能原因、排查方向、
   或明确表示证据不足，则设置为 abstain。
5. Connection pool exhausted、HTTP 500、CPU 使用率过高
   等现象不一定是最终根因。
6. abstain 时 faulty_component 和 fault_type 均为 null。
7. evidence 只能来自原回答，不得新增虚构证据。
8. 不要读取或推测标准答案。
"""


def extract_diagnosis(
    question: str,
    answer: str
) -> Diagnosis:

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        Diagnosis,
        method="json_schema"
    )

    messages = [
        SystemMessage(content=EXTRACTION_PROMPT),

        HumanMessage(
            content=(
                f"原始问题：\n{question}\n\n"
                f"Agent 原始回答：\n{answer}"
            )
        )
    ]

    diagnosis = structured_llm.invoke(messages)

    return diagnosis