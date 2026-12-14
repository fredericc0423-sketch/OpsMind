from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Diagnosis(BaseModel):

    diagnosis_status: Literal[
        "diagnosed",
        "abstain"
    ] = Field(
        description="是否已经明确判断出根因"
    )

    faulty_component: str | None = Field(
        default=None,
        description="故障组件，例如 order-service"
    )

    fault_type: str | None = Field(
        default=None,
        description="具体根因类型；证据不足时为空"
    )

    evidence: list[str] = Field(
        default_factory=list,
        description="原回答中用于支持诊断的证据"
    )

    recommended_actions: list[str] = Field(
        default_factory=list,
        description="原回答中提出的后续排查或处置建议"
    )

    @model_validator(mode="after")
    def validate_diagnosis(self):

        if self.diagnosis_status == "diagnosed":

            if not self.faulty_component or not self.fault_type:
                raise ValueError(
                    "明确诊断时必须填写故障组件和故障类型"
                )

        else:

            if self.faulty_component is not None:
                raise ValueError(
                    "保留判断时不能填写已确认的故障组件"
                )

            if self.fault_type is not None:
                raise ValueError(
                    "保留判断时不能填写已确认的根因类型"
                )

        return self