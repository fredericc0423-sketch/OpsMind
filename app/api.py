from app.action_api import router as action_router

import logging
import time

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from app.graph import graph
from app.logging_config import setup_logging

from app.diagnosis import extract_diagnosis
from app.diagnosis_schema import Diagnosis

setup_logging()

logger = logging.getLogger("opsmind.api")


app = FastAPI(
    title="OpsMind API",
    version="1.0.0"
)

app.include_router(action_router)

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str = Field(min_length=1, max_length=128)


class ChatResponse(BaseModel):
    thread_id: str
    answer: str

class DiagnosisResponse(BaseModel):
    thread_id: str
    answer: str
    diagnosis: Diagnosis

SYSTEM_PROMPT = (
    "你是 OpsMind 故障诊断 Agent。"
    "请根据监控数据、日志和故障处理手册分析问题。"
    "需要时主动调用工具。"
    "监控和日志工具返回的是模拟数据，不能视为真实监控。"
    "不要编造监控数据。"
    "区分已确认事实和可能原因。"
)


@app.middleware("http")
async def log_requests(request: Request, call_next):

    start_time = time.perf_counter()

    try:
        response = await call_next(request)

    except Exception:
        logger.exception("http_request_failed")
        raise

    duration_ms = (
        time.perf_counter() - start_time
    ) * 1000

    logger.info(
        "http_request_finished",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": round(duration_ms, 2)
        }
    )

    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    config = {
        "configurable": {
            "thread_id": request.thread_id
        },
        "recursion_limit": 20
    }

    try:
        state = graph.get_state(config)

        history = state.values.get(
            "messages",
            []
        )

        messages = [
            HumanMessage(content=request.question)
        ]

        if not history:
            messages.insert(
                0,
                SystemMessage(content=SYSTEM_PROMPT)
            )

        # Always initialize graph input, including follow-up requests.
        graph_input = {"messages": messages}

        result = graph.invoke(
            graph_input,
            config=config
        )

        answer = result["messages"][-1].content

        if not isinstance(answer, str):
            answer = str(answer)

        return ChatResponse(
            thread_id=request.thread_id,
            answer=answer
        )

    except Exception as e:

        logger.exception("agent_execution_failed")

        raise HTTPException(
            status_code=500,
            detail="Agent 执行失败，请检查服务日志。"
        ) from e


@app.post(
    "/diagnose",
    response_model=DiagnosisResponse
)
def diagnose(request: ChatRequest):

    # 第一次模型调用：执行原有 LangGraph 诊断
    result = chat(request)

    # 第二次模型调用：提取结构化结果
    try:
        diagnosis = extract_diagnosis(
            question=request.question,
            answer=result.answer
        )

    except Exception as exc:
        logger.exception(
            "diagnosis_structuring_failed"
        )

        raise HTTPException(
            status_code=502,
            detail="结构化诊断失败，请检查模型日志"
        ) from exc

    return DiagnosisResponse(
        thread_id=result.thread_id,
        answer=result.answer,
        diagnosis=diagnosis
    )
