import uuid
import logging

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StrictBool

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from langgraph.types import Command

from app.action_agent import (
    action_graph,
    SYSTEM_PROMPT
)

from app.task_store import (
    save_task,
    get_task,
    claim_approval
)


router = APIRouter(
    prefix="/action",
    tags=["Action Agent"]
)

logger = logging.getLogger("opsmind.action")


# 1. 请求结构
class StartRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    verification_scenario: Literal[
        "recovered",
        "not_recovered",
        "unavailable"
    ] = "recovered"


class ResumeRequest(BaseModel):

    task_id: str
    approval_id: str
    approved: StrictBool


# 2. LangGraph 配置
def make_config(task_id):

    return {
        "configurable": {
            "thread_id": task_id
        },
        "recursion_limit": 20
    }


# 3. 整理返回结果
def format_result(task_id, result):

    interrupts = result.get("__interrupt__", ())

    if interrupts:

        if len(interrupts) != 1:
            raise RuntimeError("只支持单个审批请求")

        response = {
            "task_id": task_id,
            "status": "waiting_approval",
            "approval_id": uuid.uuid4().hex,
            "approval_request": interrupts[0].value,
            "answer": None,
            "action_result": None
        }

    else:

        response = {
            "task_id": task_id,
            "status": "completed",
            "approval_id": None,
            "approval_request": None,
            "answer": result["messages"][-1].content,
            "action_result": result.get(
                "action_result",
                "没有执行处置操作"
            )
        }

    response["verification"] = result.get(
    "verification_result"
    )
    
    save_task(task_id, response)

    return response


# 4. 执行 Graph
def run_graph(task_id, graph_input):

    try:

        result = action_graph.invoke(
            graph_input,
            config=make_config(task_id)
        )

        return format_result(
            task_id,
            result
        )

    except Exception as exc:

        logger.exception("action_graph_failed")

        save_task(
            task_id,
            {
                "task_id": task_id,
                "status": "failed"
            }
        )

        raise HTTPException(
            status_code=500,
            detail="Agent 工作流执行失败"
        ) from exc


# 5. 启动任务
@router.post("/start")
def start_action(request: StartRequest):

    task_id = f"action-{uuid.uuid4().hex}"

    initial_state = {
    "messages": [
        SystemMessage(
            content=SYSTEM_PROMPT
        ),
        HumanMessage(
            content=request.question
        )
    ],

    "action_used": False,

    "verification_pending": False,

    "verification_scenario": (
        request.verification_scenario
    )
    }

    save_task(
        task_id,
        {
            "task_id": task_id,
            "status": "running"
        }
    )

    return run_graph(
        task_id,
        initial_state
    )


# 6. 恢复任务
@router.post("/resume")
def resume_action(request: ResumeRequest):

    claim = claim_approval(
        request.task_id,
        request.approval_id,
        request.approved
    )

    if claim == "not_found":

        raise HTTPException(
            status_code=404,
            detail="任务不存在"
        )

    if claim == "invalid_status":

        raise HTTPException(
            status_code=409,
            detail="当前任务不处于等待审批状态"
        )

    if claim == "invalid_approval":

        raise HTTPException(
            status_code=409,
            detail="审批编号不匹配"
        )

    if claim != "ok":

        raise HTTPException(
            status_code=500,
            detail="审批状态异常"
        )

    logger.info(
        "approval_decision task_id=%s approval_id=%s approved=%s",
        request.task_id,
        request.approval_id,
        request.approved
    )

    return run_graph(
        request.task_id,
        Command(resume=request.approved)
    )


# 7. 查询任务
@router.get("/{task_id}")
def query_task(task_id: str):

    task = get_task(task_id)

    if task is None:

        raise HTTPException(
            status_code=404,
            detail="任务不存在"
        )

    return task