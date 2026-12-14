import json
import os
import sys
import argparse

from pathlib import Path
from statistics import mean


# 1. 基础配置

BENCH_ROOT = Path(os.getenv("CLOUDOPS_BENCH_ROOT", r"D:\Cloud-OpsBench"))
DATA_ROOT = Path(os.getenv("CLOUDOPS_DATA_ROOT", r"D:\CloudOpsHF"))
OUTPUT_ROOT = Path(os.getenv("CLOUDOPS_OUTPUT_ROOT", r"D:\CloudOpsRuns"))

EVALUATOR_DIR = BENCH_ROOT / "agents" / "cloudops_agent"

sys.path.insert(0, str(EVALUATOR_DIR))

from evaluation import evaluate_case


EXPERIMENT_MODES = [
    "baseline",
    "dense",
    "hybrid",
    "rag",
    "raw_metrics",
    "statistical"
]

METRICS = [
    "CA",
    "FA",
    "JRA",
    "MC",
    "EOC",
    "ECR",
    "EE",
    "steps",
    "RAR",
    "invalid_actions"
]


# 2. JSON 文件读取与保存

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


# 3. 读取 MCP 工具执行轨迹

def read_trace(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


# 4. 转换为官方评测格式

def convert_result(result, trace):

    steps = []

    for index, event in enumerate(trace, start=1):

        steps.append({
            "step_id": index,
            "action_type": "tool",
            "action_name": event["tool_name"],
            "action_input": event["arguments"],
            "observation": event["output"],
            "error": (
                event["output"]
                if event.get("is_error")
                else None
            )
        })

    return {
        "final_answer": result["answer"],
        "steps": steps
    }


# 5. 单案例评分

def score_result(result):

    system = result["system"]
    category = result["category"]
    case_id = str(result["case_id"])
    mode = result["mode"]
    run_id = result["run_id"]

    run_dir = (
        OUTPUT_ROOT
        / f"{category}-{case_id}"
        / mode
        / run_id
    )

    scores = {
        "system": system,
        "case_id": case_id,
        "category": category,
        "mode": mode,
        "run_id": run_id,
        "status": result["status"],
        "agent_variant": result.get("agent_variant"),
        "experiment_revision": result.get("experiment_revision"),
        "wall_seconds": result.get("wall_seconds"),
        "audit_usage": result.get("audit_usage"),
        "evaluation_error": None
    }

    # 运行失败的案例单独记录

    if result["status"] != "completed":

        scores.update({
            "evaluation_error": "experiment_failed",
            "error": result.get("error"),
            "CA": 0.0,
            "FA": 0.0,
            "JRA": 0.0
        })

        save_json(
            run_dir / "scores.json",
            scores
        )

        return scores

    # 读取 MCP 执行轨迹

    trace = read_trace(
        run_dir / "trace.jsonl"
    )

    # 验证轨迹是否属于当前实验

    if any(
        event["run_id"] != run_id
        for event in trace
    ):
        raise RuntimeError("Trace run ID mismatch")

    # 转换评测格式

    converted = convert_result(
        result,
        trace
    )

    agent_root = run_dir / "official_format"

    case_dir = agent_root / case_id

    case_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_json(
        case_dir / f"{case_id}.json",
        converted
    )

    # 官方标准答案与过程标签

    label_root = (
        DATA_ROOT / "process-label"
        / system
        / category
    )

    label_path = (
        label_root
        / case_id
        / "milestone.json"
    )

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    # 调用官方评分器

    detail = evaluate_case(
        case_name=case_id,
        label_root=label_root,
        agent_root=agent_root
    )

    metrics = detail["metrics"]

    # 统计 RAG 调用次数

    rag_calls = sum(
        call["name"] == "search_runbook"
        for call in result.get("tool_calls", [])
    )

    # 获取遥测实验记录

    telemetry = result.get("telemetry") or {}

    # 汇总实验指标

    scores.update({
        "evaluation_error": detail.get("error"),

        "duration_seconds": result.get(
            "duration_seconds"
        ),

        "retrieval_mode": result.get(
            "retrieval_mode"
        ),

        "tool_calls_requested": result.get(
            "tool_calls_requested", 0
        ),

        "workflow_tool_calls": result.get(
            "workflow_tool_calls", 0
        ),

        "llm_tool_calls_requested": result.get(
            "llm_tool_calls_requested", 0
        ),

        "mcp_calls_recorded": len(trace),

        "rag_calls_requested": rag_calls,

        "telemetry": telemetry,

        "telemetry_characters": telemetry.get(
            "characters"
        ),

        "telemetry_view": telemetry.get(
            "view"
        ),

        **metrics
    })

    save_json(
        run_dir / "scores.json",
        scores
    )

    return scores


# 6. 汇总各实验组结果

def summarize_mode(all_scores, mode):

    rows = [
        row for row in all_scores
        if row["mode"] == mode
    ]

    if not rows:
        return

    completed = [
        row for row in rows
        if row["status"] == "completed"
    ]

    valid = [
        row for row in completed
        if row.get("evaluation_error") is None
    ]

    print(f"\n===== {mode} Summary =====")

    print("Cases:", len(rows))
    print("Completed:", len(completed))
    print("Valid evaluations:", len(valid))

    print(
        "Evaluation errors:",
        len(completed) - len(valid)
    )

    # 实验完成率

    completion_rate = len(completed) / len(rows)

    print(
        f"Completion rate: {completion_rate:.2%}"
    )

    # 诊断结果指标
    # 运行失败或答案解析失败计为0分

    for metric in ["CA", "FA", "JRA"]:

        values = [
            float(row.get(metric, 0))
            if row.get("evaluation_error") is None
            and row["status"] == "completed"
            else 0.0
            for row in rows
        ]

        print(f"{metric}: {mean(values):.4f}")

    # 过程评分只统计有效评测案例

    for metric in METRICS:

        if metric in {"CA", "FA", "JRA"}:
            continue

        values = [
            float(row[metric])
            for row in valid
            if row.get(metric) is not None
        ]

        if values:
            print(f"{metric}: {mean(values):.4f}")

    # 性能与工具调用统计

    if completed:

        durations = [
            row["duration_seconds"]
            for row in completed
            if row.get("duration_seconds") is not None
        ]

        if durations:
            print(
                f"Mean duration: {mean(durations):.2f}s"
            )

        print(
            "Mean MCP calls:",
            mean(
                row.get("mcp_calls_recorded", 0)
                for row in completed
            )
        )

        print(
            "Mean total tool calls:",
            mean(
                row.get("tool_calls_requested", 0)
                for row in completed
            )
        )

        print(
            "RAG calls requested:",
            sum(
                row.get("rag_calls_requested", 0)
                for row in completed
            )
        )

    # E、F 两组额外统计遥测数据大小

    telemetry_sizes = [
        row["telemetry_characters"]
        for row in completed
        if row.get("telemetry_characters") is not None
    ]

    if telemetry_sizes:

        print(
            "Mean telemetry characters:",
            round(mean(telemetry_sizes), 2)
        )


# 7. 比较原始遥测与统计摘要

def compare_telemetry(all_scores):

    raw_results = {
        (
            row["system"],
            row["category"],
            row["case_id"]
        ): row

        for row in all_scores

        if row["mode"] == "raw_metrics"
        and row["status"] == "completed"
        and row.get("telemetry")
    }

    statistical_results = {
        (
            row["system"],
            row["category"],
            row["case_id"]
        ): row

        for row in all_scores

        if row["mode"] == "statistical"
        and row["status"] == "completed"
        and row.get("telemetry")
    }

    common_cases = (
        raw_results.keys()
        & statistical_results.keys()
    )

    if not common_cases:
        return

    print("\n===== Telemetry Comparison =====")

    ratios = []

    for case in sorted(common_cases):

        raw = raw_results[case]["telemetry"]

        statistical = (
            statistical_results[case]["telemetry"]
        )

        same_metrics = (
            raw["metric_names"]
            == statistical["metric_names"]
        )

        same_windows = (
            raw["history_samples"]
            == statistical["history_samples"]

            and

            raw["recent_samples"]
            == statistical["recent_samples"]
        )

        print("\nCase:", "/".join(case))

        print("Same metrics:", same_metrics)
        print("Same window sizes:", same_windows)

        raw_size = raw["characters"]
        statistical_size = statistical["characters"]

        print("Raw characters:", raw_size)
        print("Statistical characters:", statistical_size)

        # 仅比较具有相同指标和窗口大小的案例

        if (
            same_metrics
            and same_windows
            and raw_size > 0
            and statistical_size > 0
        ):

            ratio = raw_size / statistical_size

            reduction = (
                1 - statistical_size / raw_size
            ) * 100

            ratios.append(ratio)

            print(f"Compression ratio: {ratio:.2f}x")

            print(
                f"Character reduction: {reduction:.2f}%"
            )

        else:
            print("Telemetry comparison invalid")

    if ratios:
        print(
            "\nMean compression ratio:",
            f"{mean(ratios):.2f}x"
        )


# 8. 主程序

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("summary")

    args = parser.parse_args()

    summary_path = Path(args.summary)

    results = read_json(summary_path)

    all_scores = []

    # 逐个案例进行评分

    for result in results:

        scores = score_result(result)

        all_scores.append(scores)

        print("\n===== Case Score =====")

        for key, value in scores.items():

            print(f"{key}: {value}")

    # 分别汇总六个实验组

    for mode in EXPERIMENT_MODES:

        summarize_mode(
            all_scores,
            mode
        )

    # 遥测数据压缩效果比较

    compare_telemetry(all_scores)

    # 保存整批评分结果

    score_path = summary_path.with_name(
        f"{summary_path.stem}-scores.json"
    )

    save_json(
        score_path,
        all_scores
    )

    print("\nSaved scores:", score_path)


if __name__ == "__main__":
    main()
