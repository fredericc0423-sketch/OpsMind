import os
import json
import time
import uuid
import shutil
import socket
import asyncio
import argparse
import subprocess
import hashlib

from pathlib import Path

from benchmarks.run_cloudops_case import run_case


BENCH_ROOT = Path(os.getenv("CLOUDOPS_BENCH_ROOT", r"D:\Cloud-OpsBench"))
DATA_ROOT = Path(os.getenv("CLOUDOPS_DATA_ROOT", r"D:\CloudOpsHF"))
OUTPUT_ROOT = Path(os.getenv("CLOUDOPS_OUTPUT_ROOT", r"D:\CloudOpsRuns"))

# The benchmark server has its own virtual environment.
SERVER_PYTHON = Path(os.getenv(
    "CLOUDOPS_SERVER_PYTHON",
    str(BENCH_ROOT / ".venv" / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    ))
))

PORT = 18082
MAX_TOOL_CALLS = 20

MAIN_MODES = [
    "baseline",
    "dense",
    "hybrid",
    "rag"
]

TELEMETRY_MODES = [
    "raw_metrics",
    "statistical"
]


# 1. 安全读写 JSON

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temp.open("w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )

        f.flush()
        os.fsync(f.fileno())

    os.replace(temp, path)


# 2. 保存实验配置

def experiment_config():

    project_root = (
        Path(__file__).resolve().parents[1]
    )

    files = sorted(
        (project_root / "app").rglob("*.py")
    )

    files += sorted((project_root / "opsmind_eval").glob("*.py"))
    files += [
        Path(__file__),
        Path(__file__).with_name(
            "run_cloudops_case.py"
        ),
        project_root / "data" / "runbooks.md",
        project_root / "data" / "corpus_manifest.json",
        project_root / "build_index.py",
        project_root / "requirements.txt",
        Path(__file__).with_name("evaluate_cloudops.py"),
        Path(__file__).with_name("run_cloudops_parallel.py")
    ]

    digest = hashlib.sha256()

    for path in files:

        if path.is_file():

            digest.update(
                str(
                    path.relative_to(project_root)
                ).encode()
            )

            digest.update(path.read_bytes())

    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=BENCH_ROOT,
        text=True
    ).strip()

    return {
        "provider": os.getenv(
            "OPSMIND_LLM_PROVIDER",
            "ollama"
        ),

        "model": os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-flash"
        ),

        "telemetry_max_metrics": os.getenv(
            "OPSMIND_TELEMETRY_MAX_METRICS"
        ),

        "reranker_device": os.getenv(
            "RERANKER_DEVICE",
            "cpu"
        ),

        "max_tool_calls": MAX_TOOL_CALLS,
        "experiment_revision": "offline_eval_v1",
        "port_rank": os.getenv("OPSMIND_PORT_RANK") == "1",
        "page_bm25": os.getenv("OPSMIND_PAGE_BM25") == "1",
        "embedding_model": "qwen3-embedding:0.6b",
        "reranker_model": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",

        "agent_variant": os.getenv(
            "OPSMIND_AGENT_VARIANT",
            "v1_recorded"
        ),

        "benchmark_revision": revision,
        "official_contract_sha256": hashlib.sha256(
            (BENCH_ROOT / "agents/cloudops_agent/runtime/contracts.py").read_bytes()
        ).hexdigest(),
        "official_evaluator_sha256": hashlib.sha256(
            (BENCH_ROOT / "agents/cloudops_agent/evaluation.py").read_bytes()
        ).hexdigest(),

        "dataset_root": str(DATA_ROOT),

        "dataset_release_sha256": hashlib.sha256(
            (DATA_ROOT / "release.json").read_bytes()
        ).hexdigest(),

        "code_hash": digest.hexdigest()
    }


# 3. 寻找故障案例

def discover_cases():

    root = (
        DATA_ROOT
        / "benchmark"
        / "boutique"
    )

    return [
        path.parent
        for path in sorted(
            root.glob("*/*/metadata.json")
        )
        if (
            (
                path.parent / "tool_cache.json"
            ).is_file()
            and (
                path.parent / "raw_data"
            ).is_dir()
        )
    ]


# 4. 创建独立故障快照

def prepare_snapshot(case_path, run_dir):

    snapshot = run_dir / "snapshot"

    snapshot.mkdir()

    shutil.copy2(
        case_path / "tool_cache.json",
        snapshot / "tool_cache.json"
    )

    shutil.copytree(
        case_path / "raw_data",
        snapshot / "raw_data"
    )

    if (case_path / "code").is_dir():

        shutil.copytree(
            case_path / "code",
            snapshot / "code"
        )

    return snapshot


# 5. 等待 MCP Server 启动

def wait_for_server(process, timeout=30):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if process.poll() is not None:

            raise RuntimeError(
                "MCP Server exited during startup"
            )

        try:

            with socket.create_connection(
                ("127.0.0.1", PORT),
                timeout=1
            ):

                return

        except OSError:

            time.sleep(0.5)

    raise TimeoutError(
        "MCP Server startup timeout"
    )


# 6. 关闭 MCP Server

def stop_server(process):

    if (
        process is None
        or process.poll() is not None
    ):
        return

    process.terminate()

    try:

        process.wait(timeout=10)

    except subprocess.TimeoutExpired:

        process.kill()
        process.wait()


# 7. 判断是否可以重试

def is_retryable(exc):

    pending = [exc]
    visited = set()

    while pending:

        error = pending.pop()

        if id(error) in visited:
            continue

        visited.add(id(error))

        if isinstance(error, TimeoutError):

            return True

        if type(error).__name__ in {
            "APIConnectionError",
            "APITimeoutError",
            "ConnectError",
            "ReadTimeout",
            "ConnectTimeout",
            "RemoteProtocolError"
        }:

            return True

        status = getattr(
            error,
            "status_code",
            None
        )

        if status in {
            408,
            429,
            500,
            502,
            503,
            504
        }:

            return True

        for nested in (
            error.__cause__,
            error.__context__
        ):

            if nested is not None:

                pending.append(nested)

        pending.extend(
            getattr(
                error,
                "exceptions",
                []
            )
        )

    return False


# 8. 实验编号和保存路径

def result_key(result):

    return (
        result["system"],
        result["category"],
        str(result["case_id"]),
        result["mode"]
    )


def make_result(case_path, mode):

    return {
        "system": "boutique",
        "category": case_path.parent.name,
        "case_id": case_path.name,
        "mode": mode,
        "run_id": uuid.uuid4().hex,
        "status": "failed"
    }


def get_run_dir(result):

    return (
        OUTPUT_ROOT
        / f"{result['category']}-{result['case_id']}"
        / result["mode"]
        / result["run_id"]
    )


# 9. V2 审计数据统计

def summarize_audit(path):

    counts = {
        "llm_requests": 0,
        "llm_responses": 0,
        "responses_with_usage": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,

        "tool_dispatches": 0,
        "mcp_dispatches": 0,
        "rag_dispatches": 0,
        "tool_observations": 0,

        "duplicate_rejections": 0,
        "budget_rejections": 0,

        "validation_failures": 0,
        "validation_successes": 0,

        "correction_requests": 0,
        "malformed_lines": 0,
        "verified_retrieval_routes": 0,
        "tool_error_observations": 0,
        "empty_observations": 0
    }

    if not path.is_file():

        return counts

    with path.open(
        encoding="utf-8"
    ) as handle:

        for line in handle:

            try:

                event = json.loads(line)

            except json.JSONDecodeError:

                counts["malformed_lines"] += 1
                continue

            kind = event.get("event")

            if kind == "llm_request":

                counts["llm_requests"] += 1

                if event.get("stage") == "correction":

                    counts["correction_requests"] += 1

            elif kind == "llm_response":

                counts["llm_responses"] += 1

                usage = (
                    event.get("message", {})
                    .get("usage_metadata")
                    or {}
                )

                if (
                    "input_tokens" in usage
                    and "output_tokens" in usage
                ):

                    counts["responses_with_usage"] += 1

                    counts["input_tokens"] += (
                        usage["input_tokens"]
                    )

                    counts["output_tokens"] += (
                        usage["output_tokens"]
                    )

                    details = (
                        usage.get(
                            "input_token_details"
                        )
                        or {}
                    )

                    counts["cache_read_tokens"] += (
                        details.get("cache_read")
                        or 0
                    )

            elif kind == "tool_dispatch":

                calls = event.get(
                    "calls",
                    []
                )

                counts["tool_dispatches"] += (
                    len(calls)
                )

                counts["rag_dispatches"] += sum(
                    c.get("name") == "search_runbook"
                    for c in calls
                )

                counts["mcp_dispatches"] += sum(
                    c.get("name") != "search_runbook"
                    for c in calls
                )

            elif kind == "tool_observations":

                counts["tool_observations"] += len(
                    event.get("messages", [])
                )
                kinds = event.get("observation_kinds", [])
                counts["tool_error_observations"] += kinds.count("tool_error")
                counts["empty_observations"] += kinds.count("empty")

            elif kind == "retrieval_route":
                counts["verified_retrieval_routes"] += int(
                    event.get("verified") is True
                )

            elif kind == "tool_rejected":

                counts["duplicate_rejections"] += len(
                    event.get("duplicates", [])
                )

                counts["budget_rejections"] += len(
                    event.get("over_budget", [])
                )

            elif kind == "validation":

                if event.get("valid"):

                    counts["validation_successes"] += 1

                else:

                    counts["validation_failures"] += 1

    return counts


# 10. 执行单次实验

async def evaluate_case(case_path, result):

    run_dir = get_run_dir(result)

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    audit_path = (
        run_dir / "agent_audit.jsonl"
    )

    result["agent_variant"] = os.getenv(
        "OPSMIND_AGENT_VARIANT",
        "v1_recorded"
    )

    result["agent_audit_path"] = str(
        audit_path
    )
    result["experiment_revision"] = "offline_eval_v1"

    process = None

    start = time.perf_counter()

    old_url = os.environ.get(
        "CLOUDOPS_MCP_URL"
    )

    print("\n===== Running =====")

    print(
        "Case:",
        result["category"],
        result["case_id"]
    )

    print("Mode:", result["mode"])

    print(
        "Agent variant:",
        result["agent_variant"]
    )

    try:

        metadata = read_json(
            case_path / "metadata.json"
        )

        snapshot = prepare_snapshot(
            case_path,
            run_dir
        )

        trace_path = (
            run_dir / "trace.jsonl"
        )

        env = os.environ.copy()

        env.update({

            "CLOUDOPSBENCH_CASE_PATH":
                str(snapshot),

            "CLOUDOPSBENCH_SYSTEM":
                "boutique",

            "CLOUDOPSBENCH_FAULT_CATEGORY":
                result["category"],

            "CLOUDOPSBENCH_RUN_ID":
                result["run_id"],

            "CLOUDOPSBENCH_TRACE_PATH":
                str(trace_path),

            "CLOUDOPSBENCH_MCP_HOST":
                "127.0.0.1",

            "CLOUDOPSBENCH_MCP_PORT":
                str(PORT),

            "CLOUDOPSBENCH_MAX_TOOL_CALLS":
                str(MAX_TOOL_CALLS)
        })

        with (run_dir / "server.log").open(
            "w",
            encoding="utf-8"
        ) as log_file:

            try:

                with socket.socket() as probe:

                    probe.bind(
                        ("127.0.0.1", PORT)
                    )

                process = subprocess.Popen(
                    [
                        str(SERVER_PYTHON),
                        "-m",
                        "cloudopsbench_mcp"
                    ],
                    cwd=str(BENCH_ROOT),
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT
                )

                wait_for_server(process)

                os.environ["CLOUDOPS_MCP_URL"] = (
                    f"http://127.0.0.1:{PORT}/mcp"
                )

                agent_result = await asyncio.wait_for(
                    run_case(
                        namespace=metadata["namespace"],
                        query=metadata["query"],
                        mode=result["mode"],
                        raw_data_path=snapshot / "raw_data",
                        audit_path=audit_path
                    ),
                    timeout=600
                )

                result.update(agent_result)

                result["status"] = "completed"

                print(
                    "Diagnosis:",
                    result["answer"]
                )

            finally:

                stop_server(process)

    except Exception as exc:

        result["status"] = "failed"

        result["error"] = repr(exc)

        result["retryable"] = (
            is_retryable(exc)
        )

        print(
            "Experiment failed:",
            repr(exc)
        )

        print(
            "Retryable:",
            result["retryable"]
        )

    finally:

        if old_url is None:

            os.environ.pop(
                "CLOUDOPS_MCP_URL",
                None
            )

        else:

            os.environ["CLOUDOPS_MCP_URL"] = (
                old_url
            )

    result["wall_seconds"] = (
        time.perf_counter() - start
    )

    # 无论成功或失败，都统计已有审计数据

    result["audit_exists"] = (
        audit_path.is_file()
    )

    try:

        result["audit_usage"] = (
            summarize_audit(audit_path)
        )

    except Exception as exc:

        result["audit_summary_error"] = (
            repr(exc)
        )

    save_json(
        run_dir / "result.json",
        result
    )

    # 成功实验的临时快照清理

    if (
        result["status"] == "completed"
        and os.getenv(
            "OPSMIND_CLEAN_SNAPSHOTS"
        ) == "1"
    ):

        snapshot_path = (
            run_dir / "snapshot"
        )

        trace_path = (
            run_dir / "trace.jsonl"
        )

        if (
            snapshot_path.is_dir()
            and trace_path.is_file()
            and trace_path.stat().st_size > 0
            and (
                run_dir / "result.json"
            ).is_file()
        ):

            try:

                shutil.rmtree(
                    snapshot_path
                )

                print(
                    "Snapshot cleaned:",
                    snapshot_path
                )

            except OSError as exc:

                print(
                    "Snapshot cleanup failed:",
                    repr(exc)
                )

    print("Saved to:", run_dir)

    return result


# 11. 更新实验汇总

def update_summary(
    results,
    result,
    summary_path
):

    results[
        result_key(result)
    ] = result

    save_json(
        summary_path,
        list(results.values())
    )


# 12. 恢复中断实验

def recover_active(
    manifest,
    manifest_path,
    summary_path,
    results
):

    active = manifest.get("active")

    if active is None:
        return

    run_dir = get_run_dir(active)

    result_path = (
        run_dir / "result.json"
    )

    if result_path.exists():

        result = read_json(
            result_path
        )

    else:

        result = {
            **active,
            "status": "failed",
            "error": "Interrupted before result was saved",
            "retryable": True,
            "interrupted": True
        }

        save_json(
            result_path,
            result
        )

    update_summary(
        results,
        result,
        summary_path
    )

    manifest["active"] = None

    save_json(
        manifest_path,
        manifest
    )

    print(
        "Recovered:",
        result_key(result)
    )


# 13. 创建实验计划

def create_plan(args):

    cases = discover_cases()

    if args.category:

        cases = [
            case
            for case in cases
            if case.parent.name == args.category
        ]

    # 遥测候选案例筛选

    if args.telemetry:

        cases = [
            case
            for case in cases
            if (
                (
                    case
                    / "raw_data"
                    / "metrics.csv"
                ).is_file()

                and (
                    case
                    / "raw_data"
                    / "alert.json"
                ).is_file()
            )
        ]

    # 遥测数据质量检查

    if args.telemetry:

        from app.cloudops_metrics import (
            analyze_snapshot
        )

        valid_cases = []

        limit = os.getenv(
            "OPSMIND_TELEMETRY_MAX_METRICS"
        )

        max_metrics = (
            int(limit)
            if limit
            else None
        )

        for case in cases:

            try:

                raw = analyze_snapshot(
                    case / "raw_data",
                    top_k=10,
                    view="raw",
                    max_metrics=max_metrics
                )

                statistics = analyze_snapshot(
                    case / "raw_data",
                    top_k=10,
                    view="statistics",
                    max_metrics=max_metrics
                )

                valid = (
                    raw["status"] == "success"

                    and statistics["status"] == "success"

                    and raw.get(
                        "evaluated_metrics",
                        0
                    ) > 0

                    and raw.get("metric_names")
                    == statistics.get("metric_names")

                    and raw.get("history_samples")
                    == statistics.get("history_samples")

                    and raw.get("recent_samples")
                    == statistics.get("recent_samples")

                    and raw.get("alert_start")
                    == statistics.get("alert_start")

                    and raw.get("alert_end")
                    == statistics.get("alert_end")
                )

                if valid:

                    valid_cases.append(case)

                else:

                    print(
                        "Telemetry excluded:",
                        case
                    )

            except Exception as exc:

                print(
                    "Telemetry excluded:",
                    case,
                    repr(exc)
                )

        cases = valid_cases

        print(
            "Eligible telemetry cases:",
            len(cases)
        )

    cases = cases[
        :args.limit or 1
    ]

    if not cases:

        raise RuntimeError(
            "No benchmark cases found"
        )

    modes = args.modes or (
        TELEMETRY_MODES
        if args.telemetry
        else MAIN_MODES
    )

    jobs = []

    for index, case_path in enumerate(cases):

        ordered_modes = (
            modes
            if index % 2 == 0
            else modes[::-1]
        )

        for mode in ordered_modes:

            jobs.append({

                "case_path": str(
                    case_path.relative_to(
                        DATA_ROOT
                    )
                ),

                "mode": mode
            })

    batch_id = uuid.uuid4().hex

    summary_path = (
        OUTPUT_ROOT
        / f"summary-{batch_id}.json"
    )

    manifest_path = (
        OUTPUT_ROOT
        / f"manifest-{batch_id}.json"
    )

    manifest = {
        "batch_id": batch_id,
        "config": experiment_config(),
        "jobs": jobs,
        "active": None
    }

    save_json(
        summary_path,
        []
    )

    save_json(
        manifest_path,
        manifest
    )

    return (
        summary_path,
        manifest_path,
        manifest
    )


# 14. 加载旧实验计划

def resume_plan(summary_path):

    if not summary_path.name.startswith(
        "summary-"
    ):

        raise ValueError(
            "Please provide a summary JSON file"
        )

    manifest_path = (
        summary_path.with_name(
            summary_path.name.replace(
                "summary-",
                "manifest-",
                1
            )
        )
    )

    manifest = read_json(
        manifest_path
    )

    if manifest["config"] != experiment_config():

        raise RuntimeError(
            "Experiment configuration changed. "
            "Start a new batch instead of mixing results."
        )

    return (
        summary_path,
        manifest_path,
        manifest
    )


# 15. 批量实验主程序

async def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int
    )

    parser.add_argument(
        "--category"
    )

    parser.add_argument(
        "--telemetry",
        action="store_true"
    )

    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MAIN_MODES
    )

    parser.add_argument(
        "--resume",
        type=Path
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=1
    )

    parser.add_argument(
        "--retry-failed",
        action="store_true"
    )

    args = parser.parse_args()

    if (
        args.limit is not None
        and args.limit < 1
    ):

        parser.error(
            "--limit must be positive"
        )

    if args.retries < 0:

        parser.error(
            "--retries cannot be negative"
        )

    if args.telemetry and args.modes:

        parser.error(
            "--telemetry and --modes cannot be combined"
        )

    if args.resume and (
        args.limit is not None
        or args.category
        or args.telemetry
        or args.modes
    ):

        parser.error(
            "Resume uses the saved experiment plan"
        )

    existing = os.environ.get(
        "NO_PROXY",
        ""
    )

    os.environ["NO_PROXY"] = ",".join(
        filter(
            None,
            [
                existing,
                "localhost",
                "127.0.0.1",
                "::1"
            ]
        )
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.resume:

        summary_path, manifest_path, manifest = (
            resume_plan(args.resume)
        )

    else:

        summary_path, manifest_path, manifest = (
            create_plan(args)
        )

    results = {
        result_key(row): row
        for row in read_json(summary_path)
    }

    recover_active(
        manifest,
        manifest_path,
        summary_path,
        results
    )

    jobs = manifest["jobs"]

    print("\n===== Experiment Plan =====")

    print("Summary:", summary_path)

    print(
        "Planned experiments:",
        len(jobs)
    )

    # 16. 实验执行循环

    for index, job in enumerate(
        jobs,
        start=1
    ):

        case_path = (
            DATA_ROOT / job["case_path"]
        )

        mode = job["mode"]

        key = (
            "boutique",
            case_path.parent.name,
            case_path.name,
            mode
        )

        previous = results.get(key)

        if previous:

            if previous["status"] == "completed":

                print(
                    "Skipping completed:",
                    key
                )

                continue

            if not (
                args.retry_failed
                or previous.get("interrupted")
            ):

                print(
                    "Skipping previously failed:",
                    key
                )

                continue

        print(
            f"\nProgress: {index}/{len(jobs)}"
        )

        for attempt in range(
            args.retries + 1
        ):

            result = make_result(
                case_path,
                mode
            )

            result["batch_id"] = (
                manifest["batch_id"]
            )

            result["attempt"] = (
                attempt + 1
            )

            manifest["active"] = (
                result.copy()
            )

            save_json(
                manifest_path,
                manifest
            )

            result = await evaluate_case(
                case_path,
                result
            )

            update_summary(
                results,
                result,
                summary_path
            )

            manifest["active"] = None

            save_json(
                manifest_path,
                manifest
            )

            if result["status"] == "completed":

                break

            if not result.get("retryable"):

                break

            if attempt < args.retries:

                delay = min(
                    10 * 2 ** attempt,
                    60
                )

                print(
                    f"Retrying after {delay} seconds"
                )

                await asyncio.sleep(delay)

    # 17. 输出最终结果

    completed = sum(
        row["status"] == "completed"
        for row in results.values()
    )

    failed = sum(
        row["status"] == "failed"
        for row in results.values()
    )

    print("\n===== Batch Finished =====")

    print(
        "Total experiments:",
        len(jobs)
    )

    print("Completed:", completed)

    print("Failed:", failed)

    print(
        "Pending:",
        len(jobs) - completed - failed
    )

    print("Summary:", summary_path)


if __name__ == "__main__":

    asyncio.run(main())
