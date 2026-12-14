import json
import time
import socket
import asyncio
import argparse
import hashlib

from pathlib import Path
from collections import deque
from concurrent.futures import (
    ProcessPoolExecutor,
    wait,
    FIRST_COMPLETED
)

from benchmarks import run_cloudops_batch as batch


BASE_PORT = 18082


# 1. Worker 执行单次实验

def run_worker(case_path, result, port):

    batch.PORT = port

    result["worker_port"] = port

    return asyncio.run(
        batch.evaluate_case(case_path, result)
    )


# 2. 检查并发端口

def check_ports(workers):

    for index in range(workers):

        port = BASE_PORT + index

        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))

            except OSError:
                raise RuntimeError(
                    f"Port {port} is already occupied"
                )


# 3. 记录并发脚本版本

def script_hash():

    return hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()


# 4. 创建或恢复实验计划

def load_plan(args):

    if args.resume:

        summary_path, manifest_path, manifest = (
            batch.resume_plan(args.resume)
        )

        if manifest.get("parallel_script_hash") != script_hash():
            raise RuntimeError(
                "Parallel runner version changed"
            )

        workers = manifest["workers"]

        if args.workers is not None:
            if args.workers != workers:
                raise ValueError(
                    "Worker count cannot change when resuming"
                )

    else:

        workers = args.workers or 2

        summary_path, manifest_path, manifest = (
            batch.create_plan(args)
        )

        manifest.update({
            "workers": workers,
            "parallel_script_hash": script_hash(),
            "parallel_active": {}
        })

        batch.save_json(manifest_path, manifest)

    return (
        summary_path,
        manifest_path,
        manifest,
        workers
    )


# 5. 恢复中断的实验

def recover_active(
    manifest,
    manifest_path,
    summary_path,
    results
):

    active = manifest["parallel_active"]

    for result in active.values():

        path = batch.get_run_dir(result) / "result.json"

        if path.exists():

            result = batch.read_json(path)

        else:

            result.update({
                "status": "failed",
                "error": "Interrupted experiment",
                "interrupted": True,
                "retryable": True
            })

            batch.save_json(path, result)

        batch.update_summary(
            results,
            result,
            summary_path
        )

    manifest["parallel_active"] = {}

    batch.save_json(manifest_path, manifest)


# 6. 获取尚未完成的任务

def pending_jobs(manifest, results, retry_failed):

    jobs = deque()

    for job in manifest["jobs"]:

        case_path = batch.DATA_ROOT / job["case_path"]

        key = (
            "boutique",
            case_path.parent.name,
            case_path.name,
            job["mode"]
        )

        previous = results.get(key)

        if previous:

            if previous["status"] == "completed":
                print("Skipping completed:", key)
                continue

            if not (
                retry_failed
                or previous.get("interrupted")
            ):
                print("Skipping failed:", key)
                continue

        jobs.append((job, 1))

    return jobs


# 7. 主进程调度

def run_parallel(
    jobs,
    results,
    manifest,
    manifest_path,
    summary_path,
    workers,
    retries
):

    # 每个 Worker 拥有独立的 Python 进程

    pools = [
        ProcessPoolExecutor(max_workers=1)
        for _ in range(workers)
    ]

    available = list(range(workers))
    running = {}

    start = time.perf_counter()

    try:

        while jobs or running:

            # 分配空闲 Worker

            while jobs and available:

                slot = available.pop(0)

                job, attempt = jobs.popleft()

                case_path = (
                    batch.DATA_ROOT / job["case_path"]
                )

                result = batch.make_result(
                    case_path,
                    job["mode"]
                )

                result.update({
                    "batch_id": manifest["batch_id"],
                    "attempt": attempt,
                    "worker_slot": slot,
                    "worker_port": BASE_PORT + slot
                })

                # 执行前保存任务状态

                manifest["parallel_active"][str(slot)] = result

                batch.save_json(
                    manifest_path,
                    manifest
                )

                print(
                    "\nSubmitting:",
                    result["category"],
                    result["case_id"],
                    result["mode"],
                    "Worker:", slot,
                    "Attempt:", attempt
                )

                future = pools[slot].submit(
                    run_worker,
                    case_path,
                    result,
                    BASE_PORT + slot
                )

                running[future] = (
                    slot,
                    job,
                    attempt,
                    result
                )

            if not running:
                continue

            # 等待任意一个实验完成

            done, _ = wait(
                running,
                return_when=FIRST_COMPLETED
            )

            for future in done:

                slot, job, attempt, original = (
                    running.pop(future)
                )

                try:

                    result = future.result()

                except Exception as exc:

                    path = (
                        batch.get_run_dir(original)
                        / "result.json"
                    )

                    if path.exists():

                        result = batch.read_json(path)

                    else:

                        result = {
                            **original,
                            "status": "failed",
                            "error": repr(exc),
                            "retryable": False
                        }

                        batch.save_json(path, result)

                # 只有主进程写入汇总文件

                batch.update_summary(
                    results,
                    result,
                    summary_path
                )

                manifest["parallel_active"].pop(
                    str(slot), None
                )

                batch.save_json(
                    manifest_path,
                    manifest
                )

                available.append(slot)

                completed = sum(
                    row["status"] == "completed"
                    for row in results.values()
                )

                print(
                    "\nFinished:",
                    batch.result_key(result),
                    result["status"]
                )

                print(
                    "Completed:",
                    completed,
                    "/",
                    len(manifest["jobs"])
                )

                # 临时错误有限重试

                if (
                    result["status"] == "failed"
                    and result.get("retryable")
                    and attempt <= retries
                ):

                    delay = min(
                        10 * 2 ** (attempt - 1),
                        60
                    )

                    print(
                        f"Retrying after {delay} seconds"
                    )

                    time.sleep(delay)

                    jobs.append(
                        (job, attempt + 1)
                    )

    except KeyboardInterrupt:

        print("\nInterrupted. Checkpoint retained.")
        print("Resume using:", summary_path)

        raise

    finally:

        for pool in pools:

            pool.shutdown(
                wait=True,
                cancel_futures=True
            )

    elapsed = time.perf_counter() - start

    print("\n===== Parallel Execution Finished =====")
    print("Workers:", workers)
    print("Wall time:", round(elapsed, 2), "seconds")


# 8. 主程序

def main():

    import os

    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int)
    parser.add_argument("--category")
    parser.add_argument("--workers", type=int)

    parser.add_argument(
        "--telemetry",
        action="store_true"
    )

    parser.add_argument(
        "--modes",
        nargs="+",
        choices=batch.MAIN_MODES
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

    if args.workers is not None:
        if not 1 <= args.workers <= 16:
            parser.error("--workers must be between 1 and 16")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    if args.retries < 0:
        parser.error("--retries cannot be negative")

    if args.telemetry and args.modes:
        parser.error("--telemetry and --modes cannot be combined")

    if args.modes and len(set(args.modes)) != len(args.modes):
        parser.error("Duplicate experiment modes")

    if args.resume and (
        args.limit is not None
        or args.category
        or args.telemetry
        or args.modes
    ):
        parser.error(
            "Resume uses the saved experiment plan"
        )

    existing = os.environ.get("NO_PROXY", "")

    os.environ["NO_PROXY"] = ",".join(
        filter(
            None,
            [existing, "localhost", "127.0.0.1", "::1"]
        )
    )

    batch.OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        summary_path,
        manifest_path,
        manifest,
        workers
    ) = load_plan(args)

    check_ports(workers)

    results = {
        batch.result_key(row): row
        for row in batch.read_json(summary_path)
    }

    recover_active(
        manifest,
        manifest_path,
        summary_path,
        results
    )

    jobs = pending_jobs(
        manifest,
        results,
        args.retry_failed
    )

    print("\n===== Parallel Experiment Plan =====")
    print("Workers:", workers)
    print("Total experiments:", len(manifest["jobs"]))
    print("Pending jobs:", len(jobs))
    print("Summary:", summary_path)

    if jobs:

        run_parallel(
            jobs,
            results,
            manifest,
            manifest_path,
            summary_path,
            workers,
            args.retries
        )

    completed = sum(
        row["status"] == "completed"
        for row in results.values()
    )

    failed = sum(
        row["status"] == "failed"
        for row in results.values()
    )

    print("\n===== Batch Finished =====")
    print("Total experiments:", len(manifest["jobs"]))
    print("Completed:", completed)
    print("Failed:", failed)
    print("Pending:", len(manifest["jobs"]) - completed - failed)
    print("Summary:", summary_path)


if __name__ == "__main__":

    main()