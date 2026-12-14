"""No DeepSeek calls; checks local data, index and actual retrieval paths."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_corpus():
    from app.rag_store import RUNBOOK_PATH, CHROMA_DIR, get_vector_store
    from app.runbook_loader import load_runbook_chunks, load_runbook_documents
    from app.document_identity import get_chunk_id
    from langchain_core.documents import Document

    manifest_path = RUNBOOK_PATH.with_name("corpus_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    content = RUNBOOK_PATH.read_text(encoding="utf-8-sig")
    if digest(content.encode("utf-8")) != manifest["corpus_sha256"]:
        raise RuntimeError("Runbook file differs from corpus manifest")
    documents = load_runbook_documents()
    if len(documents) != manifest["documents"]:
        raise RuntimeError("Runbook section count differs from manifest")
    if not (CHROMA_DIR / "chroma.sqlite3").is_file():
        raise RuntimeError("Missing Chroma index. Build and verify it first.")
    chunks = load_runbook_chunks()
    expected = Counter(get_chunk_id(doc) for doc in chunks)
    # Only metadata and text; no cloud calls, no index writes.
    data = get_vector_store().get(include=["documents", "metadatas"])
    if len(data["documents"]) != len(data["metadatas"]) or len(data["ids"]) != len(data["documents"]):
        raise RuntimeError("Chroma result fields are inconsistent")
    actual = Counter(
        get_chunk_id(Document(page_content=text, metadata=meta or {}))
        for text, meta in zip(data["documents"], data["metadatas"])
    )
    print("Runbook documents:", len(documents))
    print("Expected chunks:", sum(expected.values()))
    print("Indexed chunks:", sum(actual.values()))
    print("Missing chunks:", sum((expected - actual).values()))
    print("Unexpected chunks:", sum((actual - expected).values()))
    if expected != actual or not expected:
        raise RuntimeError("Dense and BM25 corpora differ")
    print("Corpus/index parity: PASS")


def check_routes():
    # Use real tool entrypoint (not merely direct retrieval_pipeline calls).
    from app.tools.runbook import search_runbook
    import app.retrieval_pipeline as pipeline
    queries = [
        "Pod is Pending, node cordoned, failed scheduling events",
        "Readiness probe fails and service has no ready endpoints",
    ]
    old_mode = os.environ.get("OPSMIND_RETRIEVAL_MODE")
    old_dense = pipeline.get_vector_store
    old_hybrid = pipeline.search_hybrid
    old_rerank = pipeline.rerank_documents
    calls = Counter()

    def dense():
        calls["dense"] += 1
        return old_dense()

    def hybrid(*args, **kwargs):
        calls["hybrid"] += 1
        return old_hybrid(*args, **kwargs)

    def rerank(*args, **kwargs):
        calls["rerank"] += 1
        return old_rerank(*args, **kwargs)

    pipeline.get_vector_store = dense
    pipeline.search_hybrid = hybrid
    pipeline.rerank_documents = rerank
    try:
        for mode, expected in (
            ("dense", {"dense": 1}),
            ("hybrid", {"hybrid": 1}),
            ("rerank", {"hybrid": 1, "rerank": 1}),
        ):
            os.environ["OPSMIND_RETRIEVAL_MODE"] = mode
            for query in queries:
                calls.clear()
                text = search_runbook.invoke({"query": query})
                if dict(calls) != expected:
                    raise RuntimeError(f"Wrong retrieval branch: {mode}: {dict(calls)}")
                if not text.startswith(f"Retrieval mode: {mode}\n") or "Content:" not in text:
                    raise RuntimeError(f"No usable runbook result: {mode}")
            print(f"Actual {mode} tool route: PASS")
    finally:
        pipeline.get_vector_store = old_dense
        pipeline.search_hybrid = old_hybrid
        pipeline.rerank_documents = old_rerank
        if old_mode is None:
            os.environ.pop("OPSMIND_RETRIEVAL_MODE", None)
        else:
            os.environ["OPSMIND_RETRIEVAL_MODE"] = old_mode


def check_dataset(ad_path, ef_path):
    from benchmarks.run_cloudops_batch import discover_cases, DATA_ROOT
    from app.cloudops_metrics import analyze_snapshot
    cases = discover_cases()
    counts = Counter(case.parent.name for case in cases)
    print("Benchmark cases:", len(cases), dict(sorted(counts.items())))
    if len(cases) != 550:
        raise RuntimeError("Expected the frozen 550 Boutique cases")
    # Test label file existence only. Never expose answers to the agent.
    missing = [
        case for case in cases
        if not (DATA_ROOT / "process-label" / "boutique" /
                case.parent.name / case.name / "milestone.json").is_file()
    ]
    if missing:
        raise RuntimeError(f"Missing label files: {len(missing)}")
    if os.getenv("OPSMIND_TELEMETRY_MAX_METRICS"):
        raise RuntimeError("Unset telemetry metric limit for final experiment")
    candidates = []
    eligible = []
    for case in cases:
        raw_data = case / "raw_data"
        if not ((raw_data / "metrics.csv").is_file() and
                (raw_data / "alert.json").is_file()):
            continue
        candidates.append(case)
        try:
            raw = analyze_snapshot(raw_data, top_k=10, view="raw")
            stat = analyze_snapshot(raw_data, top_k=10, view="statistics")
            keys = ("metric_names", "history_samples", "recent_samples",
                    "alert_start", "alert_end")
            if (
                raw["status"] == stat["status"] == "success"
                and raw.get("evaluated_metrics", 0) > 0
                and all(raw.get(k) == stat.get(k) for k in keys)
            ):
                eligible.append(case)
        except Exception as exc:
            print("Telemetry excluded:", case.name, type(exc).__name__)
    print("Telemetry candidates:", len(candidates))
    print("Eligible telemetry cases:", len(eligible))
    if len(candidates) != 123 or len(eligible) != 113:
        raise RuntimeError("Telemetry cohort changed; compare with V1 case keys before proceeding")
    def read_keys(path, modes):
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if set(row["mode"] for row in rows) != set(modes):
            raise RuntimeError(f"Wrong experiment groups in {path}")
        by_mode = {}
        for mode in modes:
            keys = [
                (row["system"], row["category"], str(row["case_id"]))
                for row in rows if row["mode"] == mode
            ]
            if len(keys) != len(set(keys)):
                raise RuntimeError(f"Duplicate cases: {mode}")
            by_mode[mode] = set(keys)
        return by_mode

    full_keys = {("boutique", case.parent.name, case.name) for case in cases}
    telemetry_keys = {("boutique", case.parent.name, case.name) for case in eligible}
    for mode, keys in read_keys(ad_path, ("baseline", "dense", "hybrid", "rag")).items():
        if keys != full_keys:
            raise RuntimeError(f"Full-case set changed: {mode}")
    for mode, keys in read_keys(ef_path, ("raw_metrics", "statistical")).items():
        if keys != telemetry_keys:
            raise RuntimeError(f"Telemetry case set changed: {mode}")
    print("Exact V1 A-D and E-F case pairing: PASS")
    print("Dataset: PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ad", type=Path, required=True)
    parser.add_argument("--ef", type=Path, required=True)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    check_dataset(args.ad, args.ef)
    check_corpus()
    check_routes()
    print("Final preflight passed. No DeepSeek requests.")


if __name__ == "__main__":
    main()
