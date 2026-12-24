# OpsMind — Evidence-aware LLM Agent for Cloud-Native Incident Diagnosis

A research prototype for budget-constrained root cause analysis on Cloud-OpsBench, with a separate FastAPI demonstration of incident investigation and simulated approval-based remediation.

## Offline evaluation

Run these commands from the repository root with Python 3.10+ to replay the published predictions and retrieval rankings. No API key, model server or live cluster is required.

```bash
python opsmind_topk.py
python -m opsmind_eval
python -m unittest opsmind_eval.test_offline -v
```

- **Diagnosis** · The first command uses cached per-candidate verdicts. In the dense retrieval group, the YAML port rule corrected 5 of 550 historical predictions, moving Top-1 from 392 to 397 hits. Use this CSV for exact Top-K results.
- **Retrieval** · The second command also demonstrates how to estimate diagnosis bounds from Top-1 scores alone. On 16 exploratory retrieval questions, reordering only the first five BM25 pages raised MRR@5 from 0.752 to 0.846 and preserved Recall@5 at 1.0.

See [evaluation methods and limitations](docs/OFFLINE_EVAL.md) for the input data, optional feature flags and output paths.

## Architecture

```text
Cloud-OpsBench snapshot → MCP read-only tools → LangGraph agent
                                   ↓                 ↑
                        Dense / BM25 + RRF / rerank   |
                                   ↓                 |
                        Partitioned evidence memory  |
                                   ↓                 |
                    Optional raw telemetry / Z-score + EWMA
                                   ↓
                    Structured prediction + contract validation
                                   ↓
                      One bounded correction if invalid
                                   ↓
                         Official evaluation + audit logs
```

The research agent enforces a shared 20-tool budget. It deduplicates selected read-only snapshot requests, keeps tool evidence separate from general runbook guidance, and validates structured output without consulting golden labels. It uses DeepSeek or Ollama, LangChain/LangGraph, Chroma, BM25, RRF and a multilingual cross-encoder. The FastAPI demo uses synthetic metrics and logs; it is **not** the benchmark execution path or a production remediation system.

## Layout

- `app/`: model clients, retrieval, anomaly detection, public contract, demo API, approval and verification.
- `benchmarks/`: research agent, experiment runner, parallel scheduler, official scoring, audit and statistical helpers.
- `tests/`: retained regression tests; includes offline agent helper checks and statistical tests.
- `scripts/collect_runbooks.py`: optional knowledge-source collection.
- `data/runbooks.example.md`: small original example; `corpus_manifest.json`: historical corpus source metadata.
- `docs/EXPERIMENTS.md`: recorded aggregate results and limitations.

## Quick start (local demo, Python 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
# Only on a fresh clone, not over a research corpus:
if (-not (Test-Path data/runbooks.md)) { Copy-Item data/runbooks.example.md data/runbooks.md }
python build_index.py
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

On Linux/macOS activate with `source .venv/bin/activate`. Open `http://127.0.0.1:8000/docs`; endpoints include `/health`, `/chat`, `/diagnose`, `/action/start` and `/action/resume`. For `/chat`, send `{"question":"Check order-service CPU and logs", "thread_id":"demo-1"}`. Do not expose the unauthenticated demo to the public internet. Restart actions are simulated only. Chat memory is in-process; action state uses SQLite.

Docker Desktop: prepare `data/runbooks.md` as above; then `docker compose build`, `docker compose run --rm opsmind python build_index.py`, `docker compose up -d`. The Compose service exposes `http://127.0.0.1:18080/docs` and connects to host Ollama. The data and runtime folders are bind-mounted. Rebuilding the index deletes old entries: use a fresh clone or back up the existing index first.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m benchmarks.check_v2_helpers
python -m pytest tests -q
```

The helper checks do not call an LLM or MCP. API tests mock the graph; the test imports can create local SQLite files. Full retrieval/benchmark integration requires local models, corpus and external benchmark data. See `benchmarks.check_final_preflight` for the full-data check.

## Research experiment setup

Use the original Cloud-OpsBench code and downloaded release data in separate directories, with the upstream MCP server installed in its own environment. The historical dataset release was v1.0.1; the original run manifests are the authoritative record for hashes and dependencies. Set the paths below if different from the historical Windows defaults. Do not use the small example runbook as the full research corpus.

```powershell
$env:CLOUDOPS_BENCH_ROOT = "D:\Cloud-OpsBench"
$env:CLOUDOPS_DATA_ROOT = "D:\CloudOpsHF"
$env:CLOUDOPS_OUTPUT_ROOT = "D:\CloudOpsRuns"
$env:CLOUDOPS_SERVER_PYTHON = "D:\Cloud-OpsBench\.venv\Scripts\python.exe"
$env:OPSMIND_AGENT_VARIANT = "v2"
$env:OPSMIND_LLM_PROVIDER = "deepseek"
$env:DEEPSEEK_MODEL = "deepseek-flash"
$env:DEEPSEEK_API_KEY = Read-Host "DeepSeek API key" -MaskInput
$env:RERANKER_DEVICE = "cpu"  # use cuda only with sufficient resources
```

Original corpus and vector index are not distributed here. `data/corpus_manifest.json` records the historical sources and hashes. To collect a new corpus, install `requirements-collector.txt`, run `python scripts/collect_runbooks.py`, then review the generated `data/runbooks_full.md` and manifest before copying it to `data/runbooks.md` and building the index. Source sites can change; a new collection is not guaranteed to reproduce the historical corpus. Verify each source's terms and attribution before redistributing content. The local archive retains the historical corpus, index and original source.

A small paid smoke run (requires the full environment):

```powershell
python -m benchmarks.run_cloudops_parallel --limit 1 --category performance --workers 1 --retries 0
```

Historical full experiment: A–D `--limit 550`, E/F `--limit 123 --telemetry`; actual eligible cases were 113. Use `python -m benchmarks.evaluate_cloudops <summary-path>` after execution. Start with low concurrency; the scheduler does not recover from all worker-process crashes. For exact historical reproduction/resume, restore the original archived source and its original configuration; the clean version has a different code hash. No experiments are started by the cleanup program.

## Scope and limitations

See [recorded results](docs/EXPERIMENTS.md). This project is an experimental implementation, not a production Kubernetes controller. It has no production authentication, no real remediation and no independently validated generalization claim. The public contract and official evaluator are supplied by Cloud-OpsBench; no upstream benchmark dataset, weights, database files or full third-party documentation are included. License selection for the original project code remains with the repository owner; check upstream notices separately.
