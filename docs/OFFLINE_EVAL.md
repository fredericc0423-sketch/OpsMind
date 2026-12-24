# Offline evaluation and replay

The two commands below use saved results. They do not start the agent, contact an LLM or read the original logs.

## Diagnosis

Run `python opsmind_topk.py` to write `outputs/topk/<timestamp>/OpsMind_TopK.csv`. This replays 3,867 candidates from 2,426 records. The compact fixture in `opsmind_eval/runs.json.gz` contains case identifiers, groups, statuses, predictions, extracted configuration signals and first-choice scores. It excludes raw tool responses and transcripts.

A candidate counts as a hit when the component and cause in the same prediction exactly match the reference pair. Failed runs stay in the denominator. Top-3 is a custom coverage measure across up to three predictions. It is separate from first-choice joint root cause accuracy (JRA).

| Group | Cases | Original JRA | Top-3 coverage | JRA after rule replay |
|---|---:|---:|---:|---:|
| A · No retrieval | 550 | 70.73% | 76.36% | 71.09% |
| B · Dense | 550 | 71.27% | 76.91% | 72.18% |
| C · Hybrid | 550 | 71.64% | 75.27% | 72.00% |
| D · Cross-encoder | 550 | 69.64% | 74.55% | 70.00% |
| E · Raw telemetry | 113 | 36.28% | 45.13% | 36.28% |
| F · Statistical summaries | 113 | 35.40% | 43.36% | 35.40% |

Compare E and F against the same 113 cases only. See [the original results](EXPERIMENTS.md). The rule can promote an existing prediction for the same component when the observed Kubernetes configuration uniquely supports a specific port mismatch. The rule uses no labels and makes no additional calls. It was developed using historical cases. The replay does not establish generalization to unseen incidents.

The script checks the fixture and cached verdicts before use. To recompute verdicts from the [Cloud-OpsBench index](https://huggingface.co/datasets/LLM4Ops/Cloud-OpsBench) (v1.0.1), use `python opsmind_topk.py --index /path/to/index.jsonl`. This checks first-choice CA, FA and JRA against the saved scores. No process or trajectory score is recomputed.

## Retrieval

Run `python -m opsmind_eval` and open `outputs/opsmind_eval/<timestamp>/OpsMind_Eval.html`. The diagnosis section of this report deliberately uses only historical first-choice scores and shows lower and upper bounds for unresolved ranks. Use the separate Top-K CSV above for cached exact matches.

The retrieval section replays saved URL rankings for 32 English questions over 69 pages and 5,523 chunks. The 16 development and 16 test questions are exploratory because the test results were inspected during development. Labels are manually selected URLs. Snapshot timings describe the original run.

| Method | MRR@5 | Recall@5 |
|---|---:|---:|
| Body BM25 | 0.7521 | 1.0000 |
| Body and title, filtering attribution chunks | 0.7969 | 0.9375 |
| Title weighting within the first five body-ranked pages | 0.8458 | 1.0000 |

The guarded method keeps the five-page pool fixed, so Recall@5 stays unchanged by construction. Page ranking results do not measure end-to-end root cause accuracy. Run `python -m opsmind_eval --chroma /path/to/chroma_db` to query the text of a compatible local Chroma database in read-only mode. This requires the original runbook collection.

## Optional experiment switches

Both switches default to off. They apply to new agent runs, which may incur API charges. Do not mix new runs with the archived batch.

- `OPSMIND_PAGE_BM25=1` enables guarded page ranking for ASCII BM25 queries with k at most five. It requires the complete runbooks with source URLs.
- `OPSMIND_PORT_RANK=1` enables the YAML rule after validation. The original selected position is logged for auditing. Install PyYAML for YAML parsing and its unit test.

Use `python -m unittest opsmind_eval.test_offline -v` for the offline checks. The YAML test is skipped when PyYAML is unavailable.
