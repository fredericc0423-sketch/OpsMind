# Recorded experiment results

The following aggregate values were recomputed from the final two score JSON files (2,426 records). Failed runs are included in the denominators. The raw logs, private corpus and original run manifests remain outside the public repository. The clean source is not byte-identical to the archived experiment version.

| Group | Mode | Cases | Completed | CA | FA | JRA |
|---|---|---:|---:|---:|---:|---:|
| A | baseline | 550 | 544 | 86.55% | 72.91% | 70.73% |
| B | dense | 550 | 549 | 87.64% | 72.73% | 71.27% |
| C | hybrid | 550 | 549 | 88.00% | 73.64% | 71.64% |
| D | rag | 550 | 542 | 86.36% | 71.09% | 69.64% |
| E | raw_metrics | 113 | 113 | 81.42% | 38.94% | 36.28% |
| F | statistical | 113 | 113 | 83.19% | 40.71% | 35.40% |

### Matched telemetry subset (113 cases)

| Group | Cases | JRA |
|---|---:|---:|
| A | 113 | 32.74% |
| B | 113 | 33.63% |
| C | 113 | 34.51% |
| D | 113 | 33.63% |
| E | 113 | 36.28% |
| F | 113 | 35.40% |

A–D use all 550 cases; E–F use the 113 telemetry-eligible cases. Compare E/F only against matched cases. These results are development-informed, not an independent holdout. Accuracy differences between retrieval strategies are small and do not establish statistically significant gains. The full study had interrupted runs and a change in concurrency; final-batch completion is not an uninterrupted-run success rate. Do not infer total API cost from final-batch tokens. The separate FastAPI demo was not evaluated by this benchmark.
