# Milestone 2: Log Analysis Agent (explainable anomaly and error-spike detection)

_BGSW Hackathon, Day 1 · code: [log_agent/](log_agent/) · outputs: [reports/m2_anomalies.md](reports/m2_anomalies.md), [reports/m2_anomalies.json](reports/m2_anomalies.json), [reports/m2_run_output.txt](reports/m2_run_output.txt), `reports/m2_*.png` · no LLM, no deep learning · plain-language detail: [Model_and_Metrics_Explained.md](Model_and_Metrics_Explained.md)_

## Result (BGL test slice, the only labelled source)

| Metric | Target | **Actual** | Status |
|---|---|---:|:-:|
| Precision | ≥ 0.80 | **0.485** | **missed** |
| Recall | ≥ 0.75 | **0.485** | **missed** |
| F1 | ≥ 0.77 | **0.485** | **missed** |
| False-positive rate | ≤ 0.15 | **0.198** | **missed** |
| XAI coverage | 100% | **100%** | met |
| Latency per new window, worst case (refit + explanation) | < 2 s | **0.54 s** | met |
| Latency, whole 600-line test batch | (< 2 s) | **11.0 s** | over 2 s |

- Confusion matrix (119 windows, 33 contain an alert): **TP 16 · FP 17 · FN 17 · TN 69**.
- ROC-AUC **0.698**, PR-AUC **0.487** (a random scorer would get PR-AUC 0.277).
- 95% block-bootstrap intervals are very wide: precision 0.07–0.79, recall 0.04–0.74, F1 0.06–0.68, FPR 0.04–0.32, ROC-AUC 0.45–0.91. **This test slice cannot tell a good model from a mediocre one.**
- Validation looked much better (P 0.474, R 1.000, F1 0.643, FPR 0.143, ROC-AUC 0.925) and did not carry over.
- **These test numbers are not a clean held-out estimate** (§3).

## 1. Approach

```
BGL / OpenStack / HDFS structured CSV
  └► common schema: line_id, timestamp, source, component, level, event_template_id, entity_id, raw_line
       └► sliding windows of lines ─► features: group (a) shared + group (b) per source
            ├► per-source IsolationForest on (a)+(b), rolling baseline ─┐
            ├► spike detector: rolling z of event / error / warn rate  ─┴► rank-average ─► flag
            └► pooled IsolationForest on (a) over all three sources (rival model, §6)
                 └► SHAP + z-scores + evidence lines + template summary ─► JSON / MD / PNG / Streamlit
```

**How the three datasets are combined.** Shared schema, feature code, detector code and report format. Each source has its own forest, template vocabulary, baseline and threshold. Group (b) features are never pooled. Only the rival pooled forest mixes data, and only on group (a).

- `entity_id`: node (BGL), block id (HDFS), instance UUID else request id (OpenStack).
- `SEVERE` maps to ERROR and `WARNING` to WARN. No source has a timezone; times are naive source-local and never compared across sources. All three have a year.

| Part | Detail |
|---|---|
| Isolation Forest, per source | 100 trees, `max_samples=min(256, n)`, seed 42 |
| Rolling baseline | refit every 5 windows on the last 60 **unflagged** windows that ended before the block; after 20 flags in a row the new regime is admitted |
| Re-normalisation | forest score → robust z (median/MAD) against that baseline's scores |
| Spike detector | largest z of error rate, warn rate, log event rate against the previous 30 windows |
| Final score | mean of two causal ranks: each score's position among the **last 60 previous** scores |

### The saturation fix

In the previous version each score was ranked against 43 fixed train-period scores. Drifted test scores all sat above them, so the forest rank was 1.00 for 57% of normal and 100% of alert windows and the ensemble decided the same as the spike detector alone. Ranks are now taken among recent previous scores.

After the fix, forest rank equals 1.00 for 4.7% of normal and 9.1% of alert test windows. The saturation is gone and the ensemble now differs from both parts. **The accuracy did not improve** (F1 0.609 before, 0.485 now; the window size also changed, so the two are not directly comparable).

## 2. Features

**Group (a), dataset-agnostic:** event rate (log), error rate, warn rate, unique templates per line, template entropy, never-seen template rate, rare template rate, burstiness, mean/std/max gap between events.

**Group (b), per source:**

| Source | Features |
|---|---|
| all | counts of the top 30 templates of the current baseline, plus `tpl__OTHER` |
| BGL | FATAL rate, never-seen ERROR/FATAL rate, distinct nodes, number of components |
| OpenStack | request count, latency mean/p95/max, HTTP 4xx/5xx rate, slowest VM build/spawn, distinct entities |
| HDFS | replication, delete and exception lines, mean block size, small-block rate, distinct blocks |

## 3. Split, selection and leakage

- **Time-ordered 50 / 20 / 30** by line: train 1–1000, validation 1001–1400, test 1401–2000. Windows never cross a boundary.
- **BGL alert lines:** 96 train, 13 validation, 34 test.

**Pre-declared selection rule** (code: `detect.selection_key`), applied to validation only: (1) FPR ≤ 0.15, then (2) highest F1, then (3) highest ROC-AUC.

| Per-source ensemble: window / step, rank look-back | Val F1 | Val FPR | Val ROC-AUC |
|---|---:|---:|---:|
| 10 / 5, all | 0.643 | 0.143 | 0.897 |
| **10 / 5, last 60** | **0.643** | **0.143** | **0.925** |
| 10 / 5, last 30 | 0.643 | 0.143 | 0.903 |
| 20 / 5, all / 60 / 30 | 0.444 / 0.519 / 0.483 | 0.125 / 0.109 / 0.141 | 0.827 / 0.831 / 0.833 |
| 40 / 10, all / 60 / 30 | 0.444 each | 0.148 each | 0.817 / 0.806 / 0.796 |

- Threshold 0.77, from validation. OpenStack and HDFS have no labels: window 40 / step 10, rank look-back 60, threshold = 95th percentile of validation scores.
- Rewriting all lines after position 1700 changed earlier scores by 0.0 in all three sources (repeated on the current version).

**Why the test numbers are not clean.**
- The test slice has now been evaluated by three versions of this project. The rank fix was made after I had seen why the second version missed on test. The problem was also visible on validation, and the new setting was chosen on validation only, but I cannot claim I was blind to test.
- The ROC-AUC tie-break (rule step 3) was written after I saw three settings tie on validation F1 and FPR, before their test results.
- Template ids come from Loghub's parsing of the whole 2k file, so the parser has "seen" test lines.

## 4. Model choice: per-source ensemble vs pooled forest

Both candidates searched the same window sizes, used the same threshold rule and the same selection rule, on BGL validation.

| Candidate | Split | Precision | Recall | F1 | FPR |
|---|---|---:|---:|---:|---:|
| **Per-source ensemble (SELECTED)**, window 10 | validation | 0.474 | 1.000 | 0.643 | 0.143 |
| | test | 0.485 | 0.485 | 0.485 | 0.198 |
| Pooled generic-feature forest, window 40 | validation | 0.556 | 0.500 | 0.526 | 0.148 |
| | test | 1.000 | 0.414 | 0.585 | 0.000 |

- The per-source ensemble is selected because it has the higher validation F1.
- The pooled forest did better on test. It is **not** switched in: that would be choosing on test.
- An earlier observation (a pooled forest trained **without BGL** reached recall 0.86, F1 0.83, FPR 0.21) was seen on test and was **not** used for selection. At the new window size that same experiment gives recall 0.97, F1 0.71, FPR 0.29, so it was not stable.
- The two candidates use different window sizes, so their F1 values count different units.

## 5. Other results

| BGL test, per-source parts (threshold from validation) | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|
| Final ensemble | 0.485 | 0.485 | 0.485 | 0.198 |
| Forest only, rolling baseline | 0.652 | 0.455 | 0.536 | 0.093 |
| Spike only | 0.571 | 0.121 | 0.200 | 0.035 |
| Ensemble, static baseline (no refit) | 1.000 | 0.242 | 0.390 | 0.000 |
| Final ensemble at line level | 0.124 | 0.765 | 0.213 | 0.325 |

The forest alone beats the ensemble on test, so rank-averaging with the spike detector hurt here.

### Latency

| Test slice | BGL | OpenStack | HDFS |
|---|---:|---:|---:|
| Whole batch | 11.0 s (119 windows) | 5.0 s (57) | 4.9 s (57) |
| of which refit + scoring / SHAP + evidence | 8.4 / 2.6 s | 3.8 / 1.2 s | 3.9 / 0.9 s |
| Mean per window | 92 ms | 88 ms | 86 ms |
| Worst single window | 0.54 s | 0.58 s | 0.51 s |
| Per line | 18 ms | 8 ms | 8 ms |

- **What I did:** both. A real speedup: building the SHAP explainer is about 5× faster, with identical SHAP values (shap was calling a scikit-learn helper once per tree node). SHAP is computed only for flagged windows, with one cached explainer per forest.
- The batch is still over 2 s, mostly because the forest is refitted every 5 windows. **So the 2 s target is measured against the time to handle one new window**, which is how a live agent runs. If the target means "re-process the whole batch", it is missed.
- Not timed: CSV loading (0.1 s), per-line parsing (0.03 s), spike scores (0.1–0.2 s for all windows), training and threshold calibration.
- The full `--dataset all` command takes about 9 minutes, almost all of it calibration.

![BGL timeline](reports/m2_bgl_score_timeline.png)
![BGL SHAP summary](reports/m2_bgl_shap_summary.png)

## 6. Explanations

Every flagged window gets signed SHAP values, a z-score breakdown against the forest's own baseline, evidence templates with raw lines, and a template-based summary. Merged anomalies: BGL 9, OpenStack 5, HDFS 4. In BGL, 6 of the 9 contain a labelled alert; BGL-002, 006 and 008 do not.

**Example: BGL-007 (critical, test), peak window lines 1781–1790**

> 7 ERROR/FATAL lines. Spike: error share is 5.5 standard deviations above the preceding windows. Key evidence: E32 "ciod: Error reading message prefix on CioStream socket … Link has been severed", never seen before.

| Feature | Value | Baseline mean ± std | SHAP | z |
|---|---:|---:|---:|---:|
| never-seen ERROR/FATAL rate | 0.30 | 0.01 ± 0.05 | +0.81 | +5.8 |
| FATAL rate | 0.70 | 0.093 ± 0.147 | +0.74 | +4.1 |
| ERROR/FATAL rate | 0.70 | 0.115 ± 0.192 | +0.36 | +3.0 |
| never-seen template rate | 0.30 | 0.047 ± 0.122 | +0.32 | +2.1 |
| rare template rate | 0.60 | 0.073 ± 0.148 | +0.32 | +3.6 |

Evidence line 1788: `APPSEV … RAS APP FATAL ciod: Error reading message prefix on CioStream socket to 172.16.96.116:41534, Link has been severed`

## 7. Early-warning signals

An onset is a problem line with none in the previous 20. It is "pre-flagged" if a flagged window without problem lines ends within the 100 lines before it. "Chance" applies the same test to random quiet lines.

| Source | Event | Pre-flagged | Chance | Median lead |
|---|---|---:|---:|---:|
| BGL | labelled alert | 4 of 8 | **60%** | 51 lines |
| OpenStack (unlabelled) | WARNING or slow request | 0 of 11 | 0% | – |
| HDFS (unlabelled) | WARNING | 0 of 1 | 35% | – |

**There is no evidence of early warning.** BGL's 4/8 is below what random positions score.

Descriptive precursor candidates (BGL, all 12 onsets): number of components raised before 8 of 10 onsets (but also in 26% of all windows); FATAL rate and error rate before 4 of 10; DDR "errors detected and corrected" and "PrepareForService shutting down Node card" before 2 of 12 each. Too few events to rely on.

![BGL early signals](reports/m2_bgl_early_signals.png)

## 7b. OpenStack and HDFS: UNLABELLED results

Neither has labels here. `dataset/loghub/HDFS` has no `anomaly_label.csv` and no label column. No labels were invented.

| Source | Pattern | In flagged windows | In unflagged windows |
|---|---|---:|---:|
| OpenStack (8 of 94 flagged) | WARNING line | 100% | 44% |
| | `exception` in message | 88% | 38% |
| | HTTP 4xx/5xx | 88% | 63% |
| | latency > train p99 (0.513 s) | **0%** | 9% |
| HDFS (10 of 94 flagged) | WARNING / exception line | 20% | 5% |

These are sanity checks, not accuracy; warning rate and exception counts are model inputs. OpenStack flags miss every latency outlier. HDFS flags are mostly block-deletion bursts, which may be normal clean-up.

## 8. Why the targets were missed

1. **Too little calibration data.** Validation has 13 alert lines in 9 positive windows. Nine settings were compared on it; three tied. The chosen one fell from F1 0.64 to 0.49 on test.
2. **Drift.** The forest's ROC-AUC drops from 0.99 on validation to 0.78 on test.
3. **Rank-averaging hurts.** The spike detector is weak on test (ROC-AUC 0.67) and drags down the forest.
4. **Sample size.** 2,000 lines spread over seven months.

**Next steps (not done; need fresh data to confirm):** use the full BGL log; drop or down-weight the spike detector; replace the 0 used for missing metrics (§9) with a missing-value marker; add a per-request latency rule.

## 9. Limitations

- Missing metrics are encoded as 0: a window with no block-size line gets "mean block size 0 MB" (z = −15 in HDFS-004), and similarly for OpenStack latency. This can create false drivers.
- A flag points to a block of lines (10 for BGL, 40 elsewhere), not one line.
- Severity is rule-based.
- Templates are Loghub's ground truth. A real stream needs a parser; Drain3 is installed but not used.
- If the pooled forest ever won the validation comparison, the code prints a warning: explanations are only implemented for the per-source ensemble.
- Correlation, prediction and advisor agents are not built (out of Day 1 scope).

## 10. How to run

```powershell
.\hackathon-kit\.venv\Scripts\python.exe -m log_agent.run --dataset all
```
`--dataset bgl`, `openstack` or `hdfs` rewrites one source's files; all three are still processed because the pooled model needs them.

```powershell
.\hackathon-kit\.venv\Scripts\streamlit.exe run log_agent\app.py
```
Tested headless (Streamlit `AppTest`) over every dataset choice and anomaly, with no exceptions.

| File | Role |
|---|---|
| `log_agent/data.py` | loaders and common schema |
| `features.py` | windows, features, split |
| `detect.py` | rolling forest, spike detector, ensemble, threshold and selection rules |
| `pipeline.py` | per-source run, evaluation, ablations, latency |
| `cross.py` | pooled model, model selection |
| `explain.py` | SHAP, z-scores, evidence, summaries |
| `early_warning.py` | lead-time analysis, unlabelled checks |
| `report.py`, `run.py`, `app.py` | outputs, CLI, Streamlit page |
