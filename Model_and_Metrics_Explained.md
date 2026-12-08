# Model and metrics, explained plainly

_Written from the code in [log_agent/](log_agent/) and the outputs in [reports/](reports/) as of 2026-12-07. Anything not checked there is marked UNVERIFIED._

**Short version.** The agent uses classical statistics and classical machine learning only. On the one labelled dataset it is **not good enough**: precision, recall and F1 are all 0.485 and it misses every accuracy target. It has no demonstrated early-warning ability.

## 1. Datasets used right now

Only these three of the 16 Loghub sources. Each is a 2,000-line sample.

| | BGL (supercomputer) | OpenStack (cloud) | HDFS (distributed file system) |
|---|---|---|---|
| Files | `dataset/loghub/BGL/BGL_2k.log` and `…_structured.csv` | `dataset/loghub/OpenStack/OpenStack_2k.log` and `…_structured.csv` | `dataset/loghub/HDFS/HDFS_2k.log` and `…_structured.csv` |
| Lines | 2,000 | 2,000 | 2,000 |
| Time covered | 2005-06-03 to 2006-01-03 | 15 minutes on 2017-05-16 | 2008-11-09 to 2008-11-11 |
| Distinct templates | 120 | 43 | 14 |
| Levels | INFO 1597, FATAL 347, ERROR 48, WARN 8 | INFO 1969, WARN 31 | INFO 1920, WARN 80 |
| **Labels** | **Yes, per line** (`Label` column; `-` = normal; 143 alert lines) | **None** | **None** (no `anomaly_label.csv`, no label column) |
| Window size / step (lines) | 10 / 5 | 40 / 10 | 40 / 10 |

**Windows.** A window is a fixed number of consecutive lines, not a fixed time span. Windows are built separately inside each split, so none crosses a boundary. The last window of a split is right-aligned so every line is covered. BGL's window size was chosen on validation; the other two were fixed in advance.

**Splits** (by line, after sorting by time):

| Split | Lines | BGL windows | BGL alert lines | BGL positive windows | OpenStack / HDFS windows |
|---|---|---:|---:|---:|---:|
| Train (50%) | 1–1000 | 199 | 96 | 34 | 97 |
| Validation (20%) | 1001–1400 | 79 | 13 | 9 | 37 |
| Test (30%) | 1401–2000 | 119 | 34 | 33 | 57 |

The first 200 lines are a burn-in: windows starting there are not used for fitting, because almost every template looks "new" at the start.

**Template ids are not produced by our code.** `EventId` and `EventTemplate` come from Loghub's `_structured.csv`, which was built from the whole file, including test lines.

## 2. Algorithms in the code

### Deep learning
**None.** No neural network is trained or run by `log_agent`. No LLM is called. The Ollama and embedding models downloaded into `hackathon-kit` are **not used** by this agent.

### Classical machine learning

**Isolation Forest** (`sklearn.ensemble.IsolationForest`, unsupervised). Used twice.

| Setting | Value |
|---|---|
| Trees | 100 |
| `max_samples` | min(256, number of rows). With a 60-window baseline, that is all 60 |
| Seed | 42 |
| Everything else | scikit-learn defaults. The built-in `contamination` threshold is not used |
| Score used | `-score_samples` (higher = more unusual) |

1. **Per-source forest** (part of the final model): one per dataset, refitted as it goes.
2. **Pooled forest** (rival model and experiment): one fit, never refitted, on 11 shared features from all three datasets (147 BGL + 77 OpenStack + 77 HDFS train windows), each source scaled by its own median and interquartile range.

**SHAP** (`shap.TreeExplainer`) is not a detector. It explains the per-source forest's output. `check_additivity=False`. The sign is set so that positive means "more anomalous", by checking correlation with the forest score. We swap in a faster copy of one scikit-learn helper while building the explainer; SHAP values are identical.

### Statistics (not machine learning)

| Piece | Exact settings |
|---|---|
| Spike detector | z = (value − mean) / max(std, floor) against the previous 30 windows that ended before this one started. Signals: error rate (floor 0.05), warn rate (floor 0.05), log event rate (floor 0.5). Score = the largest of the three, negatives set to 0. Fewer than 5 earlier windows → 0 |
| Spike threshold | **There is no fixed z threshold for flagging.** The spike score is turned into a rank. "z ≥ 2" is only used in the text summary and the early-warning tables |
| Re-normalising the forest score | (score − median) / max(1.4826 × MAD, 0.01), over the current baseline's scores |
| Explanation z-scores | (value − baseline mean) / max(baseline std, a per-feature floor), clipped to ±50 |

**Drain3:** installed, **not imported anywhere**. Not used.

### Features
- Shared (11): event rate, error rate, warn rate, unique templates per line, template entropy, never-seen template rate, rare (fewer than 3 earlier sightings) template rate, burstiness, mean/std/max gap between events.
- All sources: counts of the top 30 templates in the current baseline, plus "other".
- BGL: FATAL rate, never-seen ERROR/FATAL rate, distinct nodes per line, number of components.
- OpenStack: requests, latency mean/p95/max, HTTP 4xx/5xx rate, slowest VM build/spawn, distinct entities.
- HDFS: replication lines, delete lines, exception lines, mean block size, small-block rate, distinct blocks.

## 3. The final algorithm behind what you see

**Per-source Isolation Forest + spike detector, rank-averaged.** Used for all three datasets.

For every block of 5 new windows:
1. Take the last 60 earlier windows that were **not flagged**. This is the "normal baseline".
2. Fit a forest on it (and pick its top-30 templates).
3. Score the 5 windows and re-normalise against the baseline's scores.
4. Compute each window's spike score.
5. **Forest rank** = share of the last 60 previous forest scores that are lower. **Spike rank** = the same for spike scores.
6. **Final score = (forest rank + spike rank) / 2**, between 0 and 1.
7. Flag if score ≥ threshold. Only unflagged windows join the baseline (after 20 flags in a row they are admitted anyway).

Labels are used only in train (to keep alert windows out of the first baseline) and in validation (to choose settings). After that, no labels.

**Thresholds**

| Source | Threshold | How chosen |
|---|---:|---|
| BGL | 0.77 | on **validation**: try 0.50 to 0.99 in steps of 0.01; keep those with FPR ≤ 0.15; take the best F1; if several tie, the middle one |
| OpenStack | 0.867 | 95th percentile of validation scores (no labels, so it flags about 5% by construction) |
| HDFS | 0.895 | same |

**Per-source vs pooled, for BGL.** Rule fixed in code: FPR ≤ 0.15, then highest F1, then highest ROC-AUC, on **validation only**.

| Candidate | Val P / R / F1 / FPR | Test P / R / F1 / FPR |
|---|---|---|
| **Per-source ensemble (selected)** | 0.474 / 1.000 / **0.643** / 0.143 | 0.485 / 0.485 / 0.485 / 0.198 |
| Pooled forest | 0.556 / 0.500 / 0.526 / 0.148 | 1.000 / 0.414 / 0.585 / 0.000 |

The rejected model did better on test. It stays rejected, because switching now would be choosing on test. An earlier test-set observation of a pooled forest (recall 0.86, F1 0.83, FPR 0.21) was not used for selection either.

**What changed between runs**

| Run | Precision | Recall | F1 | FPR | What it was |
|---|---:|---:|---:|---:|---|
| 1 | 0.526 | 1.000 | 0.690 | 0.551 | Earlier code, since deleted. Single static forest, 60/40 split, window 20. **UNVERIFIED**: taken from its old report; the code no longer exists |
| 2 | 0.824 | 0.483 | 0.609 | 0.107 | Rebuild: rolling baseline, 50/20/30, window 40. The forest rank was stuck at 1.00 on most test windows, so **the decisions were really just the spike detector** |
| 3 (current) | 0.485 | 0.485 | 0.485 | 0.198 | Ranks now taken among the last 60 scores; window 10 re-chosen on validation by the written rule |

The three use different window sizes and splits, so they do not count the same things. Run 2's good precision was not from the forest. **Fixing the bug did not make the model better.**

## 4. Metrics: exactly how each number is taken

### Unit and labels
- **Unit = window** (10 lines for BGL), not line, unless a row says "line level".
- A window is **positive** if **at least one** of its lines has a label other than `-`.
- A window is **predicted positive** if its score ≥ threshold.
- Windows overlap by half, so one alert line usually counts in two windows. Windows are not independent samples.

| Metric | Definition |
|---|---|
| Precision | TP / (TP + FP): of flagged windows, how many contain an alert |
| Recall | TP / (TP + FN): of windows with an alert, how many were flagged |
| F1 | 2PR / (P + R) |
| FPR | FP / (FP + TN): of windows without an alert, how many were flagged |
| ROC-AUC | `sklearn.roc_auc_score` on the final score over test windows; threshold-free |
| PR-AUC | `sklearn.average_precision_score`; a random scorer gets the positive rate, here 0.277 |
| Line level | a line is predicted positive if any flagged window covers it, and compared with its own label |
| XAI coverage | flagged windows whose explanation has SHAP features, z-scores, evidence and a summary, divided by flagged windows |

### Final values (BGL test: TP 16, FP 17, FN 17, TN 69)

| Metric | Target | Value | 95% interval | Status |
|---|---|---:|---|:-:|
| Precision | ≥ 0.80 | 0.485 | 0.07 – 0.79 | missed |
| Recall | ≥ 0.75 | 0.485 | 0.04 – 0.74 | missed |
| F1 | ≥ 0.77 | 0.485 | 0.06 – 0.68 | missed |
| FPR | ≤ 0.15 | 0.198 | 0.04 – 0.32 | missed |
| ROC-AUC | – | 0.698 | 0.45 – 0.91 | – |
| PR-AUC | – | 0.487 | 0.23 – 0.78 | – |
| Line-level P / R / F1 / FPR | – | 0.124 / 0.765 / 0.213 / 0.325 | not computed | – |
| XAI coverage | 100% | 100% | – | met |
| Latency, worst new window | < 2 s | 0.54 s | – | met |
| Latency, whole test batch | (< 2 s) | 11.0 s | – | over |
| Early warnings | – | 4 of 8 (chance 60%) | – | no skill shown |

Intervals: moving-block bootstrap over the 119 test windows, blocks of 10, 2,000 resamples, seed 0. Blocks of 20 give even wider ranges (F1 0.00 – 0.70). It was run once as a separate analysis and is **not** produced by `log_agent.run`. It captures sampling noise only, not the choice of split or settings.

### Latency: what was timed
Measured on one laptop, one run, CPU only.
- **Batch** = window features for the test windows + refit and scoring of the blocks containing test windows + SHAP and evidence for the 33 flagged test windows.
- **Worst new window** = the largest cost of any single window: its block's refit and scoring (charged to the block's first window), plus its explanation, plus its share of feature time.
- **Mean per window** 92 ms; **per line** 18 ms (batch / 600).
- **Not timed:** loading the CSV (about 0.1 s), per-line parsing (about 0.03 s), computing spike scores (0.1–0.2 s for all windows), initial training, threshold search. Template parsing is not done at all (Loghub supplies it).
- The 2 s target is judged against the per-window figure. That was decided after the batch figure missed.

### Lead time: how it is counted
- Event line: BGL = labelled alert; OpenStack = WARNING or request slower than the train 99th percentile; HDFS = WARNING.
- **Onset** = an event line with no event in the previous 20 lines.
- **Pre-flagged** = at least one flagged window that contains no event line and ends 0–100 lines before the onset. Only validation and test onsets are counted.
- **Lead (lines)** = onset position minus the last line of the earliest such window (when the warning could first be raised).
- **Lead (seconds)** = the time difference between those two lines. BGL's median is about 628,000 s (7 days) only because the sample is very sparse. It does not mean a week of useful warning.
- **Chance** = the same test on 300 random non-event lines. BGL: 60%, higher than the 4/8 we got. Flags left over from an earlier incident count as "warnings" for the next one.

### Every weakness in these numbers
1. 143 alert lines in 2,000, and only **34 in test** and **13 in validation**.
2. 33 positive test windows, overlapping, bunched into a few incidents.
3. One time-ordered split. No cross-validation, no repeated runs.
4. Nine settings compared on 9 positive validation windows; three tied. The tie-break was written after seeing the tie.
5. The test slice has been looked at by three versions. It is **not** a clean held-out set any more.
6. Templates were parsed using the whole file.
7. BGL's labels are alert categories set by the system's operators (UNVERIFIED: from the Loghub description, not from our code). Not every FATAL line is an alert, and the agent cannot tell the difference without labels.
8. Missing metrics are stored as 0, which can look anomalous.
9. OpenStack and HDFS have **no accuracy numbers at all**.
10. XAI coverage is 100% by construction. It says an explanation exists, **not** that it is correct. Nobody has checked the explanations with a domain expert.

## 5. What makes the agent flag something

### Implemented

A flag happens only through the final score in section 3: the window is unusual to the forest **and/or** has a rate spike, relative to recent history. **No single keyword, component or template triggers a flag by rule.** The agent also does not "go and check the whole system": it scores windows of one log source at a time and attaches an explanation. There is no follow-up search across components or sources.

**Severity** (label only, after flagging). "Strong" = score at least halfway from the threshold to 1. Critical = a FATAL line and strong. High = strong or FATAL. Otherwise medium.

**Which evidence lines are shown:** templates ranked by level (ERROR/FATAL above WARN), novelty, and how far their count is above baseline.

**What actually drove the flags** (all flagged validation + test windows; mean positive SHAP, counting each window's top 5):

| BGL (52 windows) | | OpenStack (8 windows) | | HDFS (10 windows) | |
|---|---:|---|---:|---|---:|
| number of components | 0.39 | WARNING rate | 0.20 | E4 count ("ask … to delete") | 0.25 |
| rare template rate | 0.34 | E36 count ("Removable base files") | 0.13 | E8 count ("added to invalidSet") | 0.24 |
| ERROR/FATAL rate | 0.28 | E42 count ("Unknown base file") | 0.08 | event rate | 0.18 |
| never-seen template rate | 0.21 | never-seen template rate | 0.04 | delete lines | 0.17 |
| FATAL rate | 0.21 | unique templates | 0.04 | E1 count ("Served block") | 0.13 |
| never-seen ERROR/FATAL rate | 0.21 | mean latency | 0.04 | E9 count ("Deleting block") | 0.13 |

A rate spike of z ≥ 2 was present in 25 of the 52 BGL flags (error rate) and in none of the OpenStack or HDFS flags.

**Templates most often shown as evidence**

| Source | Template | Level | Flagged windows |
|---|---|---|---:|
| BGL | E37 `ciod: LOGIN chdir(…) failed: No such file or directory` | FATAL | 10 |
| BGL | E74 `idoproxydb hit ASSERT condition: …` | ERROR | 9 |
| BGL | E28 `ciod: Error loading …: invalid or missing program image` | FATAL | 8 |
| BGL | E111 `rts: kernel terminated for reason …` / E81 `Lustre mount FAILED : …` | FATAL | 6 each |
| OpenStack | E42 `Unknown base file: …` | WARN | 8 |
| OpenStack | E36 `Removable base files: …` | INFO | 5 |
| HDFS | E8 `BLOCK* NameSystem.delete: … added to invalidSet` | INFO | 9 |
| HDFS | E9 `Deleting block …` | INFO | 6 |

**Real examples**

BGL (anomaly BGL-007, 16 labelled alert lines in range):
```
APPSEV 1132853885 2005.11.24 R14-M0-N8-I:J18-U01 2005-11-24-09.38.05.459006 R14-M0-N8-I:J18-U01 RAS APP FATAL ciod: Error reading message prefix on CioStream socket to 172.16.96.116:41534, Link has been severed
```
Drivers: never-seen ERROR/FATAL rate 0.30 against a usual 0.01 (z +5.8); FATAL rate 0.70 against 0.09 (z +4.1).

OpenStack (OPENSTACK-005, unlabelled):
```
nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:14:10.137 2931 WARNING nova.virt.libvirt.imagecache [req-addc1839-2ed5-4778-b57e-5854eb7b8b09 - - - - -] Unknown base file: /var/lib/nova/instances/_base/a489c868f0c37da93b76227…
```
Drivers: weak. "Removable base files" 2 against a usual 0.55 (z +2.0), WARNING rate 5% against 1.5%. This looks like routine image-cache housekeeping. **Probably not a real problem.**

HDFS (HDFS-004, unlabelled):
```
081111 085859 30 INFO dfs.FSNamesystem: BLOCK* NameSystem.delete: blk_3492869167398569662 is added to invalidSet of 10.250.5.161:50010
```
Drivers: 21 such lines against a usual 3.4; low template variety. It is a burst of block deletions, **probably normal clean-up**. One listed driver, "mean block size 0 MB", is the missing-value artefact from weakness 8.

**Early-warning signals.** These are computed **after the fact** for the report. They do not trigger anything live. BGL features often raised before an alert: number of components (8 of 10 onsets, but raised in 26% of all windows anyway), FATAL rate and error rate (4 of 10). OpenStack: event rate (10 of 20). None is reliable.

### Ideas only, not implemented
- Looking across components, nodes or datasets when something is flagged.
- Following an `entity_id` (block, instance, node) to collect related lines. The id is extracted and listed with each explanation, nothing more.
- Root-cause analysis, correlation, prediction or an advisor agent.
- Any LLM or deep-learning step.
- Live streaming input. The code processes files.
- A per-request latency alarm. Latency outliers are currently **missed**: none of the OpenStack flagged windows contains one.
