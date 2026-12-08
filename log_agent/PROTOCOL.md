# Evaluation protocol, version 1 (full BGL and full HDFS_v1)

Written 2026-12-07, **before** the full data was downloaded and before any model was run on it.
If anything below changes after a test result has been seen, it is recorded as a new version with the reason, and the report says so.

## Rules for both datasets

- **One fixed time-ordered split:** first 50% train, next 20% validation, last 30% test. No shuffling.
- **Everything chosen is chosen on validation:** thresholds, top-k, rank look-back, and which model is final.
- **Selection rule:** among options with validation FPR <= 0.15, highest F1, then highest ROC-AUC. If none has FPR <= 0.15, highest F1, then ROC-AUC. Threshold ties within one model: the middle threshold.
- **Test is scored once**, at the end, for every model listed here.
- **Targets:** precision >= 0.80, recall >= 0.75, F1 >= 0.77, FPR <= 0.15, XAI coverage 100%, latency < 2 s per new window (the whole-batch time is reported too).
- **Baselines printed next to every metric** (p = share of positives in test, q = the model's share of flagged test samples):
  - random guess flagging at the same rate q: precision p, recall q, F1 2pq/(p+q), FPR q, ROC-AUC 0.5, PR-AUC p
  - flag everything: precision p, recall 1, F1 2p/(1+p), FPR 1
- **95% confidence intervals:** moving-block bootstrap over test samples in time order, 1,000 resamples, seed 0. Block length: 100 windows (BGL), 1,000 blocks (HDFS). They cover sampling noise only.
- Prevalence per split is appended at the end of this file by the data audit, before any model is fitted.

## Parsing (both)

Drain3, online, in time order (a line's template id depends only on it and earlier lines). IPs, block ids, hex values and numbers are masked first. No Loghub ground-truth templates are used on the full data.

## BGL

- **Sample unit:** 100 consecutive lines, not overlapping (the last window of each split is right-aligned).
- **Positive:** the window holds at least one line whose label is not `-`.
- **Model A, per-source ensemble:** the Milestone 2 pipeline. Isolation Forest (100 trees, seed 42) on shared + BGL features, refitted every 500 windows on the last 2,000 unflagged windows; rolling z-score spike detector (previous 30 windows); mean of the two causal ranks.
  - Chosen on validation: rank look-back from {500, 2000} windows, and the threshold (0.50 to 0.99, step 0.01).
- **Model B, pooled generic-feature forest:** one static Isolation Forest on the shared features of 2,000 randomly drawn BGL train-normal windows (seed 0) plus the OpenStack and HDFS 2k-sample train windows, scaled per source. Threshold chosen on validation.
- **Final model:** A or B by the selection rule.
- **Reported only, never selectable:** forest alone, spike detector alone.
- Labels are used in train (to keep alert windows out of the first baseline) and in validation (to choose). Not afterwards.

## HDFS

- **Sample unit:** one block id with all its lines. A line naming several blocks belongs to each.
- **Positive:** the block is `Anomaly` in `anomaly_label.csv`.
- **Split:** blocks ordered by the time of their first line. A train block's later lines can overlap validation time in wall-clock terms; this is accepted and stated.
- **Training uses only normal train blocks** (semi-supervised: train labels are used to exclude anomalies).
- **Model A, Isolation Forest:** 200 trees, seed 42, on per-block event counts (events seen in normal train, plus one "other" count) and generic block features (number of events, distinct events, entropy, warn share, duration, mean and max gap). Threshold chosen on validation.
- **Model B, DeepLog-style LSTM:** embedding 32, 2 LSTM layers, hidden 64, history of 10 events (padded at block start), trained on normal train blocks (Adam, learning rate 0.01, 40 epochs over distinct (history, next) pairs weighted by how often they occur, batch 512, seed 42). A block is flagged if any observed event is not among the top k predictions; an event never seen in training always counts. k is chosen on validation.
- **Final model:** A or B by the selection rule.
- Both models see a finished block. Neither is an early-warning method. DeepLog as specified cannot flag a block that merely stops early.

## OpenStack

Unchanged: 2k sample, no labels, no accuracy claims.

## Explanations (100% of flagged test and validation samples)

- Isolation Forest: signed SHAP, z-score breakdown against the data the forest was fitted on, evidence lines, plain-English summary.
- DeepLog: the first offending event, the top-k predicted alternatives with probabilities, the preceding events, and the raw lines.
