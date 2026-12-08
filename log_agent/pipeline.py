"""Shared per-source pipeline: windows -> features -> calibration on validation -> test."""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from . import data, detect, explain, features as F

# Window size candidates. Only BGL has labels, so only BGL's size is chosen (on validation).
WINDOWS = {"bgl": [(10, 5), (20, 5), (40, 10)], "openstack": [(40, 10)], "hdfs": [(40, 10)]}
UNLABELLED_QUANTILE = 0.95
# How far back the causal rank looks (0 = all previous windows). Chosen on BGL validation.
RANK_WINDOWS = [0, 60, 30]
UNLABELLED_RANK_WINDOW = 60


def prepare(source, df, size, step, adaptive=True, rank_window=0):
    windows = F.make_windows(len(df), size, step)
    c = F.line_columns(df)
    X = F.window_features(source, df, windows, c)
    if "label" in df:
        alert = (df["label"] != "-").to_numpy()
        windows["alerts"] = [int(alert[s:e].sum()) for s, e in zip(windows["start"], windows["end"])]
        normal = windows["alerts"] == 0
    else:
        normal = pd.Series(True, index=windows.index)
    return windows, X, normal, detect.Detector(df, windows, X, normal, adaptive=adaptive, rank_window=rank_window)


def calibrate(det, mode="ensemble"):
    """Choose the threshold on the validation slice only."""
    w = det.windows
    val = w.index[w["split"] == "val"]
    if "alerts" in w:
        y = w.loc[val, "alerts"] > 0
        cands = [(t, detect.confusion(y, det.run(t, splits=("val",), mode=mode))) for t in detect.THRESHOLDS]
        t, m = detect.best_threshold(cands)
        return t, m
    det.run(1.01, splits=("val",), mode=mode)            # nothing flagged: plain score distribution
    key = {"ensemble": "score", "forest": "if_rank", "spike": "spike_rank"}[mode]
    scores = det.scores().loc[val, key]
    return float(min(np.quantile(scores, UNLABELLED_QUANTILE), 0.99)), None


def _try(source, df, size, step, rank_window):
    windows, _, _, det = prepare(source, df, size, step, rank_window=rank_window)
    t, m = calibrate(det)
    entry = {"window": size, "step": step, "rank_window": rank_window, "threshold": t, "val": m}
    if m:
        det.run(t, splits=("val",))
        val = windows.index[windows["split"] == "val"]
        entry["val_roc_auc"] = float(roc_auc_score(windows.loc[val, "alerts"] > 0, det.scores().loc[val, "score"]))
    return entry


def select_config(source, df):
    """Pick window size, rank look-back and threshold using train + validation only."""
    if "label" not in df:
        (size, step), = WINDOWS[source]
        entry = _try(source, df, size, step, UNLABELLED_RANK_WINDOW)
        return entry, [entry]
    tried = Parallel(n_jobs=4)(delayed(_try)(source, df, size, step, rw)
                               for size, step in WINDOWS[source] for rw in RANK_WINDOWS)
    best = max(tried, key=lambda e: detect.selection_key(e["val"], e["val_roc_auc"]))
    return best, tried


def evaluate(det, flags, split="test"):
    w = det.windows
    idx = w.index[w["split"] == split]
    y = w.loc[idx, "alerts"] > 0
    s = det.scores().loc[idx]
    m = detect.confusion(y, flags.loc[idx])
    m.update(windows=len(idx), positive_windows=int(y.sum()),
             roc_auc=float(roc_auc_score(y, s["score"])), pr_auc=float(average_precision_score(y, s["score"])),
             roc_auc_forest=float(roc_auc_score(y, s["if_z"])), pr_auc_forest=float(average_precision_score(y, s["if_z"])),
             roc_auc_spike=float(roc_auc_score(y, s["spike_z"])), pr_auc_spike=float(average_precision_score(y, s["spike_z"])))
    return m


def line_level(df, windows, flags, split="test"):
    """A line is flagged if any flagged window covers it."""
    lo, hi = F.split_bounds(len(df))[split]
    hit = np.zeros(len(df), bool)
    for k in flags.index[flags]:
        hit[windows.at[k, "start"]:windows.at[k, "end"]] = True
    return detect.confusion((df["label"] != "-").to_numpy()[lo:hi], hit[lo:hi])


def run_source(source):
    df = data.load(source)
    config, tried = select_config(source, df)
    size, step, threshold = config["window"], config["step"], config["threshold"]
    rank_window = config["rank_window"]
    windows, X, normal, det = prepare(source, df, size, step, rank_window=rank_window)
    flags = det.run(threshold)

    # Latency. Features and the sequential loop are replayed cold; SHAP is computed only
    # for flagged windows, with one cached explainer per fitted forest.
    lo, hi = F.split_bounds(len(df))["test"]
    test_idx = list(windows.index[windows["split"] == "test"])
    c = F.line_columns(df)
    t0 = time.perf_counter()
    F.window_features(source, df, windows.loc[test_idx], c)
    features_s = time.perf_counter() - t0
    det.clear_cache()
    flags = det.run(threshold)                            # final state used for all outputs
    blocks = [(b, sec) for b, sec in det.block_log if set(b) & set(test_idx)]
    detection_s = sum(sec for _, sec in blocks)

    flagged = list(flags.index[flags])
    explanations, explain_each = {}, {}
    for k in sorted(flagged, key=lambda k: windows.at[k, "split"] != "test"):     # test first, cold
        t0 = time.perf_counter()
        explanations[k] = explain.explain_window(det, k, threshold)
        explain_each[k] = time.perf_counter() - t0
    explanations = {k: explanations[k] for k in flagged}
    explain_s = sum(explain_each[k] for k in flagged if k in set(test_idx))
    total = features_s + detection_s + explain_s
    # Streaming view: the first window of a block pays for the refit of that block.
    per_window = []
    for b, sec in blocks:
        for i, k in enumerate(b):
            if k in set(test_idx):
                per_window.append(features_s / len(test_idx) + (sec if i == 0 else 0.0) + explain_each.get(k, 0.0))
    latency = {"test_lines": hi - lo, "test_windows": len(test_idx), "features_s": features_s,
               "detection_s": detection_s, "explain_s": explain_s,
               "explained_test_windows": sum(1 for k in flagged if k in set(test_idx)),
               "total_s": total, "ms_per_line": 1000 * total / (hi - lo),
               "per_window_mean_s": total / len(test_idx),
               "per_window_worst_s": float(max(per_window))}

    result = {
        "source": source, "df": df, "windows": windows, "X": X, "normal": normal, "det": det,
        "config": config, "tried": tried, "flags": flags, "scores": det.scores(),
        "explanations": explanations, "latency": latency,
        "anomalies": explain.group_anomalies(det, flags, explanations, threshold),
    }
    result["xai_coverage"] = (sum(1 for k in flags.index[flags] if explain.is_complete(explanations.get(k)))
                              / max(int(flags.sum()), 1))
    if "label" in df:
        result["metrics"] = {split: evaluate(det, flags, split) for split in ("val", "test")}
        result["metrics"]["test_lines"] = line_level(df, windows, flags)
        result["ablations"] = ablations(source, df, size, step, rank_window)
    return result


def ablations(source, df, size, step, rank_window):
    """Same protocol (threshold from validation) with one part removed. Reporting only."""
    out = {}
    for name, mode, adaptive in [("forest only (rolling baseline)", "forest", True),
                                 ("spike detector only", "spike", True),
                                 ("ensemble, static baseline (no refit)", "ensemble", False)]:
        *_, det = prepare(source, df, size, step, adaptive=adaptive, rank_window=rank_window)
        t, _ = calibrate(det, mode)
        flags = det.run(t, mode=mode)
        test = det.windows.index[det.windows["split"] == "test"]
        m = detect.confusion(det.windows.loc[test, "alerts"] > 0, flags.loc[test])
        m["threshold"] = t
        out[name] = m
    return out
