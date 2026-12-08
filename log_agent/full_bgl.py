"""Full BGL under PROTOCOL.md: 100-line windows, 50/20/30, everything chosen on validation."""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import cross, data, detect, evaluate, explain, features as F, full_data, pipeline

SIZE = 100
LARGE = {"baseline": 2000, "refit": 500, "min_baseline": 200}
RANK_WINDOWS = [500, 2000]
POOL_BGL = 2000
QUIET, HORIZON = 100, 1000          # early warning, in lines


def _log(msg, t0):
    print(f"  [bgl {time.time() - t0:6.0f}s] {msg}", flush=True)


def _val_auc(w, score):
    val = w.index[w["split"] == "val"]
    return float(roc_auc_score(w.loc[val, "alerts"] > 0, score.loc[val]))


def _pooled(w, X, normal, usable, small):
    """Static forest on shared features: a BGL subsample plus the OpenStack and HDFS samples."""
    views = {}
    for s in ("openstack", "hdfs"):
        d = data.load(s)
        sw = F.make_windows(len(d), 40, 10)
        sx = F.window_features(s, d, sw)
        views[s] = {"windows": sw, "X": sx, "normal": pd.Series(True, index=sw.index),
                    "det": type("D", (), {"usable": sw["start"] >= F.BURN_IN})}
    views["bgl"] = {"windows": w, "X": X, "normal": normal, "det": type("D", (), {"usable": usable})}
    scaled = {s: cross._scaled(v) for s, v in views.items()}
    train = {s: cross._train_normal(v, scaled[s]) for s, v in views.items()}
    train["bgl"] = train["bgl"].sample(min(small, len(train["bgl"])), random_state=0)
    base = pd.concat(train.values())
    forest = detect.fit_forest(base)
    return forest, base, scaled["bgl"], {s: len(v) for s, v in train.items()}


class _PooledView:
    """What explain._evidence needs, for the pooled model."""

    def __init__(self, det):
        self.df, self.windows, self.lookups = det.df, det.windows, det.lookups
        self.models = {k: {"vocab": []} for k in det.windows.index}


def _explain_pooled(det, k, ctx):
    forest, base, X, threshold, score = ctx["forest"], ctx["base"], ctx["X"], ctx["threshold"], ctx["score"]
    model = ctx.setdefault("model", {"forest": forest, "baseline": base,
                                     "base_raw": -forest.score_samples(base.to_numpy())})
    row = X.loc[[k]].to_numpy()
    contrib = explain._shap_towards_anomaly(model, row)
    mean, std = base.to_numpy().mean(axis=0), np.maximum(base.to_numpy().std(axis=0), 0.25)
    z = np.clip((row[0] - mean) / std, -50, 50)
    names = list(X.columns)

    def feature(i):
        return {"name": names[i], "meaning": explain.MEANING[names[i]] + " (scaled per source)",
                "value": float(row[0][i]), "baseline_mean": float(mean[i]), "baseline_std": float(std[i]),
                "z": float(z[i]), "shap": float(contrib[i])}

    s, e = det.windows.at[k, "start"], det.windows.at[k, "end"]
    lines = det.df.iloc[s:e]
    top = [feature(i) for i in np.argsort(-contrib)[:5]]
    breakdown = [{**feature(i), "share_of_total_abs_z": float(abs(z[i]) / (np.abs(z).sum() or 1))}
                 for i in np.argsort(-np.abs(z))[:5]]
    evidence = explain._evidence(_PooledView(det), k, {})
    labels = lines["label"][lines["label"] != "-"]
    fatal = bool((lines["level"] == "FATAL").any())
    return {"window": int(k), "split": det.windows.at[k, "split"], "score": float(score[k]),
            "severity": "high" if fatal else "medium",
            "line_id_range": [int(lines["line_id"].min()), int(lines["line_id"].max())],
            "ts_start": str(lines["timestamp"].iloc[0]), "ts_end": str(lines["timestamp"].iloc[-1]),
            "top_features": top, "z_breakdown": breakdown, "evidence": evidence,
            "ground_truth": {"alert_lines": int(len(labels)), "classes": sorted(labels.unique())},
            "summary": f"Pooled forest score {score[k]:.3f} (threshold {threshold:.3f}). Drivers: "
                       + "; ".join(f"{f['meaning']} z={f['z']:+.1f}" for f in top[:3])
                       + f". Key evidence: {evidence[0]['event_id']} '{evidence[0]['template'][:100]}'."}


def early_warning(df, w, flags):
    alert = (df["label"] != "-").to_numpy()
    hits = np.flatnonzero(alert)
    onsets = hits[np.diff(hits, prepend=-10**9) > QUIET]
    start_val = F.split_bounds(len(df))["val"][0]
    quiet_flags = [k for k in flags.index[flags] if w.at[k, "alerts"] == 0]
    ends = np.sort(w.loc[quiet_flags, "end"].to_numpy())

    def warned(o):
        i = np.searchsorted(ends, o - HORIZON)
        return int(ends[i]) if i < len(ends) and ends[i] <= o else None

    held = onsets[onsets >= start_val]
    found = [(o, warned(o)) for o in held]
    found = [(o, e) for o, e in found if e is not None]
    rng = np.random.default_rng(0)
    quiet_lines = np.flatnonzero(~alert[start_val:]) + start_val
    chance = np.mean([warned(o) is not None for o in rng.choice(quiet_lines, min(5000, len(quiet_lines)), replace=False)])
    t = df["timestamp"]
    return {"onsets_held_out": int(len(held)), "pre_flagged": len(found), "chance_pre_flag_rate": float(chance),
            "median_lead_lines": float(np.median([o - (e - 1) for o, e in found])) if found else None,
            "median_lead_seconds": float(np.median([(t.iat[o] - t.iat[e - 1]).total_seconds() for o, e in found]))
            if found else None}


def run(path=None, size=SIZE, large=LARGE, rank_windows=RANK_WINDOWS, pool_bgl=POOL_BGL, resamples=1000,
        models_dir=None):
    t0 = time.time()
    df = full_data.load_bgl(path)
    _log(f"{len(df)} lines, {df['event_template_id'].nunique()} templates", t0)
    windows = F.make_windows(len(df), size, size)
    c = F.line_columns(df)
    X = F.window_features("bgl", df, windows, c)
    alert = (df["label"] != "-").to_numpy()
    windows["alerts"] = [int(alert[s:e].sum()) for s, e in zip(windows["start"], windows["end"])]
    normal = windows["alerts"] == 0
    split = {sp: {"windows": int((windows.split == sp).sum()),
                  "positive_windows": int(((windows.split == sp) & ~normal).sum()),
                  "lines": int(hi - lo), "alert_lines": int(alert[lo:hi].sum())}
             for sp, (lo, hi) in F.split_bounds(len(df)).items()}
    _log(f"split {split}", t0)
    val, test = windows.index[windows.split == "val"], windows.index[windows.split == "test"]
    y_val = ~normal.loc[val]

    def build(rank_window):
        return detect.Detector(df, windows, X, normal, rank_window=rank_window, **large)

    tried = []
    for rw in rank_windows:
        det = build(rw)
        t, m = pipeline.calibrate(det)
        det.run(t, splits=("val",))
        tried.append({"rank_window": rw, "threshold": t, "val": m,
                      "val_roc_auc": _val_auc(windows, det.scores()["score"]), "det": det})
        _log(f"rank look-back {rw}: threshold {t}, val F1 {m['f1']:.3f} FPR {m['fpr']:.3f}", t0)
    a = max(tried, key=lambda e: detect.selection_key(e["val"], e["val_roc_auc"]))

    forest, base, pooled_X, pool_sizes = _pooled(windows, X, normal, a["det"].usable, pool_bgl)
    pooled_score = pd.Series(-forest.score_samples(pooled_X.to_numpy()), index=windows.index)
    grid = np.unique(np.quantile(pooled_score[val], np.linspace(0, 1, 500)))
    t_b, m_b = detect.best_threshold([(t, detect.confusion(y_val, pooled_score[val] >= t)) for t in grid])
    b = {"threshold": float(t_b), "val": m_b, "val_roc_auc": _val_auc(windows, pooled_score), "train_windows": pool_sizes}
    final = ("pooled generic-feature forest"
             if detect.selection_key(b["val"], b["val_roc_auc"]) > detect.selection_key(a["val"], a["val_roc_auc"])
             else "per-source ensemble")
    _log(f"selected on validation: {final}", t0)

    # ---- test, once ----
    det = a["det"]
    det.clear_cache()
    flags_a = det.run(a["threshold"])
    blocks = [(blk, sec) for blk, sec in det.block_log if set(blk) & set(test)]
    scores_a = det.scores().loc[windows.index.intersection(det.scores().index)]
    y_test = ~normal.loc[test]
    models = {"per-source ensemble": evaluate.report(y_test, flags_a.loc[test], scores_a.loc[test, "score"], 100, resamples)}
    flags_b = pooled_score >= b["threshold"]
    models["pooled generic-feature forest"] = evaluate.report(y_test, flags_b.loc[test], pooled_score[test], 100, resamples)
    for name, mode in (("forest alone (reported only)", "forest"), ("spike detector alone (reported only)", "spike")):
        d = build(a["rank_window"])
        t, _ = pipeline.calibrate(d, mode)
        fl = d.run(t, mode=mode)
        sc = d.scores().loc[test, "if_z" if mode == "forest" else "spike_z"]
        models[name] = evaluate.report(y_test, fl.loc[test], sc, 100, resamples)
    _log("test scored; explaining flagged windows", t0)

    # ---- explanations for every flagged validation and test window ----
    use_b = final != "per-source ensemble"
    if use_b:
        flags = flags_b.loc[val.append(test)]
        ctx = {"forest": forest, "base": base, "X": pooled_X, "threshold": b["threshold"], "score": pooled_score}
        one = lambda k: _explain_pooled(det, k, ctx)
        score, threshold = pooled_score, b["threshold"]
    else:
        flags = flags_a
        one = lambda k: explain.explain_window(det, k, a["threshold"])
        score, threshold = scores_a["score"], a["threshold"]
    flagged = list(flags.index[flags])
    explanations, seconds = [], {}
    for i, k in enumerate(flagged):
        t1 = time.perf_counter()
        explanations.append(one(k))
        seconds[k] = time.perf_counter() - t1
        if i and i % 1000 == 0:
            _log(f"explained {i}/{len(flagged)}", t0)
    coverage = sum(explain.is_complete(x) for x in explanations) / max(len(flagged), 1)

    # ---- latency on the test slice ----
    t1 = time.perf_counter()
    F.window_features("bgl", df, windows.loc[test], c)
    features_s = time.perf_counter() - t1
    explain_s = sum(seconds.get(k, 0.0) for k in test)
    if use_b:
        t1 = time.perf_counter()
        forest.score_samples(pooled_X.loc[test].to_numpy())
        detection_s = time.perf_counter() - t1
        one_by_one = []
        for k in test[:200]:
            t1 = time.perf_counter()
            forest.score_samples(pooled_X.loc[[k]].to_numpy())
            one_by_one.append(time.perf_counter() - t1)
        worst = features_s / len(test) + max(one_by_one) + max(seconds.values(), default=0.0)
    else:
        detection_s = sum(sec for _, sec in blocks)
        worst = max(features_s / len(test) + (sec if i == 0 else 0.0) + seconds.get(k, 0.0)
                    for blk, sec in blocks for i, k in enumerate(blk))
    total = features_s + detection_s + explain_s
    latency = {"worst_new_sample_s": float(worst), "batch_s": float(total), "features_s": features_s,
               "detection_s": float(detection_s), "explain_s": float(explain_s), "test_samples": int(len(test)),
               "mean_ms_per_sample": 1000 * total / len(test)}

    shown = score.loc[val.append(test)]
    timeline = pd.DataFrame({"line_end": windows.loc[shown.index, "end"], "split": windows.loc[shown.index, "split"],
                             "score": shown, "flagged": flags.loc[shown.index], "alerts": windows.loc[shown.index, "alerts"]})
    result = {
        "dataset": "bgl", "unit": f"window of {size} lines", "lines": len(df),
        "templates": int(df["event_template_id"].nunique()), "split": split, "selected": final,
        "threshold": float(threshold),
        "validation": {"per-source ensemble": {k: v for k, v in a.items() if k != "det"},
                       "pooled generic-feature forest": b,
                       "tried": [{k: v for k, v in e.items() if k != "det"} for e in tried]},
        "test": models, "xai_coverage": coverage, "flagged": len(flagged), "latency": latency,
        "early_warning": early_warning(df, windows, flags), "timeline": timeline.to_dict("records"),
    }
    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pooled_forest": forest, "pooled_threshold": b["threshold"], "pooled_columns": list(base.columns),
                     "ensemble_last_model": det.models[test[-1]]["forest"], "ensemble_threshold": a["threshold"],
                     "ensemble_vocabulary": det.models[test[-1]]["vocab"], "rank_window": a["rank_window"]},
                    models_dir / "bgl_models.joblib")
    _log("done", t0)
    return result, explanations
