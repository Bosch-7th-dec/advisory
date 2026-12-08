"""SHAP + z-score + evidence explanations for every flagged window (no LLM)."""
import numpy as np
import shap
from sklearn.ensemble import _iforest

from . import features as F

TOP = 5

MEANING = {
    "a__event_rate_log": "event rate (log of events per second)",
    "a__error_rate": "share of ERROR/FATAL lines",
    "a__warn_rate": "share of WARNING lines",
    "a__unique_templates": "distinct templates per line",
    "a__template_entropy": "template mix entropy (bits)",
    "a__new_template_rate": "share of lines with a never-seen template",
    "a__rare_template_rate": "share of lines with a rare template",
    "a__burstiness": "burstiness of event arrival",
    "a__dt_mean_log": "mean gap between events (log s)",
    "a__dt_std_log": "variation of gaps between events (log s)",
    "a__dt_max_log": "longest gap between events (log s)",
    "b__fatal_rate": "share of FATAL lines",
    "b__new_error_template_rate": "share of never-seen ERROR/FATAL lines",
    "b__unique_nodes": "distinct nodes per line",
    "b__unique_components": "number of components",
    "b__requests": "API requests in window",
    "b__latency_mean": "mean API latency (s)",
    "b__latency_p95": "p95 API latency (s)",
    "b__latency_max": "max API latency (s)",
    "b__http_4xx_5xx_rate": "share of HTTP 4xx/5xx responses",
    "b__vm_build_seconds_max": "slowest VM build/spawn (s)",
    "b__unique_entities": "distinct instances/requests per line",
    "b__replication_lines": "block replication lines",
    "b__delete_lines": "block delete lines",
    "b__exception_lines": "lines mentioning an exception",
    "b__block_size_mean_mb": "mean block size (MB)",
    "b__small_block_rate": "share of blocks under 60 MB",
    "b__unique_blocks": "distinct blocks per line",
}


def meaning(name, templates):
    if name == "tpl__OTHER":
        return "count of templates outside the baseline vocabulary"
    if name.startswith("tpl__"):
        t = templates.get(name[5:], "")
        return f"count of template {name[5:]} '{t[:70]}{'…' if len(t) > 70 else ''}'"
    return MEANING.get(name, name)


def _path_length(n):
    """Same formula as sklearn's _average_path_length, without per-call input validation."""
    n = np.asarray(n, dtype=float)
    out = np.where(n == 2, 1.0, 0.0)
    big = n > 2
    out[big] = 2.0 * (np.log(n[big] - 1.0) + np.euler_gamma) - 2.0 * (n[big] - 1.0) / n[big]
    return out


def _explainer(forest):
    """shap calls sklearn's helper once per tree node, which made construction ~5x slower.
    Swap in the plain-numpy version while building; the SHAP values are identical."""
    original = _iforest._average_path_length
    _iforest._average_path_length = _path_length
    try:
        return shap.TreeExplainer(forest)
    finally:
        _iforest._average_path_length = original


def _shap_towards_anomaly(model, row):
    """SHAP of the forest's path length. Shorter path = more anomalous, so negate."""
    if "explainer" not in model:
        model["explainer"] = _explainer(model["forest"])
        base = model["baseline"].to_numpy()
        total = np.asarray(model["explainer"].shap_values(base, check_additivity=False)).sum(axis=1)
        corr = np.corrcoef(total, model["base_raw"])[0, 1]
        model["sign"] = 1.0 if corr > 0 else -1.0      # orientation checked against the real score
    values = np.asarray(model["explainer"].shap_values(row, check_additivity=False))[0]
    return model["sign"] * values


def _evidence(det, k, z):
    df, w = det.df, det.windows
    s, e = w.at[k, "start"], w.at[k, "end"]
    model = det.models[k]
    first_seen = det.lookups()[0]
    window = df.iloc[s:e]
    ranked = []
    for tpl, g in window.groupby("event_template_id", sort=False):
        severity = 3 if g["level"].isin(["ERROR", "FATAL"]).any() else 2 if (g["level"] == "WARN").any() else 0
        novelty = 2 if first_seen[tpl] >= s else 1 if tpl not in model["vocab"] else 0
        lift = z.get(f"tpl__{tpl}", 0.0)
        ranked.append((severity + novelty + min(max(lift, 0.0), 6) / 2, len(g), tpl, g, novelty))
    out = []
    for _, count, tpl, g, novelty in sorted(ranked, key=lambda r: (r[0], r[1]), reverse=True)[:3]:
        out.append({
            "event_id": tpl,
            "template": g["template"].iloc[0],
            "count_in_window": int(count),
            "level": g["level"].mode().iloc[0],
            "status": {2: "never seen before this window", 1: "not in recent baseline", 0: "also in baseline"}[novelty],
            "examples": [{"line_id": int(r.line_id), "timestamp": str(r.timestamp),
                          "entity_id": r.entity_id, "raw_line": r.raw_line}
                         for r in g.head(2).itertuples()],
        })
    return out


def explain_window(det, k, threshold):
    model, df, w = det.models[k], det.df, det.windows
    X = det.matrix([k], model["vocab"])
    names = list(X.columns)
    values = X.to_numpy()[0].astype(float)
    base = model["baseline"].to_numpy().astype(float)
    mean = base.mean(axis=0)
    std = np.maximum(base.std(axis=0), [F.std_floor(n) for n in names])
    z = np.clip((values - mean) / std, -50, 50)
    contrib = _shap_towards_anomaly(model, X.to_numpy())
    templates = det.lookups()[1]
    total_z = np.abs(z).sum() or 1.0

    def feature(i):
        return {"name": names[i], "meaning": meaning(names[i], templates), "value": float(values[i]),
                "baseline_mean": float(mean[i]), "baseline_std": float(std[i]), "z": float(z[i]),
                "shap": float(contrib[i])}

    top = [feature(i) for i in np.argsort(-contrib)[:TOP]]
    breakdown = [{**{key: v for key, v in feature(i).items() if key != "shap"},
                  "share_of_total_abs_z": float(abs(z[i]) / total_z)} for i in np.argsort(-np.abs(z))[:TOP]]
    evidence = _evidence(det, k, dict(zip(names, z)))

    row = det.rows[k]
    spikes = {n: float(det.spike_signals.at[k, n]) for n in det.spike_signals.columns}
    s, e = w.at[k, "start"], w.at[k, "end"]
    lines = df.iloc[s:e]
    n_error = int(lines["level"].isin(["ERROR", "FATAL"]).sum())
    fatal = bool((lines["level"] == "FATAL").any())
    strong = row["score"] >= threshold + (1 - threshold) / 2
    severity = ("critical" if fatal and strong else
                "high" if strong or fatal else "medium")

    drivers = "; ".join(f"{f['meaning']} = {f['value']:.3g} (usual {f['baseline_mean']:.3g}, z={f['z']:+.1f})"
                        for f in top[:3])
    spike_name, spike_value = max(spikes.items(), key=lambda kv: kv[1])
    ev = evidence[0]
    summary = (
        f"{severity.upper()}: lines {lines['line_id'].min()}-{lines['line_id'].max()} "
        f"({lines['timestamp'].iloc[0]} to {lines['timestamp'].iloc[-1]}) scored {row['score']:.2f} "
        f"(threshold {threshold:.2f}; forest rank {row['if_rank']:.2f}, spike rank {row['spike_rank']:.2f}). "
        f"{n_error} ERROR/FATAL and {int((lines['level'] == 'WARN').sum())} WARNING lines. "
        f"Top forest drivers: {drivers}. "
        + (f"Spike: {MEANING[spike_name]} is {spike_value:.1f} standard deviations above the preceding windows. "
           if spike_value >= 2 else "No rate spike. ")
        + f"Key evidence: {ev['event_id']} '{ev['template'][:100]}' x{ev['count_in_window']} ({ev['status']})."
    )
    out = {"window": int(k), "split": w.at[k, "split"], "score": row["score"], "forest_z": row["if_z"],
           "forest_rank": row["if_rank"], "spike_z": row["spike_z"], "spike_rank": row["spike_rank"],
           "severity": severity, "line_id_range": [int(lines["line_id"].min()), int(lines["line_id"].max())],
           "position_range": [int(s), int(e)],
           "ts_start": str(lines["timestamp"].iloc[0]), "ts_end": str(lines["timestamp"].iloc[-1]),
           "entities": [x for x in lines["entity_id"].value_counts().index if x][:5],
           "top_features": top, "z_breakdown": breakdown, "spike_signals": spikes,
           "evidence": evidence, "summary": summary}
    if "alerts" in w:
        labels = lines["label"][lines["label"] != "-"]
        out["ground_truth"] = {"alert_lines": int(len(labels)), "classes": sorted(labels.unique())}
    return out


def is_complete(x):
    return bool(x and x["top_features"] and x["z_breakdown"] and x["evidence"] and x["summary"])


def group_anomalies(det, flags, explanations, threshold):
    """Merge overlapping/adjacent flagged windows into one anomaly, explained by its peak window."""
    groups = []
    for k in flags.index[flags]:
        x = explanations[k]
        last = groups[-1][-1] if groups else None
        if last and x["split"] == last["split"] and x["position_range"][0] <= last["position_range"][1]:
            groups[-1].append(x)
        else:
            groups.append([x])
    rank = {"medium": 0, "high": 1, "critical": 2}
    out = []
    for i, g in enumerate(groups, 1):
        peak = max(g, key=lambda x: (x["score"], x["forest_z"]))
        a = {"id": f"{det.df['source'].iloc[0].upper()}-{i:03d}", "source": det.df["source"].iloc[0],
             "split": peak["split"], "severity": max((x["severity"] for x in g), key=rank.get),
             "score": peak["score"], "threshold": threshold,
             "line_id_range": [min(x["line_id_range"][0] for x in g), max(x["line_id_range"][1] for x in g)],
             "ts_start": g[0]["ts_start"], "ts_end": g[-1]["ts_end"], "n_windows": len(g),
             "top_features": peak["top_features"], "z_breakdown": peak["z_breakdown"],
             "spike_signals": peak["spike_signals"], "evidence": peak["evidence"],
             "entities": peak["entities"], "summary": peak["summary"], "windows": g}
        if "label" in det.df:
            lo, hi = g[0]["position_range"][0], g[-1]["position_range"][1]
            labels = det.df["label"].iloc[lo:hi]
            labels = labels[labels != "-"]
            a["ground_truth"] = {"alert_lines": int(len(labels)), "classes": sorted(labels.unique())}
        out.append(a)
    return out
