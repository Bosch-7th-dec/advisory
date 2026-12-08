"""Uploaded text -> format detection -> common schema -> detector -> structured findings.

The detectors decide what is anomalous. Nothing in the uploaded text is executed.
"""
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from log_agent import cross, data, detect, explain, features as F, full_data, pipeline  # noqa: E402

MIN_LINES, MAX_LINES = 600, 200_000

PATTERNS = {
    "bgl": re.compile(r"^(?P<label>\S+) (?P<epoch>\d{9,10}) \d{4}\.\d\d\.\d\d (?P<node>\S+) "
                      r"(?P<ts>\d{4}-\d\d-\d\d-\d\d\.\d\d\.\d\d\.\d+) \S+ \S+ (?P<component>\S+) (?P<level>\S+) ?(?P<content>.*)$"),
    "hdfs": re.compile(r"^(?P<ts>\d{6} \d{6}) \d+ (?P<level>INFO|WARN|ERROR|FATAL) (?P<component>\S*dfs\.[^:]+): (?P<content>.*)$"),
    "openstack": re.compile(r"^(?:\S+\.log\S* )?(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) \d+ "
                            r"(?P<level>DEBUG|INFO|WARNING|ERROR|CRITICAL) (?P<component>(?:nova|neutron|keystone|glance|cinder)\S*) "
                            r"(?P<content>.*)$"),
}
LEVEL_WORD = re.compile(r"\b(FATAL|CRITICAL|SEVERE|ERROR|WARNING|WARN)\b", re.I)
ERROR_WORD = re.compile(r"\b(error|fail(ed|ure)?|exception|denied|refused|timed? ?out|invalid|unable|panic)\b", re.I)
TIMESTAMPS = [
    (re.compile(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[.,]\d+)?"), "%Y-%m-%d %H:%M:%S"),
    (re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) [ \d]\d \d\d:\d\d:\d\d"), "%Y %b %d %H:%M:%S"),
]
SYSLOG_PROGRAM = re.compile(r"\d\d:\d\d:\d\d \S+ ([\w./()-]+?)(?:\[\d+\])?:")


def detect_format(lines):
    sample = lines[:300]
    hits = {name: sum(bool(p.match(x)) for x in sample) / len(sample) for name, p in PATTERNS.items()}
    name, share = max(hits.items(), key=lambda kv: kv[1])
    return (name, share) if share >= 0.6 else ("generic", share)


def _generic_fields(line):
    ts = None
    for rx, fmt in TIMESTAMPS:
        m = rx.search(line)
        if m:
            text = m.group(0).replace("T", " ").split(",")[0].split(".")[0]
            if fmt.startswith("%Y %b"):
                text = "2000 " + " ".join(text.split())          # no year in syslog: placeholder
            ts = pd.to_datetime(text, format=fmt, errors="coerce")
            break
    word = LEVEL_WORD.search(line)
    level = data.LEVELS.get(word.group(1).upper(), "FATAL") if word else ("ERROR" if ERROR_WORD.search(line) else "INFO")
    program = SYSLOG_PROGRAM.search(line)
    if program:
        content = line[program.end():].strip()
    else:                                    # drop a leading timestamp so it does not shape the template
        content = re.sub(r"^\[[^\]]*\d\d:\d\d:\d\d[^\]]*\]\s*", "", line)
        for rx, _ in TIMESTAMPS:
            content = rx.sub("", content, count=1).strip()
    return ts, level, program.group(1) if program else "unknown", content


def parse(text):
    """Return (frame in the common schema, info about what was detected)."""
    lines = [x for x in text.splitlines() if x.strip()]
    if not lines:
        raise ValueError("The file is empty.")
    total = len(lines)
    lines = lines[:MAX_LINES]
    source, share = detect_format(lines)
    parser = full_data.Parser()
    rows = []
    unmatched = 0
    for number, line in enumerate(lines, 1):
        m = PATTERNS[source].match(line) if source != "generic" else None
        entity, shown = "", line
        if m:
            g = m.groupdict()
            content, component, level = g["content"], g["component"], data.LEVELS.get(g["level"].upper(), "INFO")
            if source == "bgl":
                ts = pd.to_datetime(g["ts"], format="%Y-%m-%d-%H.%M.%S.%f", errors="coerce")
                entity = g["node"]
                shown = line[len(g["label"]) + 1:]           # the ground-truth label is never shown or used
            elif source == "hdfs":
                ts = pd.to_datetime(g["ts"], format="%y%m%d %H%M%S", errors="coerce")
                block = data.BLOCK_RX.search(content)
                entity = block.group(0) if block else ""
            else:
                ts = pd.to_datetime(g["ts"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
                instance = data.INSTANCE_RX.search(content)
                request = data.REQ_RX.search(content)
                entity = (instance.group(1) or instance.group(2)) if instance else request.group(0) if request else ""
                content = re.sub(r"^\[req-[^\]]*\]\s*", "", content)     # request ids would shape the templates
        else:
            unmatched += source != "generic"
            ts, level, component, content = _generic_fields(line)
        rows.append((number, ts, component, level, parser(content), entity, shown, content))
    df = pd.DataFrame(rows, columns=["line_id", "timestamp", "component", "level", "cluster", "entity_id",
                                     "raw_line", "content"])
    has_time = float(df["timestamp"].notna().mean())
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if has_time == 0:
        df["timestamp"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(np.arange(len(df)), unit="s")
    else:
        df["timestamp"] = df["timestamp"].ffill().bfill()
    templates = parser.templates()
    df["source"] = source
    df["event_template_id"] = ("T" + df["cluster"].astype(str)).astype(object)
    df["template"] = df.pop("cluster").map(templates)
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    info = {"format": source, "format_match": share, "lines": len(df), "lines_in_file": total,
            "unmatched_lines": int(unmatched), "timestamps_found": has_time,
            "time_start": str(df["timestamp"].iloc[0]), "time_end": str(df["timestamp"].iloc[-1]),
            "templates": int(df["event_template_id"].nunique()),
            "levels": {k: int(v) for k, v in df["level"].value_counts().items()},
            "components": [(str(k), int(v)) for k, v in df["component"].value_counts().head(12).items()]}
    return df, info


@lru_cache(maxsize=1)
def pooled_model():
    """The generic-feature forest, fitted on the three 2k samples (as in log_agent.cross).

    Falls back to parsing `demo_files/` if `dataset/loghub/` is not present locally.
    """
    use_csv = (data.DATA_DIR / "BGL" / "BGL_2k.log_structured.csv").exists()
    demo_dir = Path(__file__).resolve().parent / "demo_files"
    demo_map = {
        "bgl": demo_dir / "bgl_2k_sample.log",
        "openstack": demo_dir / "openstack_2k_sample.log",
        "hdfs": demo_dir / "hdfs_2k_sample.log",
    }
    views = {}
    for s in ("bgl", "openstack", "hdfs"):
        if use_csv:
            d = data.load(s)
            labels = d["label"].to_numpy() if s == "bgl" else None
        else:
            raw_text = demo_map[s].read_text(encoding="utf-8", errors="replace")
            d, _ = parse(raw_text)
            if s == "bgl":
                raw_lines = [x for x in raw_text.splitlines() if x.strip()][:MAX_LINES]
                raw_labels = np.array([ln.split(maxsplit=1)[0] for ln in raw_lines])
                labels = raw_labels[d["line_id"].to_numpy() - 1]
            else:
                labels = None
        size = 10 if s == "bgl" else 40
        w = F.make_windows(len(d), size, size // 2 if s == "bgl" else 10)
        X = F.window_features(s, d, w)
        normal = pd.Series(True, index=w.index)
        if labels is not None:
            alert = labels != "-"
            normal = pd.Series([not alert[a:b].any() for a, b in zip(w["start"], w["end"])], index=w.index)
        views[s] = {"windows": w, "X": X, "normal": normal, "det": type("D", (), {"usable": w["start"] >= F.BURN_IN})}
    scaled = {s: cross._scaled(v) for s, v in views.items()}
    base = pd.concat([cross._train_normal(v, scaled[s]) for s, v in views.items()])
    forest = detect.fit_forest(base)
    return forest, base


def _window_plan(n, source):
    if n > 20_000:
        return 100, 100
    return (10, 5) if source == "bgl" or n < 1000 else (40, 10)


def _run_per_source(df, source):
    """The Milestone 2 ensemble, learning 'normal' from the uploaded file itself."""
    size, step = _window_plan(len(df), source)
    windows = F.make_windows(len(df), size, step)
    X = F.window_features(source, df, windows)
    normal = pd.Series(True, index=windows.index)
    refit = max(10, len(windows) // 200)
    det = detect.Detector(df, windows, X, normal, rank_window=60, refit=refit)
    threshold, _ = pipeline.calibrate(det)
    flags = det.run(threshold)
    scores = det.scores()
    early = scores.index.difference(flags.index)               # first half, scored out of sample
    flags = pd.concat([scores.loc[early, "score"] >= threshold, flags]).sort_index()
    explanations = {k: explain.explain_window(det, k, threshold) for k in flags.index[flags]}
    return det, windows, scores["score"], flags, explanations, threshold


def _run_pooled(df):
    """Unknown format: the pooled forest on dataset-agnostic features only."""
    size, step = _window_plan(len(df), "generic")
    windows = F.make_windows(len(df), size, step)
    X = F.window_features("hdfs", df, windows)
    X = X[[c for c in X.columns if c.startswith("a__")]].copy()
    X.attrs = {}
    fit = X[(windows["split"] == "train") & (windows["start"] >= F.BURN_IN)]
    iqr = (fit.quantile(0.75) - fit.quantile(0.25)).clip(lower=0.05)
    scaled = ((X - fit.median()) / iqr).clip(-20, 20)
    forest, base = pooled_model()
    usable = windows.index[windows["start"] >= F.BURN_IN]
    score = pd.Series(-forest.score_samples(scaled.loc[usable].to_numpy()), index=usable)
    middle = usable[windows.loc[usable, "split"] != "test"]
    threshold = float(np.quantile(score.loc[middle if len(middle) >= 20 else usable], 0.95))
    flags = score > threshold
    model = {"forest": forest, "baseline": base, "base_raw": -forest.score_samples(base.to_numpy())}
    std = np.maximum(base.to_numpy().std(axis=0), 0.25)
    mean = base.to_numpy().mean(axis=0)
    first, text = {}, {}
    for i, (t, s) in enumerate(zip(df["event_template_id"], df["template"])):
        first.setdefault(t, i)
        text[t] = s
    view = type("V", (), {"df": df, "windows": windows, "lookups": lambda self: (first, text),
                          "models": {k: {"vocab": []} for k in windows.index}})()
    names = list(X.columns)
    explanations = {}
    for k in flags.index[flags]:
        row = scaled.loc[[k]].to_numpy()
        contrib = explain._shap_towards_anomaly(model, row)
        z = np.clip((row[0] - mean) / std, -50, 50)
        top = [{"name": names[i], "meaning": explain.MEANING[names[i]], "value": float(X.loc[k].iloc[i]),
                "baseline_mean": float(mean[i] * iqr.iloc[i] + fit.median().iloc[i]),
                "baseline_std": float(std[i] * iqr.iloc[i]), "z": float(z[i]), "shap": float(contrib[i])}
               for i in np.argsort(-contrib)[:5]]
        s, e = windows.at[k, "start"], windows.at[k, "end"]
        lines = df.iloc[s:e]
        evidence = explain._evidence(view, k, {})
        severity = "high" if lines["level"].isin(["ERROR", "FATAL"]).mean() >= 0.5 else "medium"
        explanations[k] = {
            "score": float(score[k]), "severity": severity,
            "position_range": [int(s), int(e)], "top_features": top,
            "z_breakdown": [{**f, "share_of_total_abs_z": float(abs(f["z"]) / (np.abs(z).sum() or 1))}
                            for f in sorted(top, key=lambda f: -abs(f["z"]))],
            "evidence": evidence,
            "summary": f"Generic model score {score[k]:.3f} (threshold {threshold:.3f}). Unusual: "
                       + "; ".join(f"{f['meaning']} = {f['value']:.3g}" for f in top[:3])
                       + f". Key evidence: '{evidence[0]['template'][:100]}' x{evidence[0]['count_in_window']}."}
    return windows, score, flags, explanations, threshold


def _before(df, start, n=100):
    """What happened in the lines just before an anomaly (for 'what happened before?')."""
    part = df.iloc[max(start - n, 0):start]
    notable = part[part["level"].isin(["WARN", "ERROR", "FATAL"])]
    pick = notable if len(notable) else part
    out = []
    for (tpl, level), count in Counter(zip(pick["event_template_id"], pick["level"])).most_common(5):
        row = pick[pick["event_template_id"] == tpl].iloc[-1]
        out.append({"event_id": tpl, "level": level, "count": count, "template": row["template"],
                    "line": int(row["line_id"]), "raw_line": row["raw_line"]})
    return {"lines_looked_at": int(len(part)), "warning_or_error_lines": int(len(notable)), "events": out}


def _group(df, windows, flags, explanations, threshold):
    groups = []
    for k in flags.index[flags]:
        s, e = windows.at[k, "start"], windows.at[k, "end"]
        if groups and s <= groups[-1]["end"]:
            groups[-1]["end"] = max(e, groups[-1]["end"])
            groups[-1]["windows"].append(k)
        else:
            groups.append({"start": s, "end": e, "windows": [k]})
    rank = {"medium": 0, "high": 1, "critical": 2}
    out = []
    for i, g in enumerate(groups, 1):
        peak = max(g["windows"], key=lambda k: explanations[k]["score"])
        x = explanations[peak]
        part = df.iloc[g["start"]:g["end"]]
        out.append({
            "id": f"A{i}", "severity": max((explanations[k]["severity"] for k in g["windows"]), key=rank.get),
            "score": x["score"], "threshold": threshold, "first_line": int(part["line_id"].min()),
            "last_line": int(part["line_id"].max()), "ts_start": str(part["timestamp"].iloc[0]),
            "ts_end": str(part["timestamp"].iloc[-1]),
            "error_lines": int(part["level"].isin(["ERROR", "FATAL"]).sum()),
            "warning_lines": int((part["level"] == "WARN").sum()),
            "top_features": x["top_features"], "z_breakdown": x["z_breakdown"], "evidence": x["evidence"],
            "before": _before(df, g["start"]), "summary": x["summary"]})
    return sorted(out, key=lambda a: (-rank[a["severity"]], -a["score"], a["first_line"]))


def analyse(text):
    df, info = parse(text)
    result = {"info": info, "anomalies": [], "timeline": [], "notes": []}
    if info["lines_in_file"] > MAX_LINES:
        result["notes"].append(f"Only the first {MAX_LINES:,} lines were analysed.")
    if len(df) < MIN_LINES:
        result["model"] = "none"
        result["notes"].append(f"The anomaly detector needs at least {MIN_LINES} lines to learn what is normal; "
                               f"this file has {len(df)}. No anomalies were computed.")
        return result
    if info["format"] == "generic":
        windows, score, flags, explanations, threshold = _run_pooled(df)
        result["model"] = "generic pooled forest"
        result["notes"] += [
            "Unrecognised format: the generic pooled model is used (rates, template variety and timing only). "
            "CONFIDENCE IS LOWER; it was never evaluated on this kind of log.",
            "The threshold is the 95th percentile of this file's earlier part: it marks the most unusual stretches "
            "even in a healthy log, and a problem that is constant throughout the file is not 'unusual'."]
    else:
        _, windows, score, flags, explanations, threshold = _run_per_source(df, info["format"])
        result["model"] = f"{info['format']} ensemble (Isolation Forest + spike detector)"
        result["notes"] += [
            "Normal behaviour is learned from the earlier part of this same file, so problems already present "
            "at the start can be missed.",
            "The threshold is the 95th percentile of a middle slice of this file: the detector always marks "
            "the most unusual few percent, even in a healthy log."]
    if info["timestamps_found"] < 0.9:
        result["notes"].append("Many lines have no readable timestamp; timing features are unreliable.")
    result["anomalies"] = _group(df, windows, flags, explanations, threshold)
    result["threshold"] = threshold
    result["window_lines"] = int(windows["end"].iloc[0] - windows["start"].iloc[0])
    result["flagged_windows"], result["scored_windows"] = int(flags.sum()), int(len(score))
    result["timeline"] = [{"line": int(windows.at[k, "end"]), "score": float(score[k]), "flagged": bool(flags.get(k, False))}
                          for k in score.index]
    return result
