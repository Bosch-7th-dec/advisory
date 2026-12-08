"""Sliding count windows and their features. Every feature is causal: it uses only
the window's own lines and lines that came before it.

Group (a), dataset-agnostic: prefix "a__".   Group (b), per source: "b__" and "tpl__".
"""
import re
from collections import Counter

import numpy as np
import pandas as pd

TRAIN_END, VAL_END = 0.50, 0.70          # time-ordered 50 / 20 / 30 split of lines
BURN_IN = 200                            # lines before "never seen" is meaningful
TOP_TEMPLATES = 30

HTTP_RX = r"status: (\d{3}) len: \d+ time: (\d+\.\d+)"
BUILD_RX = r"Took (\d+\.\d+) seconds to (?:build|spawn)"
SIZE_RX = r"(?:size |of size )(\d+)"


def split_bounds(n_lines):
    a, b = int(n_lines * TRAIN_END), int(n_lines * VAL_END)
    return {"train": (0, a), "val": (a, b), "test": (b, n_lines)}


def make_windows(n_lines, size, step):
    """Windows are generated inside each split, so none straddles a boundary.
    The last window of a split is right-aligned so every line is covered."""
    rows = []
    for split, (lo, hi) in split_bounds(n_lines).items():
        starts = list(range(lo, hi - size + 1, step))
        if starts and starts[-1] + size < hi:
            starts.append(hi - size)
        rows += [{"start": s, "end": s + size, "split": split} for s in starts]
    return pd.DataFrame(rows)


def line_columns(df):
    """Per-line values shared by the window features."""
    seen = Counter()
    first_index = {}
    prior = np.zeros(len(df), dtype=int)
    for i, t in enumerate(df["event_template_id"]):
        prior[i] = seen[t]
        seen[t] += 1
        first_index.setdefault(t, i)
    http = df["content"].str.extract(HTTP_RX).astype(float)
    t = df["timestamp"].astype("datetime64[ns]").astype("int64").to_numpy() / 1e9
    return {
        "t": t,
        "dt": np.diff(t, prepend=t[0]),
        "first": df["event_template_id"].map(first_index).to_numpy(),
        "prior": prior,
        "error": df["level"].isin(["ERROR", "FATAL"]).to_numpy(),
        "fatal": (df["level"] == "FATAL").to_numpy(),
        "warn": (df["level"] == "WARN").to_numpy(),
        "tpl": df["event_template_id"].to_numpy(),
        "component": df["component"].to_numpy(),
        "entity": df["entity_id"].to_numpy(),
        "status": http[0].to_numpy(),
        "latency": http[1].to_numpy(),
        "build_s": df["content"].str.extract(BUILD_RX)[0].astype(float).to_numpy(),
        "size": df["content"].str.extract(SIZE_RX)[0].astype(float).to_numpy(),
        "content": df["content"],
    }


def _agnostic(c, s, e):
    n = e - s
    tpl = c["tpl"][s:e]
    p = np.array(list(Counter(tpl).values())) / n
    dt = c["dt"][s + 1:e]
    mu, sd = dt.mean(), dt.std()
    duration = c["t"][e - 1] - c["t"][s]
    new = c["first"][s:e] >= s            # template first appeared inside this window
    return {
        "a__event_rate_log": np.log1p(n / max(duration, 1e-3)),
        "a__error_rate": c["error"][s:e].mean(),
        "a__warn_rate": c["warn"][s:e].mean(),
        "a__unique_templates": len(p) / n,
        "a__template_entropy": float(-(p * np.log2(p)).sum()),
        "a__new_template_rate": new.mean(),
        "a__rare_template_rate": ((c["prior"][s:e] < 3) | new).mean(),
        "a__burstiness": float((sd - mu) / (sd + mu)) if sd + mu > 0 else 0.0,
        "a__dt_mean_log": np.log1p(mu),
        "a__dt_std_log": np.log1p(sd),
        "a__dt_max_log": np.log1p(dt.max()),
    }


def _specific(source, c, s, e):
    n = e - s
    if source == "bgl":
        err_new = c["error"][s:e] & (c["first"][s:e] >= s)
        return {
            "b__fatal_rate": c["fatal"][s:e].mean(),
            "b__new_error_template_rate": err_new.mean(),
            "b__unique_nodes": len(set(c["entity"][s:e])) / n,
            "b__unique_components": len(set(c["component"][s:e])),
        }
    if source == "openstack":
        lat = c["latency"][s:e]
        lat = lat[~np.isnan(lat)]
        status = c["status"][s:e]
        build = c["build_s"][s:e]
        build = build[~np.isnan(build)]
        return {
            "b__requests": float(len(lat)),
            "b__latency_mean": float(lat.mean()) if len(lat) else 0.0,
            "b__latency_p95": float(np.quantile(lat, 0.95)) if len(lat) else 0.0,
            "b__latency_max": float(lat.max()) if len(lat) else 0.0,
            "b__http_4xx_5xx_rate": float((status >= 400).sum() / max(len(lat), 1)),
            "b__vm_build_seconds_max": float(build.max()) if len(build) else 0.0,
            "b__unique_entities": len(set(c["entity"][s:e])) / n,
        }
    # hdfs
    text = c["content"].iloc[s:e]
    size = c["size"][s:e]
    size = size[~np.isnan(size)]
    return {
        "b__replication_lines": float(text.str.contains(r"replicat|addStoredBlock", case=False).sum()),
        "b__delete_lines": float(text.str.contains(r"delet|invalidSet", case=False).sum()),
        "b__exception_lines": float(text.str.contains(r"exception", case=False).sum()),
        "b__block_size_mean_mb": float(size.mean() / 2**20) if len(size) else 0.0,
        "b__small_block_rate": float((size < 60 * 2**20).mean()) if len(size) else 0.0,
        "b__unique_blocks": len(set(c["entity"][s:e])) / n,
    }


def window_features(source, df, windows, c=None):
    """Group (a) + fixed group (b) features, one row per window."""
    c = c or line_columns(df)
    rows = [{**_agnostic(c, s, e), **_specific(source, c, s, e)}
            for s, e in zip(windows["start"], windows["end"])]
    return pd.DataFrame(rows, index=windows.index)


def vocabulary(df, windows, base_idx):
    """Top templates in the baseline windows' lines (the template-vector columns)."""
    lines = sorted({i for k in base_idx for i in range(windows.at[k, "start"], windows.at[k, "end"])})
    tpl = df["event_template_id"].to_numpy()[lines]
    return [t for t, _ in Counter(tpl).most_common(TOP_TEMPLATES)]


def template_counts(df, windows, idx, vocab):
    tpl = df["event_template_id"].to_numpy()
    rows = []
    for k in idx:
        cnt = Counter(tpl[windows.at[k, "start"]:windows.at[k, "end"]])
        row = {f"tpl__{t}": cnt.get(t, 0) for t in vocab}
        row["tpl__OTHER"] = sum(v for t, v in cnt.items() if t not in set(vocab))
        rows.append(row)
    return pd.DataFrame(rows, index=list(idx))


def std_floor(name):
    """Smallest standard deviation used in z-scores, so constant baselines stay finite."""
    if name.startswith("tpl__"):
        return 0.5
    if "rate" in name or name.startswith("a__unique") or name.startswith("b__unique_"):
        return 0.05
    if "latency" in name:
        return 0.02
    if name.endswith("_lines") or name in ("b__requests", "b__unique_components"):
        return 1.0
    if "size_mean_mb" in name or "seconds" in name:
        return 2.0
    return 0.25
