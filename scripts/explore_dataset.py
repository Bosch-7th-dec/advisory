"""Milestone 1 - Loghub dataset exploration.

Usage:  python scripts/explore_dataset.py [dataset_root] [reports_dir]
Defaults: dataset/loghub  reports/

Loads every <System>_2k.log (raw) and its *_structured.csv / *_templates.csv,
normalises timestamps and levels, and writes stats (JSON + CSV) and PNG charts.
"""
import json
import warnings
warnings.filterwarnings("ignore", message="This pattern")
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else "dataset/loghub"
OUT = sys.argv[2] if len(sys.argv) > 2 else "reports"
os.makedirs(OUT, exist_ok=True)

CATEGORY = {
    "HDFS": "Distributed", "Hadoop": "Distributed", "Spark": "Distributed",
    "Zookeeper": "Distributed", "OpenStack": "Distributed",
    "BGL": "Supercomputer", "HPC": "Supercomputer", "Thunderbird": "Supercomputer",
    "Windows": "OS", "Linux": "OS", "Mac": "OS",
    "Android": "Mobile", "HealthApp": "Mobile",
    "Apache": "Server app", "OpenSSH": "Server app", "Proxifier": "Standalone",
}

# ---------------------------------------------------------------- timestamps
PLACEHOLDER_YEAR = "2000"  # for sources whose logs carry no year


def ts(sys_name, df):
    s = lambda c: df[c].astype(str).str.strip()
    f = None
    if sys_name == "Android":
        x, f = PLACEHOLDER_YEAR + "-" + s("Date") + " " + s("Time"), "%Y-%m-%d %H:%M:%S.%f"
    elif sys_name == "Apache":
        x, f = s("Time"), "%a %b %d %H:%M:%S %Y"
    elif sys_name == "BGL":
        x, f = s("Time"), "%Y-%m-%d-%H.%M.%S.%f"
    elif sys_name == "HDFS":
        x, f = s("Date").str.zfill(6) + s("Time").str.zfill(6), "%y%m%d%H%M%S"
    elif sys_name in ("HPC",):
        return pd.to_datetime(pd.to_numeric(df["Time"], errors="coerce"), unit="s")
    elif sys_name == "Thunderbird":
        return pd.to_datetime(pd.to_numeric(df["Timestamp"], errors="coerce"), unit="s")
    elif sys_name in ("Hadoop", "Zookeeper"):
        x, f = s("Date") + " " + s("Time"), "%Y-%m-%d %H:%M:%S,%f"
    elif sys_name == "HealthApp":
        x, f = s("Time"), "%Y%m%d-%H:%M:%S:%f"
    elif sys_name in ("Linux", "Mac"):
        x, f = PLACEHOLDER_YEAR + " " + s("Month") + " " + s("Date") + " " + s("Time"), "%Y %b %d %H:%M:%S"
    elif sys_name == "OpenSSH":
        x, f = PLACEHOLDER_YEAR + " " + s("Date") + " " + s("Day") + " " + s("Time"), "%Y %b %d %H:%M:%S"
    elif sys_name == "OpenStack":
        x, f = s("Date") + " " + s("Time"), "%Y-%m-%d %H:%M:%S.%f"
    elif sys_name == "Proxifier":
        x, f = PLACEHOLDER_YEAR + "." + s("Time"), "%Y.%m.%d %H:%M:%S"
    elif sys_name == "Spark":
        x, f = s("Date") + " " + s("Time"), "%y/%m/%d %H:%M:%S"
    elif sys_name == "Windows":
        x, f = s("Date") + " " + s("Time"), "%Y-%m-%d %H:%M:%S"
    else:
        return pd.Series(pd.NaT, index=df.index)
    return pd.to_datetime(x, format=f, errors="coerce")


# ---------------------------------------------------------------- levels
LEVEL_MAP = {
    "D": "DEBUG", "V": "DEBUG", "I": "INFO", "W": "WARN", "E": "ERROR", "F": "FATAL",
    "INFO": "INFO", "WARN": "WARN", "WARNING": "WARN", "ERROR": "ERROR", "FATAL": "FATAL",
    "SEVERE": "ERROR", "DEBUG": "DEBUG", "NOTICE": "INFO", "TRACE": "DEBUG",
    "FAILURE": "ERROR", "SUCCESS": "INFO",
}
ERR_KW = re.compile(r"\b(error|fail(ed|ure)?|exception|fatal|denied|refused|timeout|timed out|"
                    r"invalid|unable|cannot|abort(ed)?|panic|corrupt(ed)?|lost|unreachable)\b", re.I)


def level(sys_name, df):
    if "Level" in df.columns and sys_name not in ("Linux",):  # Linux 'Level' is host-ish ('combo')
        lv = df["Level"].astype(str).str.strip().str.upper().map(LEVEL_MAP)
        src = "native"
    else:
        lv = pd.Series(np.nan, index=df.index, dtype=object)
        src = "inferred"
    inferred = np.where(df["Content"].astype(str).str.contains(ERR_KW), "ERROR", "INFO")
    lv = lv.fillna(pd.Series(inferred, index=df.index))
    return lv, src


def component(sys_name, df):
    for c in ("Component", "Program", "Process"):
        if c in df.columns:
            return df[c].astype(str)
    return pd.Series(sys_name, index=df.index)


def host(df):
    for c in ("Node", "Location", "User", "ADDR"):
        if c in df.columns:
            return df[c].astype(str)
    return pd.Series("", index=df.index)


# ---------------------------------------------------------------- templates
MASKS = [
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I), "<UUID>"),
    (re.compile(r"\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b"), "<IP>"),
    (re.compile(r"blk_-?\d+"), "blk_<ID>"),
    (re.compile(r"\b0x[0-9a-f]+\b", re.I), "<HEX>"),
    (re.compile(r"\b[0-9a-f]{12,}\b", re.I), "<HEX>"),
    (re.compile(r"(/[\w.\-]+)+"), "<PATH>"),
    (re.compile(r"-?\b\d+(\.\d+)?\b"), "<NUM>"),
]


def mask(msg):
    for rx, rep in MASKS:
        msg = rx.sub(rep, msg)
    return re.sub(r"\s+", " ", msg).strip()


# ---------------------------------------------------------------- metrics
METRIC_RX = {
    # generic key=value / key: value numbers
    "kv": re.compile(r"\b([A-Za-z][\w.]{1,30})\s*[=:]\s*(-?\d+(?:\.\d+)?)\b"),
    "ms": re.compile(r"\b(?:in|took|time[: ]+)\s*(\d+(?:\.\d+)?)\s*ms\b", re.I),
    "http": re.compile(r"status:\s*(\d{3})\s+len:\s*(\d+)\s+time:\s*(\d+\.\d+)"),
    "proxifier": re.compile(r"(\d+) bytes sent, (\d+) bytes received, lifetime (\S+)"),
    "hdfs_size": re.compile(r"size (\d+)"),
}

ID_RX = {
    "hdfs_block": re.compile(r"blk_-?\d+"),
    "uuid": re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I),
    "openstack_req": re.compile(r"req-[0-9a-f\-]{36}"),
    "hadoop_attempt": re.compile(r"attempt_\d+_\d+_[mr]_\d+_\d+"),
    "hadoop_container": re.compile(r"container_\d+_\d+_\d+_\d+"),
    "spark_task": re.compile(r"TID \d+"),
    "ssh_pid": None,  # handled via Pid column
}


def lifetime_to_s(x):
    p = [float(v) for v in re.split(r"[:]", x) if v.replace(".", "").isdigit()]
    if not p:
        return np.nan
    if len(p) == 3:
        return p[0] * 3600 + p[1] * 60 + p[2]
    if len(p) == 2:
        return p[0] * 60 + p[1]
    return p[0]


def desc(v):
    v = pd.Series(v, dtype=float).dropna()
    if v.empty:
        return None
    return {"n": int(v.size), "min": float(v.min()), "mean": float(v.mean()),
            "p95": float(v.quantile(0.95)), "max": float(v.max())}


# ---------------------------------------------------------------- main
def count_lines(p):
    with open(p, "rb") as fh:
        return sum(1 for _ in fh)


inventory = []
for dp, dn, fn in os.walk(ROOT):
    dn[:] = [d for d in dn if d != ".git"]
    for f in fn:
        p = os.path.join(dp, f)
        ext = os.path.splitext(f)[1] or "(none)"
        if f.endswith(".log"):
            ext = ".log"
        try:
            n = count_lines(p)
        except Exception:
            n = None
        inventory.append({"path": os.path.relpath(p, os.path.dirname(ROOT)).replace("\\", "/"),
                          "bytes": os.path.getsize(p), "lines": n, "ext": ext})
pd.DataFrame(inventory).sort_values("path").to_csv(f"{OUT}/inventory.csv", index=False)

systems = sorted(d for d in os.listdir(ROOT) if os.path.isfile(os.path.join(ROOT, d, f"{d}_2k.log")))
summary, all_frames, report = [], [], {}
SERIES = {}

for name in systems:
    base = os.path.join(ROOT, name, f"{name}_2k.log")
    raw = open(base, encoding="utf-8", errors="replace").read().splitlines()
    df = pd.read_csv(base + "_structured.csv", dtype=str, keep_default_na=False)
    tpl = pd.read_csv(base + "_templates.csv", dtype=str, keep_default_na=False)
    df["ts"] = ts(name, df)
    df["level"], lvl_src = level(name, df)
    df["component"] = component(name, df)
    df["host"] = host(df)
    df["masked"] = df["Content"].astype(str).map(mask)
    df["system"] = name
    r = {"category": CATEGORY.get(name, "?"), "raw_lines": len(raw), "rows": len(df),
         "columns": [c for c in df.columns if c not in ("ts", "level", "component", "host", "masked", "system")],
         "level_source": lvl_src,
         "raw_examples": raw[:3] + [raw[i] for i in sorted(np.random.default_rng(0).choice(len(raw), 3, replace=False))],
         "ts_parsed_pct": float(df["ts"].notna().mean() * 100),
         "ts_min": str(df["ts"].min()), "ts_max": str(df["ts"].max()),
         "span_hours": float((df["ts"].max() - df["ts"].min()).total_seconds() / 3600) if df["ts"].notna().any() else None,
         "non_monotonic_ts": int((df["ts"].diff().dt.total_seconds() < 0).sum()),
         "levels": df["level"].value_counts().to_dict(),
         "native_levels": df["Level"].value_counts().head(10).to_dict() if "Level" in df.columns else None,
         "n_components": int(df["component"].nunique()),
         "top_components": df["component"].value_counts().head(8).to_dict(),
         "n_hosts": int(df["host"].nunique()),
         "top_hosts": df["host"].value_counts().head(5).to_dict(),
         "n_templates_gt": int(df["EventId"].nunique()),
         "n_templates_file": len(tpl),
         "n_templates_masked": int(df["masked"].nunique()),
         "top_templates": [{"EventId": k[0], "template": k[1], "count": int(v)}
                           for k, v in df.groupby(["EventId", "EventTemplate"]).size()
                           .sort_values(ascending=False).head(10).items()]}
    err = df["level"].isin(["ERROR", "FATAL"])
    warn = df["level"].eq("WARN")
    r["error_count"], r["warn_count"] = int(err.sum()), int(warn.sum())
    r["error_rate_pct"] = float(err.mean() * 100)
    r["errors_by_component"] = df[err]["component"].value_counts().head(8).to_dict()
    r["top_error_templates"] = df[err].groupby("EventTemplate").size().sort_values(ascending=False).head(5).to_dict()

    # labels
    if "Label" in df.columns:
        lab = df["Label"].astype(str)
        r["labels"] = lab.value_counts().to_dict()
        r["anomaly_pct"] = float((lab != "-").mean() * 100)

    # event categories by keyword
    cats = {
        "startup": r"\b(start(ed|ing)?|boot(ing)?|initiali[sz]|launch|registered)\b",
        "shutdown": r"\b(shut(ting)? ?down|stop(ped|ping)?|terminat(e|ed|ing)|exit(ed|ing)?|kill(ed)?)\b",
        "error/exception": r"\b(error|exception|fatal|panic)\b",
        "failure": r"\bfail(ed|ure|s)?\b",
        "timeout": r"\b(timeout|timed out)\b",
        "retry": r"\b(retry|retrying|re-?try|reconnect)\b",
        "auth_failure": r"(authentication failure|failed password|invalid user|auth.*fail|denied)",
        "connection": r"\b(connect(ion|ed)?|disconnect(ed)?|socket)\b",
    }
    r["event_categories"] = {k: int(df["Content"].str.contains(v, case=False, regex=True).sum()) for k, v in cats.items()}

    # metrics
    content = df["Content"].astype(str)
    kv = Counter()
    kv_vals = defaultdict(list)
    for m in content:
        for k, v in METRIC_RX["kv"].findall(m):
            kv[k] += 1
            kv_vals[k].append(float(v))
    r["kv_metrics"] = {k: desc(kv_vals[k]) for k, c in kv.most_common(8) if c >= 20}
    ms = content.str.extract(METRIC_RX["ms"])[0].astype(float)
    if ms.notna().sum():
        r["duration_ms"] = desc(ms)
    h = content.str.extract(METRIC_RX["http"])
    if h[0].notna().sum():
        r["http_status"] = h[0].value_counts().to_dict()
        r["http_resp_len"] = desc(h[1].astype(float))
        r["http_latency_s"] = desc(h[2].astype(float))
        df["latency_s"] = h[2].astype(float)
    if name == "Proxifier":
        p = content.str.extract(METRIC_RX["proxifier"])
        r["bytes_sent"] = desc(p[0].astype(float))
        r["bytes_received"] = desc(p[1].astype(float))
        r["conn_lifetime_s"] = desc(p[2].dropna().map(lifetime_to_s))
    if name == "HDFS":
        r["block_size_bytes"] = desc(content.str.extract(METRIC_RX["hdfs_size"])[0].astype(float))

    # correlation IDs spanning components
    ids = {}
    for k, rx in ID_RX.items():
        if rx is None:
            continue
        ex = content.str.findall(rx)
        e = df.assign(_id=ex).explode("_id").dropna(subset=["_id"])
        if len(e) < 10:
            continue
        g = e.groupby("_id")
        ids[k] = {"unique_ids": int(g.ngroups),
                  "mean_events_per_id": float(g.size().mean()),
                  "ids_spanning_multi_components": int((g["component"].nunique() > 1).sum()),
                  "ids_spanning_multi_hosts": int((g["host"].nunique() > 1).sum())}
    if name == "OpenSSH":
        g = df.groupby("Pid")
        ids["ssh_session_pid"] = {"unique_ids": int(g.ngroups), "mean_events_per_id": float(g.size().mean()),
                                  "ids_spanning_multi_components": 0, "ids_spanning_multi_hosts": 0}
    r["correlation_ids"] = ids

    # spikes: per-minute counts (or coarser bins when span is long)
    t = df.dropna(subset=["ts"]).set_index("ts").sort_index()
    if len(t) > 10:
        span = r["span_hours"] or 0
        rule = "1min" if span <= 6 else ("1h" if span <= 24 * 14 else "1D")
        c = t.resample(rule).size()
        z = (c - c.mean()) / (c.std() or 1)
        r["bin"] = rule
        r["nonempty_bins"] = int((c > 0).sum())
        r["max_bin"] = {"time": str(c.idxmax()), "count": int(c.max())}
        r["spikes_z3"] = [{"time": str(i), "count": int(v)} for i, v in c[z > 3].sort_values(ascending=False).head(5).items()]
        e = t[t["level"].isin(["ERROR", "FATAL"])].resample(rule).size()
        if len(e):
            r["max_error_bin"] = {"time": str(e.idxmax()), "count": int(e.max())}
        SERIES[name] = c
    report[name] = r
    summary.append({"system": name, "category": r["category"], "rows": len(df), "raw_lines": len(raw),
                    "start": r["ts_min"], "end": r["ts_max"],
                    "span_h": round(r["span_hours"], 2) if r["span_hours"] is not None else None,
                    "components": r["n_components"], "hosts": r["n_hosts"],
                    "templates": r["n_templates_gt"], "errors": r["error_count"], "warns": r["warn_count"],
                    "err_rate_pct": round(r["error_rate_pct"], 2), "level_src": lvl_src,
                    "anomaly_pct": round(r.get("anomaly_pct"), 2) if "anomaly_pct" in r else None})
    all_frames.append(df)

summ = pd.DataFrame(summary)
summ.to_csv(f"{OUT}/summary_per_system.csv", index=False)
with open(f"{OUT}/exploration_stats.json", "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1, default=str)

allx = pd.concat(all_frames, ignore_index=True)
allx[["system", "ts", "level", "component", "host", "EventId", "EventTemplate", "Content"]].to_csv(
    f"{OUT}/unified_events.csv", index=False)

# ---------------------------------------------------------------- charts
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
LV_COL = {"DEBUG": "#9aa5b1", "INFO": "#4c78a8", "WARN": "#f2a541", "ERROR": "#d64545", "FATAL": "#7a1f1f"}

# 1. level mix per system
lv = allx.groupby(["system", "level"]).size().unstack(fill_value=0)
lv = lv[[c for c in LV_COL if c in lv.columns]]
ax = lv.plot(kind="barh", stacked=True, figsize=(9, 6), color=[LV_COL[c] for c in lv.columns], width=0.8)
ax.set_xlabel("events (2,000 per system)"); ax.set_ylabel("")
ax.set_title("Log level mix per system (native or keyword-inferred)")
ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.16))
plt.tight_layout(); plt.savefig(f"{OUT}/levels_per_system.png"); plt.close()

# 2. error rate per system
s = summ.sort_values("err_rate_pct")
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(s["system"], s["err_rate_pct"], color="#d64545")
for y, v in enumerate(s["err_rate_pct"]):
    ax.text(v + 0.3, y, f"{v:.1f}%", va="center", fontsize=8)
ax.set_xlabel("% of events at ERROR/FATAL"); ax.set_title("Error rate per system")
plt.tight_layout(); plt.savefig(f"{OUT}/error_rate_per_system.png"); plt.close()

# 3. template diversity
s = summ.sort_values("templates")
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(s["system"], s["templates"], color="#4c78a8")
for y, v in enumerate(s["templates"]):
    ax.text(v + 1, y, str(v), va="center", fontsize=8)
ax.set_xlabel("distinct event templates in 2k lines"); ax.set_title("Template diversity per system")
plt.tight_layout(); plt.savefig(f"{OUT}/templates_per_system.png"); plt.close()

# 4. timelines (small multiples)
fig, axes = plt.subplots(4, 4, figsize=(15, 11))
for ax, df in zip(axes.flat, all_frames):
    name = df["system"].iloc[0]
    c = SERIES.get(name)
    if c is not None:
        ax.plot(c.index, c.values, color="#4c78a8", lw=1)
        e = df.dropna(subset=["ts"])
        e = e[e["level"].isin(["ERROR", "FATAL"])].set_index("ts").resample(report[name]["bin"]).size()
        if len(e):
            ax.plot(e.index, e.values, color="#d64545", lw=1)
        ax.set_title(f"{name}  (per {report[name]['bin']})", fontsize=10)
    else:
        ax.set_title(f"{name} (no timestamps)", fontsize=10)
    ax.tick_params(labelsize=7); ax.tick_params(axis="x", rotation=30)
fig.suptitle("Events over time (blue = all, red = ERROR/FATAL)", fontsize=13)
plt.tight_layout(); plt.savefig(f"{OUT}/timelines.png"); plt.close()

# 5. labelled anomalies
lab = allx[allx["system"].isin(["BGL", "Thunderbird"])]
if len(lab):
    lr = pd.concat([f[["system", "Label"]] for f in all_frames if "Label" in f.columns])
    lr["Label"] = lr["Label"].where(lr["Label"] != "-", "normal (-)")
    t = lr.groupby(["Label", "system"]).size().unstack(fill_value=0)
    ax = t.plot(kind="barh", figsize=(8, 4.5), color=["#4c78a8", "#f2a541"])
    ax.set_xscale("log"); ax.set_xlabel("events (log scale)"); ax.set_ylabel("")
    ax.set_title("Ground-truth labels (BGL, Thunderbird)")
    plt.tight_layout(); plt.savefig(f"{OUT}/labels_bgl_thunderbird.png"); plt.close()

# 6. OpenStack API latency
os_df = next((f for f in all_frames if f["system"].iloc[0] == "OpenStack"), None)
if os_df is not None and "latency_s" in os_df:
    v = os_df["latency_s"].dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(v, bins=40, color="#4c78a8")
    ax.axvline(v.quantile(0.95), color="#d64545", ls="--", label=f"p95 = {v.quantile(0.95):.3f}s")
    ax.set_xlabel("nova API response time (s)"); ax.set_ylabel("requests"); ax.legend(frameon=False)
    ax.set_title("OpenStack nova-api latency distribution")
    plt.tight_layout(); plt.savefig(f"{OUT}/openstack_latency.png"); plt.close()

print(summ.to_string(index=False))
print(f"\nwrote {OUT}/exploration_stats.json, summary_per_system.csv, inventory.csv, unified_events.csv, *.png")
