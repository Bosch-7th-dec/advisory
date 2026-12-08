"""Load the Loghub structured CSVs into one common schema.

Common columns: line_id, timestamp, source, component, level, event_template_id,
entity_id, raw_line  (plus template text, message content and, for BGL only, label).

Timestamps carry no timezone in any of the three sources. They are kept as naive
"source-local" time and are only ever compared within one source, never across
sources. All three formats include a year (HDFS uses a 2-digit year).
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "loghub"
SOURCES = {"bgl": "BGL", "openstack": "OpenStack", "hdfs": "HDFS"}

SCHEMA = ["line_id", "timestamp", "source", "component", "level",
          "event_template_id", "entity_id", "raw_line"]

LEVELS = {"INFO": "INFO", "WARN": "WARN", "WARNING": "WARN", "ERROR": "ERROR",
          "SEVERE": "ERROR", "FATAL": "FATAL"}

BLOCK_RX = re.compile(r"blk_-?\d+")
UUID_RX = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
INSTANCE_RX = re.compile(r"\[instance: (" + UUID_RX + r")\]|/servers/(" + UUID_RX + r")")
REQ_RX = re.compile(r"req-" + UUID_RX)


def _timestamps(source, d):
    if source == "bgl":
        return pd.to_datetime(d["Time"], format="%Y-%m-%d-%H.%M.%S.%f")
    if source == "openstack":
        return pd.to_datetime(d["Date"] + " " + d["Time"], format="%Y-%m-%d %H:%M:%S.%f")
    return pd.to_datetime(d["Date"].str.zfill(6) + d["Time"].str.zfill(6), format="%y%m%d%H%M%S")


def _entity(source, row):
    if source == "bgl":
        return row["Node"]
    if source == "hdfs":
        m = BLOCK_RX.search(row["Content"])
        return m.group(0) if m else ""
    m = INSTANCE_RX.search(row["Content"])
    if m:
        return m.group(1) or m.group(2)
    m = REQ_RX.search(row["ADDR"])
    return m.group(0) if m else ""


def load(source):
    """Return the time-ordered line frame of one source."""
    name = SOURCES[source]
    base = DATA_DIR / name / f"{name}_2k.log"
    d = pd.read_csv(f"{base}_structured.csv", dtype=str, keep_default_na=False)
    raw = base.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(raw) != len(d):
        raise ValueError(f"{name}: raw lines ({len(raw)}) != structured rows ({len(d)})")

    out = pd.DataFrame({
        "line_id": d["LineId"].astype(int),
        "timestamp": _timestamps(source, d),
        "source": source,
        "component": d["Component"],
        "level": d["Level"].str.upper().map(LEVELS).fillna("INFO"),
        "event_template_id": d["EventId"],
        "entity_id": [_entity(source, r) for r in d.to_dict("records")],
        "raw_line": raw,
        "template": d["EventTemplate"],
        "content": d["Content"],
    })
    if source == "bgl":
        out["label"] = d["Label"]
    # OpenStack concatenates several service log files, so sort by time (stable on ties).
    return out.sort_values("timestamp", kind="stable").reset_index(drop=True)
