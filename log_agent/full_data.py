"""Parse the full BGL and HDFS_v1 logs with online Drain3, and cache the result.

A template id depends only on the line and the lines before it.
"""
import array
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

from .data import LEVELS, ROOT

FULL = ROOT / "dataset" / "full"
CACHE = FULL / "cache"

MASK = re.compile(r"(?P<blk>blk_-?\d+)|(?P<ip>/?\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?)"
                  r"|(?P<hex>0x[0-9a-fA-F]+|\b[0-9a-f]{8,}\b)|(?P<num>(?<![A-Za-z])-?\d+)")
BLOCK = re.compile(r"blk_-?\d+")


class Parser:
    def __init__(self):
        config = TemplateMinerConfig()
        config.profiling_enabled = False
        self.miner = TemplateMiner(config=config)
        self.cache = {}

    def __call__(self, content):
        masked = MASK.sub(lambda m: f"<{m.lastgroup}>", content)
        cluster = self.cache.get(masked)
        if cluster is None:
            cluster = self.cache[masked] = self.miner.add_log_message(masked)["cluster_id"]
        return cluster

    def templates(self):
        return {c.cluster_id: c.get_template() for c in self.miner.drain.clusters}


def find(folder, name):
    hits = sorted(folder.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {folder}; run log_agent/fetch.py first")
    return hits[0]


def load_bgl(path=None):
    """Line frame in the common schema (plus template, content, label), time-ordered."""
    cache = CACHE / "bgl.parquet"
    if path is None and cache.exists():
        df = pd.read_parquet(cache)
    else:
        parser = Parser()
        cols = {k: [] for k in ("timestamp", "component", "level", "tpl", "entity_id", "raw_line", "content", "label")}
        with open(path or find(FULL / "bgl", "BGL.log"), encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\r\n")
                p = line.split(maxsplit=9)
                if len(p) < 9:
                    continue
                content = p[9] if len(p) > 9 else ""
                cols["label"].append(p[0])
                cols["timestamp"].append(p[4])
                cols["entity_id"].append(p[3])
                cols["component"].append(p[7])
                cols["level"].append(LEVELS.get(p[8], "INFO"))
                cols["tpl"].append(parser(content))
                cols["content"].append(content)
                cols["raw_line"].append(line)
        text = parser.templates()
        df = pd.DataFrame(cols)
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d-%H.%M.%S.%f", errors="coerce").ffill().bfill()
        df["line_id"] = np.arange(1, len(df) + 1)
        df["source"] = "bgl"
        df["event_template_id"] = "T" + df["tpl"].astype(str)
        df["template"] = df.pop("tpl").map(text)
        df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
        if path is None:
            CACHE.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache)
    # plain object arrays: repeated .to_numpy() on millions of Arrow strings is too slow
    df["event_template_id"] = df["event_template_id"].astype(object)
    return df


def load_hdfs(path=None, labels=None):
    """Arrays per line and per (block, line) pair, plus block labels."""
    cache = CACHE / "hdfs.npz"
    if path is None and cache.exists():
        return dict(np.load(cache, allow_pickle=False))
    log = Path(path or find(FULL / "hdfs", "HDFS.log"))
    parser = Parser()
    times, warn, tpl, offset = array.array("q"), array.array("b"), array.array("i"), array.array("q")
    pair_block, pair_line = array.array("i"), array.array("i")
    blocks, days = {}, {}
    position = 0
    with open(log, "rb") as f:
        for raw in f:
            start, position = position, position + len(raw)
            p = raw.decode("utf-8", errors="replace").rstrip("\r\n").split(maxsplit=5)
            if len(p) < 6:
                continue
            date, clock = p[0], p[1]
            if date not in days:
                days[date] = int(datetime.strptime(date, "%y%m%d").replace(tzinfo=timezone.utc).timestamp())
            line = len(times)
            times.append(days[date] + int(clock[:2]) * 3600 + int(clock[2:4]) * 60 + int(clock[4:6]))
            warn.append(p[3] != "INFO")
            tpl.append(parser(p[5]))
            offset.append(start)
            for b in set(BLOCK.findall(p[5])):
                pair_block.append(blocks.setdefault(b, len(blocks)))
                pair_line.append(line)
    table = pd.read_csv(labels or find(FULL / "hdfs", "anomaly_label.csv"))
    truth = dict(zip(table["BlockId"], table["Label"] == "Anomaly"))
    text = parser.templates()
    out = {
        "time": np.frombuffer(times, dtype=np.int64), "warn": np.frombuffer(warn, dtype=np.int8),
        "tpl": np.frombuffer(tpl, dtype=np.int32), "offset": np.frombuffer(offset, dtype=np.int64),
        "pair_block": np.frombuffer(pair_block, dtype=np.int32), "pair_line": np.frombuffer(pair_line, dtype=np.int32),
        "block_name": np.array(list(blocks)),
        "label": np.array([truth.get(b, -1) for b in blocks], dtype=np.int8),
        "template_id": np.array(list(text), dtype=np.int32), "template_text": np.array(list(text.values())),
        "log_path": np.array(str(log)),
    }
    if path is None:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **out)
    return out


def raw_lines(log_path, offsets, wanted):
    """{line index: raw text} for the requested line indices."""
    out = {}
    with open(log_path, "rb") as f:
        for i in sorted(set(int(x) for x in wanted)):
            f.seek(int(offsets[i]))
            out[i] = f.readline().decode("utf-8", errors="replace").rstrip("\r\n")
    return out
