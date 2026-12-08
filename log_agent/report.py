"""JSON, Markdown and PNG outputs in reports/."""
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import ROOT, SCHEMA  # noqa: E402

OUT = ROOT / "reports"
BLUE, RED, ORANGE, GREY = "#2f6fb0", "#c93c37", "#d98c1f", "#8a94a0"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def timeline(r):
    w, s, flags, df = r["windows"], r["scores"], r["flags"], r["df"]
    idx = s.index
    x = w.loc[idx, "end"].to_numpy()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5), sharex=True, height_ratios=[2, 1])
    a1.plot(x, s["score"], color=BLUE, lw=1.2, label="ensemble score")
    a1.axhline(r["config"]["threshold"], color=GREY, ls="--", lw=1,
               label=f"threshold {r['config']['threshold']:.2f} (from validation)")
    f = flags[flags].index
    a1.scatter(w.loc[f, "end"], s.loc[f, "score"], color=RED, s=18, zorder=3, label="flagged window")
    n = len(df)
    for a in (a1, a2):
        a.axvline(n * 0.5, color="black", lw=0.8)
        a.axvline(n * 0.7, color="black", lw=0.8)
    for pos, name in [(0.25, "train"), (0.6, "validation"), (0.85, "test")]:
        a1.text(n * pos, 1.06, name, ha="center")
    a1.set_ylim(-0.03, 1.13)
    a1.legend(frameon=False, loc="lower left", fontsize=8)
    if "label" in df:
        for p in np.flatnonzero((df["label"] != "-").to_numpy()):
            a2.axvline(p + 1, color=RED, lw=0.6, alpha=0.5)
        a2.set_yticks([])
        a2.set_ylabel("labelled\nalerts")
    else:
        bad = df["level"].isin(["WARN", "ERROR", "FATAL"]).to_numpy()
        a2.plot(np.arange(1, n + 1), np.convolve(bad, np.ones(r["config"]["window"]), mode="same"), color=ORANGE)
        a2.set_ylabel("WARN+ lines\nper window")
    a2.set_xlabel("line position (time order)")
    a1.set_title(f"{r['source'].upper()}: anomaly score timeline" + ("" if "label" in df else " (unlabelled)"))
    fig.tight_layout()
    fig.savefig(OUT / f"m2_{r['source']}_score_timeline.png")
    plt.close(fig)


def shap_summary(r):
    values = defaultdict(list)
    for x in r["explanations"].values():
        for f in x["top_features"]:
            values[f["name"]].append(f["shap"])
    if not values:
        return
    n = len(r["explanations"])
    top = sorted(values.items(), key=lambda kv: sum(kv[1]), reverse=True)[:12][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([k for k, _ in top], [sum(v) / n for _, v in top], color=BLUE)
    for i, (_, v) in enumerate(top):
        ax.text(sum(v) / n, i, f" in {len(v)}/{n}", va="center", fontsize=7)
    ax.set_xlabel("mean SHAP contribution towards 'anomalous' over flagged windows")
    ax.set_title(f"{r['source'].upper()}: what drives the flags (top-5 features per window)")
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(OUT / f"m2_{r['source']}_shap_summary.png")
    plt.close(fig)


def early_signals(r):
    ind = r["early"]["indicators"][:8][::-1]
    if not ind:
        return
    y = np.arange(len(ind))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(y + 0.2, [d["onsets_preceded"] / d["of"] for d in ind], height=0.4, color=RED,
            label="onsets with this feature raised in the 100 lines before")
    ax.barh(y - 0.2, [d["share_of_all_windows_elevated"] for d in ind], height=0.4, color=GREY,
            label="share of all windows with it raised (base rate)")
    ax.set_yticks(y, [d["feature"] for d in ind])
    ax.set_xlim(0, 1)
    ax.set_title(f"{r['source'].upper()}: candidate early-warning features (z >= 2)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / f"m2_{r['source']}_early_signals.png")
    plt.close(fig)


def comparison(bgl, cross):
    m, p, l = bgl["metrics"]["test"], cross["sources"]["bgl"], cross["leave_bgl_out"]
    ab = bgl["ablations"]
    rows = [("per-source ensemble\n(selected on val)", m), ("per-source forest", ab["forest only (rolling baseline)"]),
            ("spike only", ab["spike detector only"]), ("pooled forest\n(candidate)", cross["candidate"]["test"]), ("pooled (a),\nBGL left out", l)]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(rows))
    for i, (key, name, color) in enumerate([("precision", "precision", BLUE), ("recall", "recall", ORANGE),
                                            ("f1", "F1", RED), ("fpr", "FPR", GREY)]):
        bars = ax.bar(x + (i - 1.5) * 0.2, [r[key] for _, r in rows], 0.2, label=name, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5)
    ax.set_xticks(x, [n for n, _ in rows])
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, ncol=4, loc="upper right")
    ax.set_title("BGL test slice: per-source models vs one pooled model on dataset-agnostic features")
    fig.tight_layout()
    fig.savefig(OUT / "m2_pooled_vs_per_source.png")
    plt.close(fig)


def payload(r):
    d = {"source": r["source"], "schema": SCHEMA, "config": r["config"], "tried_on_validation": r["tried"],
         "latency": r["latency"], "xai_coverage": r["xai_coverage"],
         "flagged_windows": int(r["flags"].sum()), "held_out_windows": int(len(r["flags"])),
         "early_warning": r["early"], "anomalies": r["anomalies"]}
    for key in ("metrics", "ablations", "unlabelled_check"):
        if key in r:
            d[key] = r[key]
    s = r["scores"].join(r["windows"]).join(r["flags"].rename("flagged"))
    s["flagged"] = s["flagged"].fillna(False).astype(bool)
    s["line_end"] = s["end"]
    d["timeline"] = s[["line_end", "split", "score", "if_z",
                       "spike_z", "flagged"] + (["alerts"] if "alerts" in s else [])].to_dict("records")
    return d


def _num(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def write_source(r):
    OUT.mkdir(exist_ok=True)
    (OUT / f"m2_{r['source']}.json").write_text(json.dumps(payload(r), indent=1, default=_num), encoding="utf-8")
    timeline(r)
    shap_summary(r)
    early_signals(r)


def _markdown(parts, cross):
    out = ["# Milestone 2: flagged anomalies with explanations", "",
           "Generated by `python -m log_agent.run`. One entry per anomaly (merged flagged windows), "
           "explained at its peak window. Per-window explanations are in `m2_anomalies.json`."]
    for source, d in parts.items():
        out += ["", f"## {source.upper()} ({len(d['anomalies'])} anomalies"
                f"{'' if 'metrics' in d else ', UNLABELLED'})"]
        for a in d["anomalies"]:
            out += ["", f"### {a['id']} · {a['severity']} · {a['split']} · lines {a['line_id_range'][0]}-"
                    f"{a['line_id_range'][1]} · score {a['score']:.2f}",
                    f"_{a['ts_start']} to {a['ts_end']}, {a['n_windows']} window(s)_", "", a["summary"], "",
                    "| Feature | Value | Baseline mean ± std | SHAP | z |", "|---|---:|---:|---:|---:|"]
            out += [f"| `{f['name']}` | {f['value']:.3g} | {f['baseline_mean']:.3g} ± {f['baseline_std']:.3g} "
                    f"| {f['shap']:+.2f} | {f['z']:+.1f} |" for f in a["top_features"]]
            out += ["", "Share of total |z|: " + ", ".join(
                f"`{f['name']}` {f['share_of_total_abs_z']:.0%}" for f in a["z_breakdown"]), "", "Evidence:"]
            for e in a["evidence"]:
                out.append(f"- {e['event_id']} x{e['count_in_window']} ({e['level']}, {e['status']}): "
                           f"line {e['examples'][0]['line_id']}: `{e['examples'][0]['raw_line'][:220]}`")
            if "ground_truth" in a:
                g = a["ground_truth"]
                out.append(f"\nGround truth: {g['alert_lines']} alert lines {', '.join(g['classes'])}")
    (OUT / "m2_anomalies.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_combined(cross):
    """m2_anomalies.json/.md cover every source that has been run so far."""
    parts = {}
    for source in ("bgl", "openstack", "hdfs"):
        f = OUT / f"m2_{source}.json"
        if f.exists():
            parts[source] = json.loads(f.read_text(encoding="utf-8"))
    slim = {k: v for k, v in cross.items() if k not in ("scores", "candidate", "selected")}
    anomalies = [a for d in parts.values() for a in d["anomalies"]]
    (OUT / "m2_anomalies.json").write_text(json.dumps(
        {"model_selection": {"selected": cross["selected"], "rule": "validation FPR <= 0.15, then F1, then ROC-AUC",
                             "per_source": parts.get("bgl", {}).get("config"), "pooled": cross["candidate"]},
         "cross_system_pooled_a": slim, "anomalies": anomalies}, indent=1, default=_num), encoding="utf-8")
    _markdown(parts, cross)
