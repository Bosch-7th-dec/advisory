"""What rises before a problem? Descriptive lead-time analysis.

An "event" is a problem line (BGL: labelled alert; OpenStack: WARNING, HTTP 5xx or slow
request; HDFS: WARNING). An onset is an event line with no other event in the 20 lines
before it. A precursor window ends at or before the onset and contains no event line.
"""
import numpy as np
import pandas as pd

from . import features as F

QUIET = 20        # lines without an event before an onset
HORIZON = 100     # how far back a warning may start
NEAR = 40         # lines before the onset searched for precursor templates


def event_lines(r):
    df = r["df"]
    if "label" in df:
        return (df["label"] != "-").to_numpy(), "labelled alert line"
    warn = (df["level"] == "WARN").to_numpy()
    if r["source"] == "openstack":
        lat = df["content"].str.extract(F.HTTP_RX)[1].astype(float)
        train = lat.iloc[:int(len(df) * F.TRAIN_END)]
        slow = (lat > train.quantile(0.99)).to_numpy()
        return warn | slow, "WARNING line or request slower than the train p99 latency (UNLABELLED proxy)"
    return warn, "WARNING (block-serving exception) line (UNLABELLED proxy)"


def analyse(r):
    df, w = r["df"], r["windows"]
    event, definition = event_lines(r)
    hits = np.flatnonzero(event)
    onsets = [i for k, i in enumerate(hits) if k == 0 or i - hits[k - 1] > QUIET]
    t = df["timestamp"]
    scored = r["scores"].index
    clean = {k for k in scored if not event[w.at[k, "start"]:w.at[k, "end"]].any()}
    flags = r["flags"]

    rows = []
    for o in onsets:
        split = next(s for s, (lo, hi) in F.split_bounds(len(df)).items() if lo <= o < hi)
        near = sorted((k for k in clean if o - HORIZON <= w.at[k, "end"] <= o), key=lambda k: w.at[k, "end"])
        row = {"onset_line_id": int(df["line_id"].iat[o]), "onset_ts": str(t.iat[o]), "split": split,
               "quiet_windows_before": len(near)}
        if split != "train":
            warned = [k for k in near if flags.get(k, False)]
            row["pre_flagged"] = bool(warned)
            if warned:
                first = w.at[warned[0], "start"]
                row["lead_lines"] = int(o - first)
                # The warning can only be raised once the window is complete.
                done = w.at[warned[0], "end"] - 1
                row["lead_lines_after_window_complete"] = int(o - done)
                row["lead_seconds"] = float((t.iat[o] - t.iat[done]).total_seconds())
        rows.append(row)

    # Features that were already unusual in a quiet window before the onset.
    X = r["X"]
    ref = X[(w["split"] == "train") & r["normal"] & r["det"].usable]
    std = pd.Series([max(ref[c].std(), F.std_floor(c)) for c in X.columns], index=X.columns)
    z = (X - ref.mean()) / std
    base_rate = (z.loc[[k for k in w.index if w.at[k, "start"] >= F.BURN_IN]] >= 2).mean()
    usable = [o for o in onsets if o >= F.BURN_IN]
    indicators = []
    for c in X.columns:
        leads = []
        for o in usable:
            up = [k for k in w.index if o - HORIZON <= w.at[k, "end"] <= o
                  and not event[w.at[k, "start"]:w.at[k, "end"]].any() and z.at[k, c] >= 2]
            if up:
                leads.append(o - min(w.at[k, "end"] - 1 for k in up))
        if len(leads) >= 2:
            indicators.append({"feature": c, "onsets_preceded": len(leads), "of": len(usable),
                               "median_lead_lines": float(np.median(leads)),
                               "share_of_all_windows_elevated": float(base_rate[c])})
    indicators.sort(key=lambda d: (d["onsets_preceded"] / d["of"] - d["share_of_all_windows_elevated"],
                                   d["onsets_preceded"]), reverse=True)

    # Templates over-represented in the quiet lines just before an onset.
    tpl = df["event_template_id"].to_numpy()
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(df) - NEAR, 500)
    precursors = []
    stretches = [[i for i in range(max(o - NEAR, 0), o) if not event[i]] for o in onsets]
    for name in pd.unique(tpl[[i for s in stretches for i in s]]):
        found = [(o, [i for i in s if tpl[i] == name]) for o, s in zip(onsets, stretches)]
        found = [(o, ids) for o, ids in found if ids]
        if len(found) < 2:
            continue
        random_share = np.mean([(tpl[a:a + NEAR] == name).any() for a in starts])
        share = len(found) / len(onsets)
        o, ids = found[0]
        precursors.append({
            "event_id": str(name), "template": df["template"].iat[ids[0]], "onsets_preceded": len(found),
            "of": len(onsets), "lift_vs_random_stretch": float(share / max(random_share, 1 / 500)),
            "median_lead_lines": float(np.median([o_ - min(ids_) for o_, ids_ in found])),
            "example": df["raw_line"].iat[ids[-1]],
        })
    precursors = [p for p in precursors if p["lift_vs_random_stretch"] > 1.2]
    precursors.sort(key=lambda d: (d["lift_vs_random_stretch"], d["onsets_preceded"]), reverse=True)

    held_out = [x for x in rows if x["split"] != "train"]
    warned = [x for x in held_out if x.get("pre_flagged")]
    # Chance level: how often is there a flag in the horizon before a random quiet line?
    chance = []
    after_train = [i for i in range(F.split_bounds(len(df))["val"][0], len(df)) if not event[i]]
    for o in rng.choice(after_train, min(300, len(after_train)), replace=False):
        chance.append(any(flags.get(k, False) for k in clean if o - HORIZON <= w.at[k, "end"] <= o))
    summary = {
        "event_definition": definition, "onsets_total": len(onsets), "onsets_held_out": len(held_out),
        "pre_flagged": len(warned), "chance_pre_flag_rate": float(np.mean(chance)),
        "median_lead_lines": float(np.median([x["lead_lines_after_window_complete"] for x in warned])) if warned else None,
        "median_lead_seconds": float(np.median([x["lead_seconds"] for x in warned])) if warned else None,
    }
    return {"summary": summary, "onsets": rows, "indicators": indicators[:8], "precursors": precursors[:8]}


def unlabelled_check(r):
    """How often do flagged vs unflagged held-out windows contain known failure patterns?"""
    df, w, flags = r["df"], r["windows"], r["flags"]
    lat = df["content"].str.extract(F.HTTP_RX).astype(float)
    signals = {"WARNING line": df["level"] == "WARN",
               "ERROR/FATAL line": df["level"].isin(["ERROR", "FATAL"]),
               "'exception' in message": df["content"].str.contains("exception", case=False)}
    if r["source"] == "openstack":
        p99 = lat[1].iloc[:int(len(df) * F.TRAIN_END)].quantile(0.99)
        signals[f"request latency > train p99 ({p99:.3f} s)"] = lat[1] > p99
        signals["HTTP 4xx/5xx"] = lat[0] >= 400
    out = []
    for name, mask in signals.items():
        has = pd.Series({k: bool(mask.iloc[w.at[k, "start"]:w.at[k, "end"]].any()) for k in flags.index})
        if not has.any():
            out.append({"signal": name, "flagged": None, "unflagged": None, "note": "never occurs"})
            continue
        out.append({"signal": name, "flagged": float(has[flags].mean()) if flags.any() else None,
                    "unflagged": float(has[~flags].mean()) if (~flags).any() else None})
    return {"flagged_windows": int(flags.sum()), "held_out_windows": int(len(flags)), "signals": out}
