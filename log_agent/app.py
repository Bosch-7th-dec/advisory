"""Streamlit page over the reports.  Run:  streamlit run log_agent/app.py"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

OUT = Path(__file__).resolve().parents[1] / "reports"
SOURCES = ["bgl", "openstack", "hdfs"]


@st.cache_data
def load(source, mtime):
    return json.loads((OUT / f"m2_{source}.json").read_text(encoding="utf-8"))


def available(source):
    f = OUT / f"m2_{source}.json"
    return load(source, f.stat().st_mtime) if f.exists() else None


def timeline(source, d):
    t = pd.DataFrame(d["timeline"])
    line = alt.Chart(t).mark_line().encode(
        x=alt.X("line_end:Q", title="line position (time order)"),
        y=alt.Y("score:Q", title="anomaly score", scale=alt.Scale(domain=[0, 1])),
        tooltip=["line_end", "split", "score", "if_z", "spike_z"])
    flagged = alt.Chart(t[t["flagged"]]).mark_circle(color="#c93c37", size=60).encode(x="line_end:Q", y="score:Q")
    threshold = alt.Chart(pd.DataFrame({"y": [d["config"]["threshold"]]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
    layers = [line, flagged, threshold]
    if "alerts" in t:
        layers.append(alt.Chart(t[t["alerts"] > 0]).mark_tick(color="#d98c1f", thickness=2).encode(
            x="line_end:Q", y=alt.datum(0.02)))
    st.altair_chart(alt.layer(*layers).properties(height=260, title=f"{source.upper()} score timeline"),
                    width="stretch")
    st.caption("Red dots: flagged windows. Dashed: threshold from validation."
               + (" Orange ticks: windows with a labelled alert." if "alerts" in t else " No labels for this source."))


def headline(source, d):
    st.subheader(source.upper())
    c = st.columns(4)
    if "metrics" in d:
        m = d["metrics"]["test"]
        c[0].metric("Precision (test)", f"{m['precision']:.2f}", help="target >= 0.80")
        c[1].metric("Recall (test)", f"{m['recall']:.2f}", help="target >= 0.75")
        c[2].metric("F1 (test)", f"{m['f1']:.2f}", help="target >= 0.77")
        c[3].metric("False-positive rate", f"{m['fpr']:.2f}", help="target <= 0.15")
    else:
        c[0].metric("Labels", "none")
        c[1].metric("Flagged windows", f"{d['flagged_windows']}/{d['held_out_windows']}")
        c[2].metric("Anomalies", len(d["anomalies"]))
        c[3].metric("XAI coverage", f"{d['xai_coverage']:.0%}")


def explanation(a):
    st.markdown(f"#### {a['id']} · {a['severity']}")
    st.write(a["summary"])
    if "ground_truth" in a:
        g = a["ground_truth"]
        st.info(f"Ground truth: {g['alert_lines']} labelled alert lines {', '.join(g['classes'])}")
    top = pd.DataFrame(a["top_features"])
    st.markdown("**SHAP: what pushed the forest towards 'anomalous'**")
    st.altair_chart(alt.Chart(top).mark_bar().encode(
        x=alt.X("shap:Q", title="signed SHAP contribution"), y=alt.Y("name:N", sort="-x", title=None),
        tooltip=["meaning", "value", "z", "shap"]), width="stretch")
    st.dataframe(top[["name", "meaning", "value", "baseline_mean", "baseline_std", "z", "shap"]],
                 hide_index=True, width="stretch")
    st.markdown("**z-score breakdown (share of total |z|)**")
    st.dataframe(pd.DataFrame(a["z_breakdown"])[
        ["name", "value", "baseline_mean", "baseline_std", "z", "share_of_total_abs_z"]],
        hide_index=True, width="stretch")
    st.markdown("**Evidence log lines**")
    for e in a["evidence"]:
        st.markdown(f"`{e['event_id']}` ×{e['count_in_window']} · {e['level']} · {e['status']}")
        st.code("\n".join(x["raw_line"] for x in e["examples"]), language=None)


st.set_page_config(page_title="Log Analysis Agent", layout="wide")
st.title("Explainable Log Analysis Agent")
choice = st.sidebar.selectbox("Dataset", SOURCES + ["all"])
data = {s: available(s) for s in (SOURCES if choice == "all" else [choice])}
missing = [s for s, d in data.items() if d is None]
if missing:
    st.warning(f"No report for {', '.join(missing)}. Run: python -m log_agent.run --dataset all")
data = {s: d for s, d in data.items() if d is not None}
if not data:
    st.stop()

def selection():
    f = OUT / "m2_anomalies.json"
    if not f.exists():
        return
    s = json.loads(f.read_text(encoding="utf-8"))["model_selection"]
    st.markdown(f"**BGL final model: {s['selected']}**, chosen on validation only ({s['rule']}).")
    bgl = data["bgl"]
    rows = []
    for name, val, test in [("per-source ensemble", s["per_source"]["val"], bgl["metrics"]["test"]),
                            ("pooled generic-feature forest", s["pooled"]["val"], s["pooled"]["test"])]:
        for split, m in (("validation", val), ("test", test)):
            rows.append({"model": name, "selected": name == s["selected"], "split": split,
                         **{k: round(m[k], 3) for k in ("precision", "recall", "f1", "fpr")}})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


for source, d in data.items():
    headline(source, d)
    if source == "bgl":
        selection()
    timeline(source, d)

st.subheader("Anomalies")
anomalies = {a["id"]: a for d in data.values() for a in d["anomalies"]}
if not anomalies:
    st.write("No anomalies flagged.")
else:
    st.dataframe(pd.DataFrame([{
        "id": a["id"], "source": a["source"], "split": a["split"], "severity": a["severity"],
        "score": round(a["score"], 3), "first line": a["line_id_range"][0], "last line": a["line_id_range"][1],
        "start": a["ts_start"], "top driver": a["top_features"][0]["name"],
        **({"labelled alerts": a["ground_truth"]["alert_lines"]} if "ground_truth" in a else {}),
    } for a in anomalies.values()]), hide_index=True, width="stretch")
    explanation(anomalies[st.selectbox("Explain anomaly", list(anomalies))])

st.subheader("Early-warning signals")
for source, d in data.items():
    e = d["early_warning"]
    s = e["summary"]
    st.markdown(f"**{source.upper()}**: {s['pre_flagged']}/{s['onsets_held_out']} held-out onsets pre-flagged "
                f"(chance level {s['chance_pre_flag_rate']:.0%}). Event = {s['event_definition']}.")
    if e["precursors"]:
        st.dataframe(pd.DataFrame(e["precursors"])[
            ["event_id", "template", "onsets_preceded", "of", "lift_vs_random_stretch", "median_lead_lines"]],
            hide_index=True, width="stretch")
