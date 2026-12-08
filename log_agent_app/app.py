"""Run:  .venv\\Scripts\\streamlit.exe run log_agent_app\\app.py"""
import hashlib
import json
import sys
import threading
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from log_agent import evaluate  # noqa: E402
from log_agent_app import advisory, engine, narrator  # noqa: E402

DEMO = HERE / "demo_files"
SAMPLES = {"BGL supercomputer (has labelled, known failures)": DEMO / "bgl_2k_sample.log",
           "HDFS storage (no labels)": DEMO / "hdfs_2k_sample.log",
           "OpenStack cloud (no labels)": DEMO / "openstack_2k_sample.log",
           "OpenSSH (unknown format: generic model)": DEMO / "openssh_2k_sample.log"}


@st.cache_data(show_spinner=False)
def analyse(text):
    return engine.analyse(text)


@st.cache_data(show_spinner=False)
def run_advisory(text_hash, _result, active_model, corr_url, pred_url):
    report = advisory.run_advisory_pipeline(_result, model=active_model)
    return report.model_dump(mode="json")


@st.cache_data(show_spinner="Reading the evaluation report (first time only)...", persist="disk")
def reference_metrics(path, mtime):
    """Evaluation numbers read from the real report files."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    t = pd.DataFrame(d["timeline"])
    t = t[t["split"] == "test"]
    m = evaluate.report(t["alerts"] > 0, t["flagged"], t["score"], 10)
    return m, f"windows of {d['config']['window']} lines"


def reliability():
    st.markdown("#### How reliable is the detector? (2,000-line sample results)")
    st.caption("Measured on the labelled BGL 2,000-line benchmark sample, NOT on your file. Your file has no labels, "
               "so no accuracy can be computed for it.")
    path = ROOT / "reports" / "m2_bgl.json"
    if not path.exists():
        st.write("No evaluation report found. Run: python -m log_agent.run --dataset bgl")
        return
    m, unit = reference_metrics(str(path), path.stat().st_mtime)
    st.markdown(f"**BGL 2k sample, test split**: per-source ensemble, {unit}, "
                f"{m['positives']} positives in {m['samples']} test windows")
    st.dataframe(pd.DataFrame([{
        "metric": k, "value": round(m[k], 3), "95% low": round(m["ci95"][k][0], 3),
        "95% high": round(m["ci95"][k][1], 3), "random guess": round(m["random_guess"][k], 3),
        "flag everything": round(m["flag_everything"][k], 3),
        "target": f"{evaluate.TARGETS[k][0]} {evaluate.TARGETS[k][1]}" if k in evaluate.TARGETS else ""}
        for k in evaluate.KEYS if k in m]), hide_index=True, width="stretch")
    st.caption("These numbers are modest and miss the targets. In the evaluated run the threshold was chosen with "
               "validation labels and the model trained on normal windows; on an uploaded file there are no labels, "
               "so this page can do no better and may do worse. HDFS, OpenStack and the generic model have no "
               "labelled evaluation on the 2k samples.")


@st.cache_resource(show_spinner=False)
def warm(model):
    threading.Thread(target=narrator.warm_up, args=(model,), daemon=True).start()


def show_answer(answer):
    # st.text: model output and log text are never rendered as markdown, links or images
    st.text(answer["text"])
    if answer.get("rejected"):
        with st.expander("The LLM answer that failed the check (not trusted)"):
            st.text(answer["rejected"])
    if answer["source"] == "template":
        st.caption(f"Template summaries shown ({answer['reason']}).")
    else:
        st.caption(f"Written by {answer['source']}. Checked: the cited anomaly ids and line numbers exist in the "
                   "findings. The wording itself is not fact-checked.")


def cited_lines(result, answer):
    texts = {}
    for a in result["anomalies"]:
        for e in a["evidence"]:
            for x in e["examples"]:
                texts[x["line_id"]] = x["raw_line"]
        for e in a["before"]["events"]:
            texts[e["line"]] = e["raw_line"]
    found = [f"L{n}: {texts[n]}" for n in sorted(answer["lines"]) if n in texts]
    if found or answer["ids"]:
        with st.expander(f"Citations: {', '.join(sorted(answer['ids'])) or '-'} · {len(found)} log line(s)"):
            st.code("\n".join(found) or "(no individual lines cited)", language=None)


def detail(a):
    st.markdown(f"#### {a['id']} · {a['severity']} · lines {a['first_line']}-{a['last_line']}")
    st.caption(f"{a['ts_start']} to {a['ts_end']} · score {a['score']:.3f} (threshold {a['threshold']:.3f}) · "
               f"{a['error_lines']} error and {a['warning_lines']} warning lines")
    st.text(a["summary"])
    top = pd.DataFrame(a["top_features"])
    left, right = st.columns(2)
    left.markdown("**SHAP: what pushed the model towards 'anomalous'**")
    left.altair_chart(alt.Chart(top).mark_bar().encode(
        x=alt.X("shap:Q", title="signed contribution"), y=alt.Y("meaning:N", sort="-x", title=None),
        tooltip=["name", "value", "z"]), width="stretch")
    right.markdown("**Compared with normal (z-score)**")
    right.dataframe(top[["meaning", "value", "baseline_mean", "z"]], hide_index=True, width="stretch")
    st.markdown("**Evidence lines**")
    for e in a["evidence"]:
        st.caption(f"{e['event_id']} ×{e['count_in_window']} · {e['level']} · {e['status']}")
        st.code("\n".join(f"L{x['line_id']}: {x['raw_line']}" for x in e["examples"]), language=None)
    with st.expander(f"In the {a['before']['lines_looked_at']} lines before "
                     f"({a['before']['warning_or_error_lines']} warning/error)"):
        st.code("\n".join(f"L{e['line']} ×{e['count']}: {e['raw_line']}" for e in a["before"]["events"]) or "-",
                language=None)


def status_badge(label, status_info):
    status = status_info.status.value
    msg = status_info.message
    if status == "available":
        st.success(f"**{label}**: `{status}` — {msg}")
    elif status == "not_configured":
        st.info(f"**{label}**: `{status}` — {msg}")
    else:
        st.warning(f"**{label}**: `{status}` — {msg}")


def format_advisory_markdown(report: advisory.AdvisoryReport) -> str:
    lines = [
        f"# LogPulse Advisory Report — {report.incident_id}",
        f"- Generated by: {report.generated_by}",
        f"- Source format: {report.context.source_format} ({report.context.total_lines:,} lines)",
        f"- Time range: {report.context.time_start} to {report.context.time_end}",
        "",
        "## Simple Summary (Non-Technical)",
        f"- **What happened:** {report.simple.what_happened}",
        f"- **Affected system:** {report.simple.affected_system}",
        f"- **Severity:** {report.simple.severity_summary}",
        f"- **What could happen next:** {report.simple.what_could_happen_next}",
        f"- **Investigation focus:** {report.simple.investigation_focus}",
        f"- **Recommended action:** {report.simple.recommended_action}",
        "",
        "## Technical Investigation",
        f"- **Incident summary:** {report.technical.incident_summary}",
        f"- **What happened:** {report.technical.what_happened}",
        f"- **Why it may have happened:** {report.technical.why_it_may_have_happened}",
        f"- **Risk & impact:** {report.technical.risk_and_impact}",
        f"- **Predictive insights:** {report.technical.predictive_insights}",
        "",
        "### Root Cause Hypotheses (Unconfirmed)",
    ]
    if report.technical.root_cause_hypotheses:
        for h in report.technical.root_cause_hypotheses:
            lines.append(f"- [{h.likelihood}] {h.hypothesis} (confirmed={h.confirmed}) — {h.uncertainty_note}")
    else:
        lines.append("- None generated.")
    lines += ["", "### Recommended Actions (Advisory Only)"]
    if report.technical.recommended_corrective_actions:
        for r in report.technical.recommended_corrective_actions:
            lines.append(f"- [{r.priority} | {r.category}] {r.action} — Rationale: {r.rationale}")
    else:
        lines.append("- No LLM-generated corrective actions available.")
    lines += ["", "### Missing Information & Limitations"]
    for m in report.technical.missing_information_and_limitations:
        lines.append(f"- {m}")
    return "\n".join(lines)


st.set_page_config(page_title="LogPulse — Log Analysis & Advisory Agent", layout="wide")
st.title("LogPulse — Log Analysis & Advisory Agent")
st.caption("Upload a log. Statistical detectors find unusual stretches; optional Correlation and Predictive services "
           "enrich the context; a local Ollama LLM builds an evidence-grounded advisory with citations.")

with st.sidebar:
    upload = st.file_uploader("Log file", type=None)
    sample = st.selectbox("...or try a sample", ["(none)", *SAMPLES])
    models = narrator.available()
    use_llm = st.toggle("Narrate with the local LLM", value=bool(models), disabled=not models,
                        help="Off = detector-grounded fallback summaries only")
    model = st.selectbox("Narrator model", models or ["(Ollama not available)"],
                         index=len(models) - 1 if models else 0,
                         help="Use llama3.2:3b. qwen2.5:7b is slower on CPU")
    if models:
        st.success("Ollama is running")
        if use_llm:
            warm(model)
    else:
        st.warning(narrator.OLLAMA_HELP)
    st.caption("Detectors: Milestone 2 method on the 2,000-line samples")

if upload is not None:
    name, text = upload.name, upload.getvalue().decode("utf-8", errors="replace")
elif sample != "(none)":
    name, text = SAMPLES[sample].name, SAMPLES[sample].read_text(encoding="utf-8", errors="replace")
else:
    st.info("Upload a log file or pick a sample in the sidebar.")
    reliability()
    st.stop()

try:
    with st.spinner("Parsing and running the detector (about 30 seconds for 2,000 lines)..."):
        result = analyse(text)
except ValueError as error:
    st.error(str(error))
    st.stop()
except Exception as error:                      # show a readable message instead of a traceback
    st.error(f"Could not analyse this file ({type(error).__name__}: {error}). Is it a plain text log?")
    st.stop()

text_hash = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]
active_model = model if (use_llm and models) else None
corr_client = advisory.CorrelationClient()
pred_client = advisory.PredictionClient()

with st.spinner("Building advisory report..."):
    report_dict = run_advisory(text_hash, result, active_model, corr_client.target_url, pred_client.target_url)
    report = advisory.AdvisoryReport.model_validate(report_dict)
ctx = report.context

info = result["info"]
st.subheader(f"1. Log Analysis: {name}")
c = st.columns(4)
c[0].metric("Format", info["format"])
c[1].metric("Lines", f"{info['lines']:,}")
c[2].metric("Templates", info["templates"])
c[3].metric("Anomalies", len(result["anomalies"]))
st.write(f"Time range: {info['time_start']} to {info['time_end']}")
st.info(f"Detector used: {result['model']}. Method evaluated on the 2,000-line samples only "
        "(numbers at the bottom of the page).")
st.dataframe(pd.DataFrame(info["components"], columns=["service / component", "lines"]), hide_index=True)
for note in result["notes"]:
    st.warning(note)

if result["timeline"]:
    st.markdown("**Anomaly score timeline**")
    t = pd.DataFrame(result["timeline"])
    line = alt.Chart(t).mark_line().encode(x=alt.X("line:Q", title="line number (time order)"),
                                           y=alt.Y("score:Q", title="score", scale=alt.Scale(zero=False)))
    dots = alt.Chart(t[t["flagged"]]).mark_circle(color="#c93c37", size=60).encode(x="line:Q", y="score:Q")
    rule = alt.Chart(pd.DataFrame({"y": [result["threshold"]]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
    st.altair_chart(alt.layer(line, dots, rule).properties(height=240), width="stretch")
    st.caption(f"One point per window of {result['window_lines']} lines. The opening lines are used to learn "
               "normal behaviour and are not scored.")

st.subheader(f"2. Incident Overview ({report.incident_id})")
s_cols = st.columns(3)
with s_cols[0]:
    status_badge("Analysis Agent", report.service_statuses["analysis_agent"])
with s_cols[1]:
    status_badge("Correlation Agent", report.service_statuses["correlation_agent"])
with s_cols[2]:
    status_badge("Predictive Agent", report.service_statuses["predictive_agent"])

if report.llm_used:
    st.caption(f"Advisory generated by **{report.generated_by}**.")
else:
    st.caption(f"Advisory mode: **{report.generated_by}** ({report.fallback_reason}).")

simple_tab, tech_tab = st.tabs(["Simple Explanation (Non-Technical)", "Technical Investigation (Engineers)"])
with simple_tab:
    st.markdown(f"**What happened:** {report.simple.what_happened}")
    st.markdown(f"**Affected system / components:** {report.simple.affected_system}")
    st.markdown(f"**Severity:** {report.simple.severity_summary}")
    st.markdown(f"**What could happen next:** {report.simple.what_could_happen_next}")
    st.markdown(f"**What the team should investigate:** {report.simple.investigation_focus}")
    st.markdown(f"**Recommended action:** {report.simple.recommended_action}")

with tech_tab:
    st.markdown(f"**Incident summary:** {report.technical.incident_summary}")
    st.text(report.technical.what_happened)
    st.markdown(f"**Why it may have happened:** {report.technical.why_it_may_have_happened}")
    st.markdown(f"**Risk and impact:** {report.technical.risk_and_impact}")
    with st.expander("Missing information & uncertainty"):
        for item in report.technical.missing_information_and_limitations:
            st.write(f"- {item}")

st.download_button(
    "Download Advisory Report (Markdown)",
    data=format_advisory_markdown(report),
    file_name=f"{report.incident_id}_advisory.md",
    mime="text/markdown",
)

st.subheader("3. Correlation Insights")
if report.correlation.available:
    if report.correlation.correlation_summary:
        st.write(report.correlation.correlation_summary)
    if report.correlation.affected_components or report.correlation.affected_entities:
        st.write(
            f"Affected components: {', '.join(report.correlation.affected_components) or '-'} | "
            f"Affected entities: {', '.join(report.correlation.affected_entities) or '-'}"
        )
    if report.correlation.correlated_events:
        st.dataframe(pd.DataFrame([e.model_dump() for e in report.correlation.correlated_events]), hide_index=True, width="stretch")
    else:
        st.info("Correlation Agent responded with no correlated events.")
else:
    st.info(
        f"Correlation insights could not be generated ({report.correlation.status_info.status.value}): "
        f"{report.correlation.status_info.message}"
    )

st.subheader("4. Predictive Insights")
if report.prediction.available:
    if report.prediction.incident_predicted is False:
        st.success("Predictive Agent responded: no upcoming incident is currently predicted.")
    elif report.prediction.incident_predicted is True:
        st.warning("Predictive Agent indicates a potential upcoming incident.")
    if report.prediction.summary:
        st.write(report.prediction.summary)
    if report.prediction.predictions:
        pred_df = pd.DataFrame([
            {
                "prediction_id": p.prediction_id,
                "target_event": p.target_event,
                "probability": p.probability,
                "confidence": p.confidence,
                "horizon": p.prediction_horizon,
                "risk_level": p.risk_level,
                "rationale": p.rationale,
            }
            for p in report.prediction.predictions
        ])
        st.dataframe(pred_df, hide_index=True, width="stretch")
        if pred_df["probability"].notna().any():
            st.altair_chart(
                alt.Chart(pred_df.dropna(subset=["probability"])).mark_bar().encode(
                    x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("target_event:N", sort="-x"),
                    tooltip=["prediction_id", "probability", "confidence", "horizon", "risk_level"],
                ).properties(height=180),
                width="stretch",
            )
else:
    st.info(
        f"Predictive insights could not be generated ({report.prediction.status_info.status.value}): "
        f"{report.prediction.status_info.message}"
    )

st.subheader("5. Root Cause Hypotheses")
if report.technical.root_cause_hypotheses:
    for idx, hyp in enumerate(report.technical.root_cause_hypotheses, 1):
        st.markdown(
            f"**H{idx} ({hyp.likelihood}, unconfirmed):** {hyp.hypothesis}  \n"
            f"_Supporting anomalies:_ {', '.join(hyp.supporting_anomaly_ids) or '-'} · "
            f"_Lines:_ {', '.join(f'L{n}' for n in hyp.supporting_lines) or '-'}  \n"
            f"_Uncertainty:_ {hyp.uncertainty_note}"
        )
else:
    st.write("No root cause hypotheses generated for this file.")

st.subheader("6. Recommended Actions (Advisory Only)")
st.caption("Recommendations are advisory only; the agent never executes commands or modifies infrastructure.")
if report.technical.recommended_investigation_steps:
    st.markdown("**Investigation steps:**")
    for step in report.technical.recommended_investigation_steps:
        st.write(f"- {step}")
if report.technical.recommended_corrective_actions:
    st.markdown("**LLM-generated corrective action recommendations:**")
    for rec in report.technical.recommended_corrective_actions:
        with st.expander(f"[{rec.priority.upper()} | {rec.category}] {rec.action}"):
            st.write(f"**Why recommended:** {rec.rationale}")
            st.write(f"**Supporting evidence:** {', '.join(rec.supporting_evidence) or '-'}")
            if rec.expected_outcome:
                st.write(f"**Expected outcome:** {rec.expected_outcome}")
            if rec.precautions:
                st.write(f"**Precautions:** {rec.precautions}")
elif not report.llm_used:
    st.info(f"LLM-synthesized corrective recommendations are unavailable ({report.fallback_reason}).")

st.subheader("7. Evidence and Investigation")
anomalies = result["anomalies"]
if anomalies:
    st.dataframe(pd.DataFrame([{
        "id": a["id"], "severity": a["severity"], "score": round(a["score"], 3), "first line": a["first_line"],
        "last line": a["last_line"], "errors": a["error_lines"], "start": a["ts_start"],
        "main reason": a["top_features"][0]["meaning"]} for a in anomalies]), hide_index=True, width="stretch")
    chosen = st.selectbox("Look at", [a["id"] for a in anomalies])
    detail(next(a for a in anomalies if a["id"] == chosen))
elif result["timeline"]:
    chosen = None
    st.success("The detector flagged nothing in this file.")
else:
    chosen = None

st.subheader("8. Advisory Chat")
chat_key = f"advisory-chat-{report.incident_id}-{text_hash}"
chat = st.session_state.setdefault(chat_key, [])
quick = st.columns(4)
question = None
if quick[0].button("What happened in this incident?"):
    question = "What happened in this incident?"
if quick[1].button(f"Why was {chosen} flagged?" if chosen else "Why was nothing flagged?"):
    question = f"Why was {chosen} flagged?" if chosen else "Why were no anomalies flagged in this log?"
if quick[2].button("What is the likely root cause?"):
    question = "What is the likely root cause and what evidence is still needed?"
if quick[3].button("Are there related events or predictions?"):
    question = "Are there any related correlated events or predicted failures?"
question = st.chat_input("Ask about this incident (e.g., What should I investigate first?)") or question
if question:
    history_payload = []
    for past_q, past_a in chat:
        history_payload.append({"role": "user", "content": past_q})
        history_payload.append({"role": "assistant", "content": past_a["text"]})
    if active_model:
        with st.spinner(f"{active_model} is writing (20 to 60 seconds on CPU)..."):
            answer = advisory.answer_advisory_question(ctx, question, active_model, history=history_payload)
    else:
        answer = advisory.answer_advisory_question(ctx, question, None, history=history_payload)
    chat.append((question, answer))
for q_item, a_item in reversed(chat):
    with st.chat_message("user"):
        st.text(q_item)
    with st.chat_message("assistant"):
        show_answer(a_item)
        cited_lines(result, a_item)

with st.expander("How reliable is the detector? (real evaluation numbers)"):
    reliability()
