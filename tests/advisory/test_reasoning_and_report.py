"""Tests 5, 6 & 7: Ollama reasoning reuse, advisory report generation, and multi-turn chat."""
import json
from unittest.mock import patch

import requests

from log_agent_app import narrator
from log_agent_app.advisory import (
    answer_advisory_question,
    build_incident_context,
    generate_advisory,
    parse_analysis_result,
    run_advisory_pipeline,
)

from .conftest import sample_raw_analysis


def _ctx(anomaly_count: int = 1):
    return build_incident_context(parse_analysis_result(sample_raw_analysis(anomaly_count)))


def _valid_llm_advisory_json():
    return json.dumps(
        {
            "simple": {
                "what_happened": "Unusual socket reset errors were flagged in A1 around line 104.",
                "affected_system": "KERNEL and APP",
                "severity_summary": "Critical severity in A1.",
                "what_could_happen_next": "Unknown because Predictive Agent is not configured.",
                "investigation_focus": "Inspect A1 at L104 first.",
                "recommended_action": "Verify socket connectivity for node-1 mentioned in [A1 L104].",
            },
            "technical": {
                "incident_summary": "Anomaly A1 flagged with score 0.93 [A1 L104].",
                "what_happened": "Error rate rose to 0.5 in A1 (lines 100-109) with FATAL event at L104.",
                "why_it_may_have_happened": "Socket reset events may reflect network interruption; correlation data unavailable.",
                "root_cause_hypotheses": [
                    {
                        "hypothesis": "Network interruption affecting node-1 socket.",
                        "likelihood": "medium",
                        "supporting_anomaly_ids": ["A1"],
                        "supporting_lines": [104],
                        "confirmed": True,  # must be coerced to False by validator
                        "uncertainty_note": "No network telemetry available.",
                    }
                ],
                "risk_and_impact": "5 error/fatal lines observed in A1.",
                "predictive_insights": "Predictive Agent is not configured.",
                "recommended_investigation_steps": ["Review raw line L104 and prior warning at L92 in A1."],
                "recommended_corrective_actions": [
                    {
                        "category": "Further investigation",
                        "action": "Check network interface and peer health for node-1.",
                        "rationale": "FATAL socket reset occurred at [A1 L104].",
                        "supporting_evidence": ["A1 L104"],
                        "priority": "high",
                        "expected_outcome": "Confirm whether packet loss or peer crash triggered reset.",
                        "precautions": "Read-only diagnostics first.",
                    }
                ],
                "missing_information_and_limitations": ["Correlation and Predictive services not configured."],
            },
        }
    )


def test_advisory_reuses_narrator_and_enforces_unconfirmed_hypotheses():
    ctx = _ctx()
    with patch.object(narrator, "chat_completion", return_value=_valid_llm_advisory_json()) as mock_chat:
        out = generate_advisory(ctx, model="llama3.2:3b")
    mock_chat.assert_called_once()
    assert out["llm_used"] is True
    assert out["technical"].root_cause_hypotheses[0].confirmed is False
    assert out["technical"].recommended_corrective_actions[0].category == "Further investigation"


def test_advisory_rejects_hallucinated_citations_and_falls_back():
    ctx = _ctx()
    hallucinated = _valid_llm_advisory_json().replace("L104", "L999999")
    with patch.object(narrator, "chat_completion", return_value=hallucinated):
        out = generate_advisory(ctx, model="llama3.2:3b")
    assert out["llm_used"] is False
    assert "rejected" in out["fallback_reason"].lower()
    assert out["rejected"] is not None
    # Fallback never fabricates corrective actions or predictions
    assert out["technical"].recommended_corrective_actions == []


def test_advisory_handles_ollama_unavailable():
    ctx = _ctx()
    with patch.object(narrator, "chat_completion", side_effect=requests.ConnectionError("down")):
        out = generate_advisory(ctx, model="llama3.2:3b")
    assert out["llm_used"] is False
    assert "unavailable" in out["fallback_reason"].lower()


def test_end_to_end_report_without_external_services(monkeypatch):
    monkeypatch.delenv("CORRELATION_API_URL", raising=False)
    monkeypatch.delenv("PREDICTION_API_URL", raising=False)
    report = run_advisory_pipeline(sample_raw_analysis(), model=None)
    assert report.llm_used is False
    assert report.correlation.available is False
    assert report.prediction.available is False
    assert any(ref.line_id == 104 for ref in report.evidence_refs)
    assert "not_configured" in report.simple.what_could_happen_next


def test_interactive_chat_history_grounding_and_isolation():
    ctx_a = _ctx()
    history = [
        {"role": "user", "content": "What happened?"},
        {"role": "assistant", "content": "A1 had a fatal socket error [A1 L104]."},
    ]
    with patch.object(narrator, "chat_completion", return_value="Inspect node-1 next [A1 L104].") as mock_chat:
        reply = answer_advisory_question(ctx_a, "What should I check next?", "llama3.2:3b", history=history)
    assert reply["source"] == "llama3.2:3b"
    assert "A1" in reply["ids"]
    assert 104 in reply["lines"]
    sent_messages = mock_chat.call_args[0][0]
    assert any(m["content"] == "What happened?" for m in sent_messages)

    # Unsupported line citation rejected
    with patch.object(narrator, "chat_completion", return_value="Check [A1 L77777]."):
        bad_reply = answer_advisory_question(ctx_a, "Why?", "llama3.2:3b")
    assert bad_reply["source"] == "template"
    assert "rejected" in bad_reply["reason"].lower()

    # Different file produces different incident_id so sessions stay isolated
    other_raw = sample_raw_analysis()
    other_raw["info"]["format"] = "hdfs"
    ctx_b = build_incident_context(parse_analysis_result(other_raw))
    assert ctx_a.incident_id != ctx_b.incident_id
