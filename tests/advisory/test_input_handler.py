"""Test 1: Existing Analysis Agent compatibility and input validation."""
import pytest

from log_agent_app import engine
from log_agent_app.advisory import parse_analysis_result

from .conftest import DEMO_DIR, sample_raw_analysis


def test_parse_real_bgl_analysis_preserves_evidence():
    text = (DEMO_DIR / "bgl_2k_sample.log").read_text(encoding="utf-8")
    raw = engine.analyse(text)
    findings = parse_analysis_result(raw)

    assert findings.format == "bgl"
    assert findings.lines == 2000
    assert len(findings.anomalies) == len(raw["anomalies"]) > 0
    for orig, parsed in zip(raw["anomalies"], findings.anomalies):
        assert parsed.id == orig["id"]
        assert parsed.first_line == orig["first_line"]
        assert parsed.last_line == orig["last_line"]
        expected_lines = [
            ex["line_id"]
            for grp in orig["evidence"]
            for ex in grp["examples"]
        ]
        assert [ref.line_id for ref in parsed.evidence] == expected_lines


def test_parse_short_log_without_anomalies():
    short_text = "\n".join(
        (DEMO_DIR / "bgl_2k_sample.log").read_text(encoding="utf-8").splitlines()[:50]
    )
    raw = engine.analyse(short_text)
    assert raw["model"] == "none"
    findings = parse_analysis_result(raw)
    assert findings.model == "none"
    assert findings.threshold is None
    assert findings.anomalies == []


def test_parse_invalid_input_raises():
    with pytest.raises(ValueError):
        parse_analysis_result("not a dict")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        parse_analysis_result({"anomalies": []})
    bad = sample_raw_analysis()
    del bad["info"]["format"]
    with pytest.raises(ValueError):
        parse_analysis_result(bad)
