"""Test 4: Context building across combinations of services and datasets."""
from log_agent_app.advisory import (
    CorrelationResult,
    PredictionResult,
    ServiceStatus,
    ServiceStatusInfo,
    build_incident_context,
    parse_analysis_result,
)
from log_agent_app.advisory.schemas import CorrelatedEventRef, PredictionItem

from .conftest import sample_raw_analysis


def test_context_analysis_only():
    ctx = build_incident_context(parse_analysis_result(sample_raw_analysis()))
    assert ctx.anomaly_count == 1
    assert ctx.highest_severity == "critical"
    assert ctx.allowed_anomaly_ids == ["A1"]
    assert 104 in ctx.allowed_line_ids
    assert 92 in ctx.allowed_line_ids
    assert ctx.correlation.available is False
    assert ctx.prediction.available is False
    assert any("correlation" in m.lower() for m in ctx.missing_information)
    assert any("prediction" in m.lower() for m in ctx.missing_information)


def test_context_with_correlation_and_prediction():
    analysis = parse_analysis_result(sample_raw_analysis())
    corr = CorrelationResult(
        status_info=ServiceStatusInfo(
            service_name="correlation_agent",
            status=ServiceStatus.AVAILABLE,
            configured=True,
            message="OK",
        ),
        available=True,
        incident_group_id="CORR-1",
        correlated_events=[CorrelatedEventRef(event_id="T99", line_id=150, component="APP")],
    )
    pred = PredictionResult(
        status_info=ServiceStatusInfo(
            service_name="predictive_agent",
            status=ServiceStatus.AVAILABLE,
            configured=True,
            message="OK",
        ),
        available=True,
        incident_predicted=True,
        predictions=[PredictionItem(prediction_id="P1", target_event="outage", probability=0.65)],
    )

    ctx_corr = build_incident_context(analysis, correlation=corr)
    assert ctx_corr.correlation.available is True
    assert ctx_corr.prediction.available is False
    assert 150 in ctx_corr.allowed_line_ids

    ctx_pred = build_incident_context(analysis, prediction=pred)
    assert ctx_pred.correlation.available is False
    assert ctx_pred.prediction.available is True

    ctx_both = build_incident_context(analysis, correlation=corr, prediction=pred)
    assert ctx_both.correlation.available is True
    assert ctx_both.prediction.available is True
    assert not any("unavailable" in m.lower() for m in ctx_both.missing_information)


def test_context_separates_different_datasets():
    bgl_raw = sample_raw_analysis()
    hdfs_raw = sample_raw_analysis()
    hdfs_raw["info"]["format"] = "hdfs"
    ctx_bgl = build_incident_context(parse_analysis_result(bgl_raw))
    ctx_hdfs = build_incident_context(parse_analysis_result(hdfs_raw))
    assert ctx_bgl.incident_id != ctx_hdfs.incident_id
    assert ctx_bgl.source_format == "bgl"
    assert ctx_hdfs.source_format == "hdfs"


def test_context_handles_low_timestamps_and_no_anomalies():
    raw = sample_raw_analysis(anomaly_count=0)
    raw["info"]["timestamps_found"] = 0.2
    raw["model"] = "none"
    ctx = build_incident_context(parse_analysis_result(raw))
    assert ctx.anomaly_count == 0
    assert ctx.highest_severity is None
    assert any("timestamp" in m.lower() for m in ctx.missing_information)
    assert any("600 lines" in m.lower() for m in ctx.missing_information)
