"""Build a unified, evidence-preserving IncidentContext from available agent outputs."""
import hashlib

from .schemas import (
    AnalysisFindings,
    CorrelationResult,
    EvidenceRef,
    IncidentContext,
    PredictionResult,
    ServiceStatus,
    ServiceStatusInfo,
)

SEVERITY_RANK = {"medium": 0, "high": 1, "critical": 2}


def _default_correlation() -> CorrelationResult:
    return CorrelationResult(
        status_info=ServiceStatusInfo(
            service_name="correlation_agent",
            status=ServiceStatus.NOT_CONFIGURED,
            configured=False,
            message="Correlation Agent was not queried or is not configured.",
        ),
        available=False,
    )


def _default_prediction() -> PredictionResult:
    return PredictionResult(
        status_info=ServiceStatusInfo(
            service_name="predictive_agent",
            status=ServiceStatus.NOT_CONFIGURED,
            configured=False,
            message="Predictive Agent was not queried or is not configured.",
        ),
        available=False,
        incident_predicted=None,
    )


def _incident_id(analysis: AnalysisFindings) -> str:
    sig_parts = [
        analysis.format,
        analysis.time_start,
        analysis.time_end,
        str(analysis.lines),
        ",".join(f"{a.id}:{a.first_line}-{a.last_line}:{a.score:.4f}" for a in analysis.anomalies),
    ]
    digest = hashlib.sha256("|".join(sig_parts).encode("utf-8")).hexdigest()[:8].upper()
    return f"INC-{analysis.format.upper()}-{digest}"


def build_incident_context(
    analysis: AnalysisFindings,
    correlation: CorrelationResult | None = None,
    prediction: PredictionResult | None = None,
) -> IncidentContext:
    """Combine Analysis, Correlation, and Prediction outputs into one IncidentContext."""
    corr = correlation or _default_correlation()
    pred = prediction or _default_prediction()

    evidence_catalog: list[EvidenceRef] = []
    allowed_ids: list[str] = []
    allowed_lines: set[int] = set()
    anomaly_line_map: dict[str, list[int]] = {}

    for anomaly in analysis.anomalies:
        allowed_ids.append(anomaly.id)
        lines_for_anomaly: set[int] = {anomaly.first_line, anomaly.last_line}
        for ref in anomaly.evidence:
            evidence_catalog.append(ref)
            lines_for_anomaly.add(ref.line_id)
        for bev in anomaly.before_events:
            lines_for_anomaly.add(bev.line_id)
        allowed_lines.update(lines_for_anomaly)
        anomaly_line_map[anomaly.id] = sorted(lines_for_anomaly)

    if corr.available:
        for ce in corr.correlated_events:
            if ce.line_id is not None:
                allowed_lines.add(ce.line_id)

    highest_severity = None
    max_score = None
    if analysis.anomalies:
        highest_severity = max(
            (a.severity for a in analysis.anomalies),
            key=lambda s: SEVERITY_RANK.get(s, -1),
        )
        max_score = max(a.score for a in analysis.anomalies)

    missing_info: list[str] = []
    if analysis.model == "none":
        missing_info.append("File had fewer than 600 lines; anomaly scoring was not run.")
    if analysis.timestamps_found < 0.9:
        missing_info.append(
            f"Only {analysis.timestamps_found:.0%} of lines had readable timestamps; timing features may be unreliable."
        )
    missing_info.append(
        "Uploaded log files have no ground-truth labels; anomaly thresholds use unsupervised quantiles rather than verified failure labels."
    )
    if not corr.available:
        missing_info.append(
            f"Cross-component event correlation unavailable ({corr.status_info.status.value}): {corr.status_info.message}"
        )
    if not pred.available:
        missing_info.append(
            f"Future failure prediction unavailable ({pred.status_info.status.value}): {pred.status_info.message}"
        )

    statuses = {
        "analysis_agent": ServiceStatusInfo(
            service_name="analysis_agent",
            status=ServiceStatus.AVAILABLE,
            configured=True,
            message=f"Active ({analysis.model}).",
        ),
        "correlation_agent": corr.status_info,
        "predictive_agent": pred.status_info,
    }

    return IncidentContext(
        incident_id=_incident_id(analysis),
        source_format=analysis.format,
        time_start=analysis.time_start,
        time_end=analysis.time_end,
        total_lines=analysis.lines,
        anomaly_count=len(analysis.anomalies),
        highest_severity=highest_severity,
        max_score=max_score,
        analysis=analysis,
        correlation=corr,
        prediction=pred,
        evidence_catalog=evidence_catalog,
        allowed_anomaly_ids=allowed_ids,
        allowed_line_ids=sorted(allowed_lines),
        anomaly_line_map=anomaly_line_map,
        missing_information=missing_info,
        service_statuses=statuses,
    )
