"""Assemble dual-audience (non-technical + technical) AdvisoryReport objects."""
from .context_builder import build_incident_context
from .correlation_client import CorrelationClient
from .input_handler import parse_analysis_result
from .prediction_client import PredictionClient
from .reasoning import generate_advisory
from .schemas import AdvisoryReport, IncidentContext


def build_advisory_report(ctx: IncidentContext, reasoning_output: dict) -> AdvisoryReport:
    llm_used = bool(reasoning_output.get("llm_used"))
    llm_model = reasoning_output.get("llm_model")
    generated_by = f"Ollama ({llm_model})" if llm_used and llm_model else "Detector-grounded template fallback"

    return AdvisoryReport(
        incident_id=ctx.incident_id,
        generated_by=generated_by,
        llm_used=llm_used,
        llm_model=llm_model,
        fallback_reason=str(reasoning_output.get("fallback_reason", "")),
        simple=reasoning_output["simple"],
        technical=reasoning_output["technical"],
        evidence_refs=list(ctx.evidence_catalog),
        service_statuses=dict(ctx.service_statuses),
        correlation=ctx.correlation,
        prediction=ctx.prediction,
        context=ctx,
    )


def run_advisory_pipeline(
    raw_analysis: dict,
    model: str | None = None,
    correlation_client: CorrelationClient | None = None,
    prediction_client: PredictionClient | None = None,
    timeout: int = 240,
) -> AdvisoryReport:
    """End-to-end Advisory pipeline from raw `engine.analyse` dict to `AdvisoryReport`."""
    analysis = parse_analysis_result(raw_analysis)
    corr_client = correlation_client or CorrelationClient()
    pred_client = prediction_client or PredictionClient()

    correlation = corr_client.fetch(analysis)
    prediction = pred_client.fetch(analysis)
    ctx = build_incident_context(analysis, correlation=correlation, prediction=prediction)
    reasoning_out = generate_advisory(ctx, model=model, timeout=timeout)
    return build_advisory_report(ctx, reasoning_out)
