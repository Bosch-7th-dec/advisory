"""Pydantic data models for the LogPulse Advisory Agent.

These schemas wrap the actual outputs of the existing Analysis Agent (`engine.analyse`)
and define clean, non-presumptuous contracts for the optional Correlation and
Predictive HTTP services, unified incident context, LLM advisory reports, and chat.
"""
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ServiceStatus(str, Enum):
    AVAILABLE = "available"
    NOT_CONFIGURED = "not_configured"
    UNAVAILABLE = "unavailable"
    INVALID_RESPONSE = "invalid_response"
    TIMEOUT = "timeout"


class ServiceStatusInfo(BaseModel):
    service_name: str
    status: ServiceStatus
    configured: bool = False
    endpoint: str | None = None
    message: str = ""


class EvidenceRef(BaseModel):
    anomaly_id: str
    event_id: str
    line_id: int
    timestamp: str = ""
    entity_id: str = ""
    level: str = ""
    novelty_status: str = ""
    raw_line: str = ""
    template: str = ""


class FeatureDriver(BaseModel):
    name: str
    meaning: str = ""
    value: float
    baseline_mean: float
    baseline_std: float = 0.0
    z: float
    shap: float | None = None
    share_of_total_abs_z: float | None = None


class BeforeEvent(BaseModel):
    event_id: str
    level: str
    count: int
    template: str = ""
    line_id: int
    raw_line: str = ""


class AnomalyItem(BaseModel):
    id: str
    severity: str
    score: float
    threshold: float
    first_line: int
    last_line: int
    ts_start: str
    ts_end: str
    error_lines: int
    warning_lines: int
    top_features: list[FeatureDriver] = Field(default_factory=list)
    z_breakdown: list[FeatureDriver] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    before_lines_looked_at: int = 0
    before_warn_error_lines: int = 0
    before_events: list[BeforeEvent] = Field(default_factory=list)
    summary: str = ""


class TimelinePoint(BaseModel):
    line: int
    score: float
    flagged: bool


class AnalysisFindings(BaseModel):
    format: str
    format_match: float
    lines: int
    lines_in_file: int
    unmatched_lines: int = 0
    timestamps_found: float
    time_start: str
    time_end: str
    templates: int
    levels: dict[str, int] = Field(default_factory=dict)
    components: list[tuple[str, int]] = Field(default_factory=list)
    model: str
    notes: list[str] = Field(default_factory=list)
    threshold: float | None = None
    window_lines: int | None = None
    flagged_windows: int = 0
    scored_windows: int = 0
    anomalies: list[AnomalyItem] = Field(default_factory=list)
    timeline: list[TimelinePoint] = Field(default_factory=list)


class CorrelatedEventRef(BaseModel):
    event_id: str = ""
    line_id: int | None = None
    timestamp: str = ""
    component: str = ""
    entity_id: str = ""
    relationship: str = ""
    description: str = ""
    raw_line: str = ""


class CorrelationResult(BaseModel):
    status_info: ServiceStatusInfo
    available: bool = False
    incident_group_id: str | None = None
    correlated_events: list[CorrelatedEventRef] = Field(default_factory=list)
    affected_components: list[str] = Field(default_factory=list)
    affected_entities: list[str] = Field(default_factory=list)
    correlation_summary: str | None = None
    raw_payload: dict[str, Any] | None = None


class PredictionItem(BaseModel):
    prediction_id: str = ""
    target_event: str = ""
    probability: float | None = None
    confidence: float | None = None
    prediction_horizon: str | None = None
    risk_level: str | None = None
    rationale: str | None = None
    raw_fields: dict[str, Any] = Field(default_factory=dict)


class PredictionResult(BaseModel):
    status_info: ServiceStatusInfo
    available: bool = False
    incident_predicted: bool | None = None
    predictions: list[PredictionItem] = Field(default_factory=list)
    summary: str | None = None
    raw_payload: dict[str, Any] | None = None


class IncidentContext(BaseModel):
    incident_id: str
    source_format: str
    time_start: str
    time_end: str
    total_lines: int
    anomaly_count: int
    highest_severity: str | None = None
    max_score: float | None = None
    analysis: AnalysisFindings
    correlation: CorrelationResult
    prediction: PredictionResult
    evidence_catalog: list[EvidenceRef] = Field(default_factory=list)
    allowed_anomaly_ids: list[str] = Field(default_factory=list)
    allowed_line_ids: list[int] = Field(default_factory=list)
    anomaly_line_map: dict[str, list[int]] = Field(default_factory=dict)
    missing_information: list[str] = Field(default_factory=list)
    service_statuses: dict[str, ServiceStatusInfo] = Field(default_factory=dict)


class RootCauseHypothesis(BaseModel):
    hypothesis: str
    likelihood: str = "uncertain"
    supporting_anomaly_ids: list[str] = Field(default_factory=list)
    supporting_lines: list[int] = Field(default_factory=list)
    confirmed: bool = False
    uncertainty_note: str = "Hypothesis inferred from observed evidence; not independently confirmed."


class RecommendationItem(BaseModel):
    category: str
    action: str
    rationale: str
    supporting_evidence: list[str] = Field(default_factory=list)
    priority: str = "medium"
    expected_outcome: str = ""
    precautions: str = ""


class SimpleAdvisoryView(BaseModel):
    what_happened: str
    affected_system: str
    severity_summary: str
    what_could_happen_next: str
    investigation_focus: str
    recommended_action: str


class TechnicalAdvisoryView(BaseModel):
    incident_summary: str
    what_happened: str
    why_it_may_have_happened: str
    root_cause_hypotheses: list[RootCauseHypothesis] = Field(default_factory=list)
    risk_and_impact: str
    predictive_insights: str
    recommended_investigation_steps: list[str] = Field(default_factory=list)
    recommended_corrective_actions: list[RecommendationItem] = Field(default_factory=list)
    missing_information_and_limitations: list[str] = Field(default_factory=list)


class AdvisoryReport(BaseModel):
    incident_id: str
    generated_by: str
    llm_used: bool = False
    llm_model: str | None = None
    fallback_reason: str = ""
    simple: SimpleAdvisoryView
    technical: TechnicalAdvisoryView
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    service_statuses: dict[str, ServiceStatusInfo] = Field(default_factory=dict)
    correlation: CorrelationResult
    prediction: PredictionResult
    context: IncidentContext


class ChatMessage(BaseModel):
    role: str
    content: str
    source: str = "template"
    reason: str = ""
    cited_ids: list[str] = Field(default_factory=list)
    cited_lines: list[int] = Field(default_factory=list)
    rejected_response: str | None = None
