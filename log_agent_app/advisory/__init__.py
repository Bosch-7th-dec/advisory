"""LogPulse Advisory Agent package extending log_agent_app."""
from .context_builder import build_incident_context
from .correlation_client import CorrelationClient
from .input_handler import parse_analysis_result
from .prediction_client import PredictionClient
from .reasoning import answer_advisory_question, generate_advisory, validate_citations
from .report_generator import build_advisory_report, run_advisory_pipeline
from .schemas import (
    AdvisoryReport,
    AnalysisFindings,
    ChatMessage,
    CorrelationResult,
    EvidenceRef,
    IncidentContext,
    PredictionResult,
    RecommendationItem,
    RootCauseHypothesis,
    ServiceStatus,
    ServiceStatusInfo,
)

__all__ = [
    "AdvisoryReport",
    "AnalysisFindings",
    "ChatMessage",
    "CorrelationClient",
    "CorrelationResult",
    "EvidenceRef",
    "IncidentContext",
    "PredictionClient",
    "PredictionResult",
    "RecommendationItem",
    "RootCauseHypothesis",
    "ServiceStatus",
    "ServiceStatusInfo",
    "answer_advisory_question",
    "build_advisory_report",
    "build_incident_context",
    "generate_advisory",
    "parse_analysis_result",
    "run_advisory_pipeline",
    "validate_citations",
]
