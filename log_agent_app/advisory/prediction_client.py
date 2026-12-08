"""HTTP client interface for the separately developed Predictive Agent.

Endpoint URL, path, HTTP method, optional API key, and timeout are read from
environment variables. Clearly distinguishes unavailable predictions from an
available prediction indicating no incident is predicted.
"""
import os
from typing import Any, Callable

import requests

from .correlation_client import DEFAULT_TIMEOUT, _join_url
from .schemas import (
    AnalysisFindings,
    PredictionItem,
    PredictionResult,
    ServiceStatus,
    ServiceStatusInfo,
)


def _default_payload(analysis: AnalysisFindings) -> dict[str, Any]:
    return {
        "source_format": analysis.format,
        "time_start": analysis.time_start,
        "time_end": analysis.time_end,
        "lines": analysis.lines,
        "levels": analysis.levels,
        "anomalies": [
            {
                "id": a.id,
                "severity": a.severity,
                "score": a.score,
                "first_line": a.first_line,
                "last_line": a.last_line,
                "ts_start": a.ts_start,
                "ts_end": a.ts_end,
            }
            for a in analysis.anomalies
        ],
    }


def _to_prediction_item(item: dict[str, Any]) -> PredictionItem:
    prob = item.get("probability")
    conf = item.get("confidence")
    return PredictionItem(
        prediction_id=str(item.get("prediction_id", item.get("id", ""))),
        target_event=str(item.get("target_event", item.get("predicted_event", ""))),
        probability=float(prob) if prob is not None else None,
        confidence=float(conf) if conf is not None else None,
        prediction_horizon=(
            str(item["prediction_horizon"])
            if item.get("prediction_horizon") is not None
            else (str(item["horizon"]) if item.get("horizon") is not None else None)
        ),
        risk_level=str(item["risk_level"]) if item.get("risk_level") is not None else None,
        rationale=str(item["rationale"]) if item.get("rationale") is not None else None,
        raw_fields=dict(item),
    )


def _parse_prediction_payload(data: Any) -> tuple[bool, dict[str, Any]]:
    if not isinstance(data, dict):
        return False, {}
    recognized_keys = {
        "predictions",
        "incident_predicted",
        "summary",
        "prediction_id",
        "risk_level",
        "probability",
        "confidence",
        "prediction_horizon",
    }
    if not (recognized_keys & set(data.keys())):
        return False, {}

    if "incident_predicted" in data and not isinstance(data["incident_predicted"], bool):
        return False, {}

    raw_preds = data.get("predictions")
    if raw_preds is not None and not isinstance(raw_preds, list):
        return False, {}

    items: list[PredictionItem] = []
    if raw_preds is not None:
        for item in raw_preds:
            if not isinstance(item, dict):
                return False, {}
            items.append(_to_prediction_item(item))
    elif any(k in data for k in ("prediction_id", "probability", "confidence", "prediction_horizon", "risk_level")):
        items.append(_to_prediction_item(data))

    incident_predicted = data.get("incident_predicted")
    if incident_predicted is None and raw_preds is not None:
        incident_predicted = len(items) > 0

    return True, {
        "incident_predicted": incident_predicted,
        "predictions": items,
        "summary": str(data["summary"]) if data.get("summary") is not None else None,
        "raw_payload": data,
    }


class PredictionClient:
    """Configurable HTTP client for the external Predictive Agent."""

    def __init__(
        self,
        base_url: str | None = None,
        endpoint: str | None = None,
        method: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        response_adapter: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ):
        self.base_url = (base_url if base_url is not None else os.getenv("PREDICTION_API_URL", "")).strip()
        self.endpoint = (endpoint if endpoint is not None else os.getenv("PREDICTION_API_ENDPOINT", "")).strip()
        self.method = (method if method is not None else os.getenv("PREDICTION_API_METHOD", "POST")).strip().upper() or "POST"
        self.api_key = (api_key if api_key is not None else os.getenv("PREDICTION_API_KEY", "")).strip()
        if timeout is not None:
            self.timeout = float(timeout)
        else:
            raw_timeout = os.getenv("ADVISORY_API_TIMEOUT", str(DEFAULT_TIMEOUT)).strip()
            try:
                self.timeout = float(raw_timeout)
            except ValueError:
                self.timeout = DEFAULT_TIMEOUT
        self.response_adapter = response_adapter

    @property
    def target_url(self) -> str:
        if not self.base_url:
            return ""
        return _join_url(self.base_url, self.endpoint)

    def fetch(self, analysis: AnalysisFindings) -> PredictionResult:
        url = self.target_url
        if not url:
            return PredictionResult(
                status_info=ServiceStatusInfo(
                    service_name="predictive_agent",
                    status=ServiceStatus.NOT_CONFIGURED,
                    configured=False,
                    endpoint=None,
                    message="PREDICTION_API_URL is not configured.",
                ),
                available=False,
                incident_predicted=None,
            )

        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = _default_payload(analysis)
        try:
            kwargs: dict[str, Any] = {"headers": headers, "timeout": self.timeout}
            if self.method in ("POST", "PUT", "PATCH"):
                kwargs["json"] = payload
            resp = requests.request(self.method, url, **kwargs)
            resp.raise_for_status()
        except requests.Timeout:
            return PredictionResult(
                status_info=ServiceStatusInfo(
                    service_name="predictive_agent",
                    status=ServiceStatus.TIMEOUT,
                    configured=True,
                    endpoint=url,
                    message=f"Predictive API timed out after {self.timeout:.1f}s.",
                ),
                available=False,
                incident_predicted=None,
            )
        except requests.RequestException as exc:
            return PredictionResult(
                status_info=ServiceStatusInfo(
                    service_name="predictive_agent",
                    status=ServiceStatus.UNAVAILABLE,
                    configured=True,
                    endpoint=url,
                    message=f"Predictive API unreachable or returned HTTP error ({type(exc).__name__}).",
                ),
                available=False,
                incident_predicted=None,
            )

        try:
            raw_data = resp.json()
        except ValueError:
            return PredictionResult(
                status_info=ServiceStatusInfo(
                    service_name="predictive_agent",
                    status=ServiceStatus.INVALID_RESPONSE,
                    configured=True,
                    endpoint=url,
                    message="Predictive API returned non-JSON response.",
                ),
                available=False,
                incident_predicted=None,
            )

        if self.response_adapter is not None and isinstance(raw_data, dict):
            try:
                raw_data = self.response_adapter(raw_data)
            except Exception as exc:
                return PredictionResult(
                    status_info=ServiceStatusInfo(
                        service_name="predictive_agent",
                        status=ServiceStatus.INVALID_RESPONSE,
                        configured=True,
                        endpoint=url,
                        message=f"Predictive response adapter failed ({type(exc).__name__}).",
                    ),
                    available=False,
                    incident_predicted=None,
                )

        ok, parsed = _parse_prediction_payload(raw_data)
        if not ok:
            return PredictionResult(
                status_info=ServiceStatusInfo(
                    service_name="predictive_agent",
                    status=ServiceStatus.INVALID_RESPONSE,
                    configured=True,
                    endpoint=url,
                    message="Predictive API response did not match a valid prediction schema.",
                ),
                available=False,
                incident_predicted=None,
            )

        return PredictionResult(
            status_info=ServiceStatusInfo(
                service_name="predictive_agent",
                status=ServiceStatus.AVAILABLE,
                configured=True,
                endpoint=url,
                message="Prediction data retrieved.",
            ),
            available=True,
            **parsed,
        )
