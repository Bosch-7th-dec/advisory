"""HTTP client interface for the separately developed Correlation Agent.

Endpoint URL, path, HTTP method, optional API key, and timeout are read from
environment variables. Nothing is hardcoded or fabricated when unconfigured or
unavailable.
"""
import os
from typing import Any, Callable

import requests

from .schemas import (
    AnalysisFindings,
    CorrelatedEventRef,
    CorrelationResult,
    ServiceStatus,
    ServiceStatusInfo,
)

DEFAULT_TIMEOUT = 5.0


def _join_url(base_url: str, endpoint: str) -> str:
    base = base_url.strip().rstrip("/")
    ep = endpoint.strip()
    if not ep:
        return base
    if ep.startswith(("http://", "https://")):
        return ep
    return f"{base}/{ep.lstrip('/')}"


def _default_payload(analysis: AnalysisFindings) -> dict[str, Any]:
    return {
        "source_format": analysis.format,
        "time_start": analysis.time_start,
        "time_end": analysis.time_end,
        "lines": analysis.lines,
        "anomalies": [
            {
                "id": a.id,
                "severity": a.severity,
                "score": a.score,
                "first_line": a.first_line,
                "last_line": a.last_line,
                "ts_start": a.ts_start,
                "ts_end": a.ts_end,
                "entities": sorted({e.entity_id for e in a.evidence if e.entity_id}),
                "evidence_lines": [e.line_id for e in a.evidence],
            }
            for a in analysis.anomalies
        ],
    }


def _parse_correlation_payload(data: Any) -> tuple[bool, dict[str, Any]]:
    if not isinstance(data, dict):
        return False, {}
    recognized_keys = {
        "correlated_events",
        "correlations",
        "incident_group_id",
        "correlation_summary",
        "affected_components",
        "affected_entities",
    }
    if not (recognized_keys & set(data.keys())):
        return False, {}

    raw_events = data.get("correlated_events")
    if raw_events is None:
        raw_events = data.get("correlations")
    if raw_events is not None and not isinstance(raw_events, list):
        return False, {}

    events: list[CorrelatedEventRef] = []
    for item in raw_events or []:
        if not isinstance(item, dict):
            return False, {}
        line_val = item.get("line_id", item.get("line"))
        events.append(
            CorrelatedEventRef(
                event_id=str(item.get("event_id", "")),
                line_id=int(line_val) if line_val is not None else None,
                timestamp=str(item.get("timestamp", "")),
                component=str(item.get("component", "")),
                entity_id=str(item.get("entity_id", "")),
                relationship=str(item.get("relationship", "")),
                description=str(item.get("description", "")),
                raw_line=str(item.get("raw_line", "")),
            )
        )

    comp = data.get("affected_components") or []
    ent = data.get("affected_entities") or []
    if not isinstance(comp, list) or not isinstance(ent, list):
        return False, {}

    return True, {
        "incident_group_id": (
            str(data["incident_group_id"]) if data.get("incident_group_id") is not None else None
        ),
        "correlated_events": events,
        "affected_components": [str(x) for x in comp],
        "affected_entities": [str(x) for x in ent],
        "correlation_summary": (
            str(data["correlation_summary"]) if data.get("correlation_summary") is not None else None
        ),
        "raw_payload": data,
    }


class CorrelationClient:
    """Configurable HTTP client for the external Correlation Agent."""

    def __init__(
        self,
        base_url: str | None = None,
        endpoint: str | None = None,
        method: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        response_adapter: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ):
        self.base_url = (base_url if base_url is not None else os.getenv("CORRELATION_API_URL", "")).strip()
        self.endpoint = (endpoint if endpoint is not None else os.getenv("CORRELATION_API_ENDPOINT", "")).strip()
        self.method = (method if method is not None else os.getenv("CORRELATION_API_METHOD", "POST")).strip().upper() or "POST"
        self.api_key = (api_key if api_key is not None else os.getenv("CORRELATION_API_KEY", "")).strip()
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

    def fetch(self, analysis: AnalysisFindings) -> CorrelationResult:
        url = self.target_url
        if not url:
            return CorrelationResult(
                status_info=ServiceStatusInfo(
                    service_name="correlation_agent",
                    status=ServiceStatus.NOT_CONFIGURED,
                    configured=False,
                    endpoint=None,
                    message="CORRELATION_API_URL is not configured.",
                ),
                available=False,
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
            return CorrelationResult(
                status_info=ServiceStatusInfo(
                    service_name="correlation_agent",
                    status=ServiceStatus.TIMEOUT,
                    configured=True,
                    endpoint=url,
                    message=f"Correlation API timed out after {self.timeout:.1f}s.",
                ),
                available=False,
            )
        except requests.RequestException as exc:
            return CorrelationResult(
                status_info=ServiceStatusInfo(
                    service_name="correlation_agent",
                    status=ServiceStatus.UNAVAILABLE,
                    configured=True,
                    endpoint=url,
                    message=f"Correlation API unreachable or returned HTTP error ({type(exc).__name__}).",
                ),
                available=False,
            )

        try:
            raw_data = resp.json()
        except ValueError:
            return CorrelationResult(
                status_info=ServiceStatusInfo(
                    service_name="correlation_agent",
                    status=ServiceStatus.INVALID_RESPONSE,
                    configured=True,
                    endpoint=url,
                    message="Correlation API returned non-JSON response.",
                ),
                available=False,
            )

        if self.response_adapter is not None and isinstance(raw_data, dict):
            try:
                raw_data = self.response_adapter(raw_data)
            except Exception as exc:
                return CorrelationResult(
                    status_info=ServiceStatusInfo(
                        service_name="correlation_agent",
                        status=ServiceStatus.INVALID_RESPONSE,
                        configured=True,
                        endpoint=url,
                        message=f"Correlation response adapter failed ({type(exc).__name__}).",
                    ),
                    available=False,
                )

        ok, parsed = _parse_correlation_payload(raw_data)
        if not ok:
            return CorrelationResult(
                status_info=ServiceStatusInfo(
                    service_name="correlation_agent",
                    status=ServiceStatus.INVALID_RESPONSE,
                    configured=True,
                    endpoint=url,
                    message="Correlation API response did not match a valid correlation schema.",
                ),
                available=False,
            )

        return CorrelationResult(
            status_info=ServiceStatusInfo(
                service_name="correlation_agent",
                status=ServiceStatus.AVAILABLE,
                configured=True,
                endpoint=url,
                message="Correlation data retrieved.",
            ),
            available=True,
            **parsed,
        )
