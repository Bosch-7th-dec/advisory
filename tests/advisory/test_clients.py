"""Tests 2 & 3: Correlation and Predictive HTTP clients under controlled responses and errors."""
from unittest.mock import MagicMock, patch

import requests

from log_agent_app.advisory import (
    CorrelationClient,
    PredictionClient,
    ServiceStatus,
    parse_analysis_result,
)

from .conftest import sample_raw_analysis


def _analysis():
    return parse_analysis_result(sample_raw_analysis())


def test_correlation_client_not_configured(monkeypatch):
    monkeypatch.delenv("CORRELATION_API_URL", raising=False)
    monkeypatch.delenv("CORRELATION_API_ENDPOINT", raising=False)
    res = CorrelationClient().fetch(_analysis())
    assert res.available is False
    assert res.status_info.status == ServiceStatus.NOT_CONFIGURED
    assert res.correlated_events == []


def test_correlation_client_available_controlled_response():
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "incident_group_id": "CORR-TEST-1",
        "affected_components": ["KERNEL", "APP"],
        "affected_entities": ["node-1"],
        "correlation_summary": "Synthetic test correlation across KERNEL and APP.",
        "correlated_events": [
            {
                "event_id": "T12",
                "line_id": 104,
                "timestamp": "2026-01-01 00:01:04",
                "component": "KERNEL",
                "entity_id": "node-1",
                "relationship": "preceded_by",
                "description": "Synthetic correlated test event",
            }
        ],
    }
    client = CorrelationClient(base_url="http://localhost:9999", endpoint="/correlate")
    with patch("requests.request", return_value=mock_resp) as req_mock:
        res = client.fetch(_analysis())
    req_mock.assert_called_once()
    assert res.available is True
    assert res.status_info.status == ServiceStatus.AVAILABLE
    assert res.incident_group_id == "CORR-TEST-1"
    assert len(res.correlated_events) == 1
    assert res.correlated_events[0].line_id == 104


def test_correlation_client_error_states():
    client = CorrelationClient(base_url="http://localhost:9999/correlate", timeout=1.0)

    with patch("requests.request", side_effect=requests.Timeout("timed out")):
        res = client.fetch(_analysis())
    assert res.available is False
    assert res.status_info.status == ServiceStatus.TIMEOUT

    with patch("requests.request", side_effect=requests.ConnectionError("refused")):
        res = client.fetch(_analysis())
    assert res.available is False
    assert res.status_info.status == ServiceStatus.UNAVAILABLE

    bad_json = MagicMock()
    bad_json.raise_for_status.return_value = None
    bad_json.json.side_effect = ValueError("not json")
    with patch("requests.request", return_value=bad_json):
        res = client.fetch(_analysis())
    assert res.available is False
    assert res.status_info.status == ServiceStatus.INVALID_RESPONSE

    bad_schema = MagicMock()
    bad_schema.raise_for_status.return_value = None
    bad_schema.json.return_value = {"unexpected_key": 123}
    with patch("requests.request", return_value=bad_schema):
        res = client.fetch(_analysis())
    assert res.available is False
    assert res.status_info.status == ServiceStatus.INVALID_RESPONSE


def test_prediction_client_not_configured(monkeypatch):
    monkeypatch.delenv("PREDICTION_API_URL", raising=False)
    monkeypatch.delenv("PREDICTION_API_ENDPOINT", raising=False)
    res = PredictionClient().fetch(_analysis())
    assert res.available is False
    assert res.incident_predicted is None
    assert res.status_info.status == ServiceStatus.NOT_CONFIGURED


def test_prediction_client_available_with_and_without_incident():
    client = PredictionClient(base_url="http://localhost:9998", endpoint="/predict")

    pos_resp = MagicMock()
    pos_resp.raise_for_status.return_value = None
    pos_resp.json.return_value = {
        "incident_predicted": True,
        "summary": "Synthetic test prediction.",
        "predictions": [
            {
                "prediction_id": "PRED-TEST-1",
                "target_event": "node_disconnect",
                "probability": 0.78,
                "confidence": 0.85,
                "prediction_horizon": "15m",
                "risk_level": "high",
                "rationale": "Synthetic fixture rationale",
            }
        ],
    }
    with patch("requests.request", return_value=pos_resp):
        res = client.fetch(_analysis())
    assert res.available is True
    assert res.incident_predicted is True
    assert res.predictions[0].probability == 0.78
    assert res.predictions[0].confidence == 0.85
    assert res.predictions[0].prediction_horizon == "15m"

    # Explicitly distinguish "no incident predicted" from "unavailable"
    neg_resp = MagicMock()
    neg_resp.raise_for_status.return_value = None
    neg_resp.json.return_value = {"incident_predicted": False, "predictions": [], "summary": "No incident expected."}
    with patch("requests.request", return_value=neg_resp):
        res_neg = client.fetch(_analysis())
    assert res_neg.available is True
    assert res_neg.incident_predicted is False
    assert res_neg.status_info.status == ServiceStatus.AVAILABLE


def test_prediction_client_error_states():
    client = PredictionClient(base_url="http://localhost:9998/predict", timeout=1.0)

    with patch("requests.request", side_effect=requests.Timeout()):
        assert client.fetch(_analysis()).status_info.status == ServiceStatus.TIMEOUT

    with patch("requests.request", side_effect=requests.ConnectionError()):
        assert client.fetch(_analysis()).status_info.status == ServiceStatus.UNAVAILABLE

    bad_schema = MagicMock()
    bad_schema.raise_for_status.return_value = None
    bad_schema.json.return_value = {"incident_predicted": "not-a-bool"}
    with patch("requests.request", return_value=bad_schema):
        res = client.fetch(_analysis())
    assert res.available is False
    assert res.status_info.status == ServiceStatus.INVALID_RESPONSE
