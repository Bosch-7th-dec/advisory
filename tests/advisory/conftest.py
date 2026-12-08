"""Shared synthetic test fixtures (clearly marked as test-only) and real sample helpers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = ROOT / "log_agent_app" / "demo_files"


def sample_raw_analysis(anomaly_count: int = 1) -> dict:
    """Synthetic Analysis Agent output matching `engine.analyse()` structure for isolated unit tests."""
    anomalies = []
    if anomaly_count >= 1:
        anomalies.append(
            {
                "id": "A1",
                "severity": "critical",
                "score": 0.93,
                "threshold": 0.87,
                "first_line": 100,
                "last_line": 109,
                "ts_start": "2026-01-01 00:01:00",
                "ts_end": "2026-01-01 00:01:09",
                "error_lines": 5,
                "warning_lines": 1,
                "top_features": [
                    {
                        "name": "a__error_rate",
                        "meaning": "share of ERROR/FATAL lines",
                        "value": 0.5,
                        "baseline_mean": 0.02,
                        "baseline_std": 0.05,
                        "z": 9.6,
                        "shap": 0.82,
                    }
                ],
                "z_breakdown": [
                    {
                        "name": "a__error_rate",
                        "meaning": "share of ERROR/FATAL lines",
                        "value": 0.5,
                        "baseline_mean": 0.02,
                        "baseline_std": 0.05,
                        "z": 9.6,
                        "share_of_total_abs_z": 0.65,
                    }
                ],
                "evidence": [
                    {
                        "event_id": "T12",
                        "template": "Test synthetic socket reset on <ip>",
                        "count_in_window": 4,
                        "level": "FATAL",
                        "status": "never seen before this window",
                        "examples": [
                            {
                                "line_id": 104,
                                "timestamp": "2026-01-01 00:01:04",
                                "entity_id": "node-1",
                                "raw_line": "TEST_FIXTURE FATAL socket reset on 10.0.0.1",
                            }
                        ],
                    }
                ],
                "before": {
                    "lines_looked_at": 100,
                    "warning_or_error_lines": 2,
                    "events": [
                        {
                            "event_id": "T5",
                            "level": "WARN",
                            "count": 2,
                            "template": "Test synthetic retry warning",
                            "line": 92,
                            "raw_line": "TEST_FIXTURE WARN retrying connection",
                        }
                    ],
                },
                "summary": "CRITICAL: lines 100-109 scored 0.93 (threshold 0.87). 5 ERROR/FATAL lines.",
            }
        )
    return {
        "info": {
            "format": "bgl",
            "format_match": 1.0,
            "lines": 800,
            "lines_in_file": 800,
            "unmatched_lines": 0,
            "timestamps_found": 1.0,
            "time_start": "2026-01-01 00:00:00",
            "time_end": "2026-01-01 00:13:19",
            "templates": 12,
            "levels": {"INFO": 780, "WARN": 10, "FATAL": 10},
            "components": [("KERNEL", 700), ("APP", 100)],
        },
        "model": "bgl ensemble (Isolation Forest + spike detector)",
        "notes": ["Synthetic test fixture for unit tests."],
        "anomalies": anomalies,
        "threshold": 0.87,
        "window_lines": 10,
        "flagged_windows": 1 if anomaly_count else 0,
        "scored_windows": 50,
        "timeline": [{"line": 109, "score": 0.93, "flagged": bool(anomaly_count)}],
    }
