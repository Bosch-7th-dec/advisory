"""Input validation and normalization for Analysis Agent outputs (`engine.analyse`)."""
from typing import Any

from .schemas import (
    AnalysisFindings,
    AnomalyItem,
    BeforeEvent,
    EvidenceRef,
    FeatureDriver,
    TimelinePoint,
)


def _to_feature(raw: dict[str, Any]) -> FeatureDriver:
    return FeatureDriver(
        name=str(raw.get("name", "")),
        meaning=str(raw.get("meaning", raw.get("name", ""))),
        value=float(raw.get("value", 0.0)),
        baseline_mean=float(raw.get("baseline_mean", 0.0)),
        baseline_std=float(raw.get("baseline_std", 0.0)),
        z=float(raw.get("z", 0.0)),
        shap=float(raw["shap"]) if raw.get("shap") is not None else None,
        share_of_total_abs_z=(
            float(raw["share_of_total_abs_z"])
            if raw.get("share_of_total_abs_z") is not None
            else None
        ),
    )


def _to_evidence(anomaly_id: str, raw_group: dict[str, Any]) -> list[EvidenceRef]:
    event_id = str(raw_group.get("event_id", ""))
    template = str(raw_group.get("template", ""))
    level = str(raw_group.get("level", ""))
    novelty = str(raw_group.get("status", ""))
    refs: list[EvidenceRef] = []
    for ex in raw_group.get("examples") or []:
        if not isinstance(ex, dict) or ex.get("line_id") is None:
            continue
        refs.append(
            EvidenceRef(
                anomaly_id=anomaly_id,
                event_id=event_id,
                line_id=int(ex["line_id"]),
                timestamp=str(ex.get("timestamp", "")),
                entity_id=str(ex.get("entity_id", "")),
                level=level,
                novelty_status=novelty,
                raw_line=str(ex.get("raw_line", "")),
                template=template,
            )
        )
    return refs


def parse_analysis_result(raw: dict[str, Any]) -> AnalysisFindings:
    """Validate and convert `engine.analyse(text)` output into `AnalysisFindings`.

    Preserves all original anomaly IDs, scores, timestamps, feature drivers,
    evidence line references, and preceding-event summaries without inventing
    missing fields.
    """
    if not isinstance(raw, dict):
        raise ValueError("Analysis result must be a dictionary.")
    info = raw.get("info")
    if not isinstance(info, dict):
        raise ValueError("Analysis result is missing required 'info' dictionary.")

    required_info = ("format", "lines", "lines_in_file", "time_start", "time_end", "templates")
    for key in required_info:
        if key not in info:
            raise ValueError(f"Analysis 'info' is missing required key: {key!r}")

    anomalies: list[AnomalyItem] = []
    for item in raw.get("anomalies") or []:
        if not isinstance(item, dict):
            raise ValueError("Each anomaly entry must be a dictionary.")
        aid = str(item["id"])
        evidence_refs: list[EvidenceRef] = []
        for grp in item.get("evidence") or []:
            if isinstance(grp, dict):
                evidence_refs.extend(_to_evidence(aid, grp))

        before = item.get("before") or {}
        before_events = [
            BeforeEvent(
                event_id=str(ev.get("event_id", "")),
                level=str(ev.get("level", "")),
                count=int(ev.get("count", 0)),
                template=str(ev.get("template", "")),
                line_id=int(ev["line"]),
                raw_line=str(ev.get("raw_line", "")),
            )
            for ev in (before.get("events") or [])
            if isinstance(ev, dict) and ev.get("line") is not None
        ]

        anomalies.append(
            AnomalyItem(
                id=aid,
                severity=str(item["severity"]),
                score=float(item["score"]),
                threshold=float(item["threshold"]),
                first_line=int(item["first_line"]),
                last_line=int(item["last_line"]),
                ts_start=str(item["ts_start"]),
                ts_end=str(item["ts_end"]),
                error_lines=int(item.get("error_lines", 0)),
                warning_lines=int(item.get("warning_lines", 0)),
                top_features=[_to_feature(f) for f in (item.get("top_features") or []) if isinstance(f, dict)],
                z_breakdown=[_to_feature(f) for f in (item.get("z_breakdown") or []) if isinstance(f, dict)],
                evidence=evidence_refs,
                before_lines_looked_at=int(before.get("lines_looked_at", 0)),
                before_warn_error_lines=int(before.get("warning_or_error_lines", 0)),
                before_events=before_events,
                summary=str(item.get("summary", "")),
            )
        )

    timeline = [
        TimelinePoint(
            line=int(pt["line"]),
            score=float(pt["score"]),
            flagged=bool(pt["flagged"]),
        )
        for pt in (raw.get("timeline") or [])
        if isinstance(pt, dict)
    ]

    components = [
        (str(k), int(v))
        for k, v in (info.get("components") or [])
    ]

    return AnalysisFindings(
        format=str(info["format"]),
        format_match=float(info.get("format_match", 0.0)),
        lines=int(info["lines"]),
        lines_in_file=int(info["lines_in_file"]),
        unmatched_lines=int(info.get("unmatched_lines", 0)),
        timestamps_found=float(info.get("timestamps_found", 0.0)),
        time_start=str(info["time_start"]),
        time_end=str(info["time_end"]),
        templates=int(info["templates"]),
        levels={str(k): int(v) for k, v in (info.get("levels") or {}).items()},
        components=components,
        model=str(raw.get("model", "unknown")),
        notes=[str(n) for n in (raw.get("notes") or [])],
        threshold=float(raw["threshold"]) if raw.get("threshold") is not None else None,
        window_lines=int(raw["window_lines"]) if raw.get("window_lines") is not None else None,
        flagged_windows=int(raw.get("flagged_windows", 0)),
        scored_windows=int(raw.get("scored_windows", 0)),
        anomalies=anomalies,
        timeline=timeline,
    )
