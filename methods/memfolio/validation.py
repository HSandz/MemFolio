"""Validation and normalization for untrusted extraction/classifier JSON."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Set

ENUMS = {
    "polarity": {"positive", "negative", "uncertain"},
    "modality": {"asserted", "observed", "planned", "recommended", "hypothetical"},
    "persistence": {"state", "episode", "history"},
}
EVENT_TIME_PRECISIONS = {"exact", "bounded", "approximate", "unknown"}
NO_INFORMATION_VALUES = {"", "unknown", "unspecified", "not specified", "not provided", "n/a"}


def normalize_state_slot(value: Any) -> str:
    """Normalize a short, value-independent state dimension label."""
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").casefold()).strip("_")


def is_no_information_value(value: Any) -> bool:
    """Reject only explicit absence-of-information placeholders."""
    return re.sub(r"\s+", " ", str(value or "").strip().casefold()) in NO_INFORMATION_VALUES


def canonical_turn_id(value: Any, fallback_index: Any) -> str:
    """Return the single string representation used for turn provenance."""
    text = str(value).strip() if value is not None else ""
    return text or str(fallback_index)


_MODEL_TURN_REFERENCE_PATTERNS = (
    ("bracket_turn_id", re.compile(r"^\[\s*turn_id\s*=\s*([^\[\]]+?)\s*\]$")),
    ("assignment_turn_id", re.compile(r"^turn_id\s*=\s*(.+)$")),
    ("turn_prefix", re.compile(r"^turn_(.+)$")),
)


def resolve_model_turn_reference_with_form(value: Any, allowed_turn_ids: Iterable[Any]) -> tuple[Optional[str], Optional[str]]:
    """Resolve a model reference and report the deterministic wrapper form."""
    allowed = {canonical_turn_id(item, "") for item in allowed_turn_ids}
    text = canonical_turn_id(value, "")
    if text in allowed:
        return text, None
    candidates = []
    for form, pattern in _MODEL_TURN_REFERENCE_PATTERNS:
        match = pattern.fullmatch(text)
        if not match:
            continue
        candidate = canonical_turn_id(match.group(1), "")
        if candidate in allowed:
            candidates.append((candidate, form))
    distinct_candidates = {candidate for candidate, _ in candidates}
    if len(distinct_candidates) == 1:
        return candidates[0]
    return None, None


def resolve_model_turn_reference(value: Any, allowed_turn_ids: Iterable[Any]) -> Optional[str]:
    """Resolve an untrusted model reference to an existing visible turn ID."""
    return resolve_model_turn_reference_with_form(value, allowed_turn_ids)[0]


def enum(value: Any, field: str, default: str) -> str:
    normalized = str(value or default).strip().casefold()
    return normalized if normalized in ENUMS[field] else default


def safe_qualifiers(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return {str(key): item for key, item in value.items()}
    if isinstance(value, list):
        result: Dict[str, Any] = {}
        for item in value:
            if isinstance(item, dict) and "key" in item and "value" in item:
                result[str(item["key"])] = item["value"]
            else:
                return None
        return result
    if isinstance(value, str) and value.strip():
        return {"text": value.strip()}
    return None


def _normalized_semantic_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key).strip(): _normalized_semantic_value(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, list):
        return [_normalized_semantic_value(item) for item in value]
    return value.strip() if isinstance(value, str) else value


def claim_semantic_fingerprint(raw: Dict[str, Any]) -> str:
    """Return a stable identity for semantic claim fields, excluding provenance."""
    persistence = enum(raw.get("persistence"), "persistence", "state")
    payload = {
        "subject": str(raw.get("subject") or "").strip(),
        "subject_id": str(raw.get("subject_id") or "").strip(),
        "predicate": str(raw.get("predicate") or "").strip(),
        "value": str(raw.get("value") or "").strip(),
        "qualifiers": _normalized_semantic_value(safe_qualifiers(raw.get("qualifiers")) or {}),
        "polarity": enum(raw.get("polarity"), "polarity", "positive"),
        "modality": enum(raw.get("modality"), "modality", "asserted"),
        "persistence": persistence,
        "state_slot": normalize_state_slot(raw.get("state_slot")) if persistence == "state" else None,
        "valid_from": str(raw.get("valid_from")).strip() if isinstance(raw.get("valid_from"), str) else None,
        "valid_to": str(raw.get("valid_to")).strip() if isinstance(raw.get("valid_to"), str) else None,
        "valid_time_text": str(raw.get("valid_time_text")).strip() if isinstance(raw.get("valid_time_text"), str) else None,
        "event_time_start": str(raw.get("event_time_start")).strip() if isinstance(raw.get("event_time_start"), str) else None,
        "event_time_end": str(raw.get("event_time_end")).strip() if isinstance(raw.get("event_time_end"), str) else None,
        "event_time_precision": str(raw.get("event_time_precision") or "unknown").strip().casefold(),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def claim_repair_identity(raw: Dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    """Identify a validated claim using semantic fields and canonical evidence IDs."""
    return claim_semantic_fingerprint(raw), tuple(canonical_turn_id(item, "") for item in raw.get("source_turn_ids", []))


def _parse_iso_date(value: Any):
    """Parse only explicit ISO-like dates; prose temporal text remains opaque."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).date()
    except ValueError:
        return None


def normalize_ingress_temporal_bounds(
    raw: Dict[str, Any], recorded_at: Any, enabled: bool = True
) -> tuple[Dict[str, Any], Dict[str, int]]:
    """Conservatively remove impossible extractor-proposed claim bounds."""
    normalized = dict(raw)
    telemetry = {
        "temporal_ingress_guard_count": 0,
        "temporal_ingress_future_valid_from_cleared_count": 0,
        "temporal_ingress_state_valid_to_cleared_count": 0,
        "temporal_ingress_invalid_interval_count": 0,
    }
    if not enabled:
        normalized["valid_from"] = None
        normalized["valid_to"] = None
        return normalized, telemetry

    persistence = enum(raw.get("persistence"), "persistence", "state")
    modality = enum(raw.get("modality"), "modality", "asserted")
    valid_from = raw.get("valid_from") if isinstance(raw.get("valid_from"), str) else None
    valid_to = raw.get("valid_to") if isinstance(raw.get("valid_to"), str) else None
    start, end, recorded = _parse_iso_date(valid_from), _parse_iso_date(valid_to), _parse_iso_date(recorded_at)

    # Count a concrete reversed proposal even when a more specific rule below
    # clears one of its bounds first.
    reversed_interval = start is not None and end is not None and start > end
    if reversed_interval:
        telemetry["temporal_ingress_invalid_interval_count"] += 1

    if persistence == "state" and valid_to is not None:
        valid_to = None
        telemetry["temporal_ingress_state_valid_to_cleared_count"] += 1

    if persistence == "state" and modality in {"asserted", "observed"} and start is not None and recorded is not None and start > recorded:
        valid_from = None
        telemetry["temporal_ingress_future_valid_from_cleared_count"] += 1

    if persistence == "history" and modality in {"asserted", "observed"} and recorded is not None:
        if start is not None and start > recorded:
            valid_from = None
        if end is not None and end > recorded:
            valid_to = None

    if reversed_interval and persistence != "state":
        valid_from = None
        valid_to = None

    if valid_from != raw.get("valid_from") or valid_to != raw.get("valid_to"):
        telemetry["temporal_ingress_guard_count"] += 1
    normalized["valid_from"] = valid_from
    normalized["valid_to"] = valid_to
    return normalized, telemetry


def normalize_event_time_annotation(raw: Dict[str, Any]) -> tuple[Dict[str, Any], bool]:
    """Keep semantic claims when their optional normalized event annotation is bad."""
    result = dict(raw)
    start = result.get("event_time_start")
    end = result.get("event_time_end")
    precision = str(result.get("event_time_precision") or "unknown").strip().casefold()
    start_date, end_date = _parse_iso_date(start), _parse_iso_date(end)
    valid = precision in EVENT_TIME_PRECISIONS
    valid = valid and ((start is None and end is None) or (start_date is not None and end_date is not None))
    valid = valid and not (start_date is not None and end_date is not None and start_date > end_date)
    valid = valid and not (precision == "exact" and start_date is not None and start_date != end_date)
    if not valid:
        result.update({"event_time_start": None, "event_time_end": None, "event_time_precision": "unknown"})
        return result, True
    if start_date is None:
        result.update({"event_time_start": None, "event_time_end": None, "event_time_precision": "unknown"})
    else:
        result.update({"event_time_start": start_date.isoformat(), "event_time_end": end_date.isoformat(), "event_time_precision": precision})
    return result, False


def validated_claim(raw: Any, source_turn_ids: Iterable[Any], allowed_turn_ids: Set[Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    predicate = raw.get("predicate")
    value = raw.get("value")
    if not isinstance(predicate, str) or not predicate.strip() or not isinstance(value, str) or not value.strip():
        return None
    qualifiers = safe_qualifiers(raw.get("qualifiers"))
    if qualifiers is None:
        return None
    supplied = raw.get("source_turn_ids")
    if not isinstance(supplied, list) or not supplied:
        return None
    # JSON producers may emit numeric IDs while the normalized episode uses
    # strings.  Validate and persist one canonical representation.
    supplied = [canonical_turn_id(item, "") for item in supplied]
    allowed = {canonical_turn_id(item, "") for item in allowed_turn_ids}
    if allowed and any(item not in allowed for item in supplied):
        return None
    # Extractor confidence is retained for snapshot compatibility only. MemFolio
    # does not use it for semantic decisions, so store one neutral sentinel.
    confidence = 0.5
    normalized_event, _ = normalize_event_time_annotation(raw)
    return {
        **raw,
        "subject": str(raw.get("subject") or ""),
        "subject_id": str(raw.get("subject_id") or "").strip(),
        "predicate": predicate.strip(),
        "value": value.strip(),
        "qualifiers": qualifiers,
        "polarity": enum(raw.get("polarity"), "polarity", "positive"),
        "modality": enum(raw.get("modality"), "modality", "asserted"),
        "persistence": enum(raw.get("persistence"), "persistence", "state"),
        "state_slot": normalize_state_slot(raw.get("state_slot"))
        if enum(raw.get("persistence"), "persistence", "state") == "state"
        else None,
        "source_turn_ids": supplied,
        "confidence": confidence,
        "valid_from": raw.get("valid_from") if isinstance(raw.get("valid_from"), str) else None,
        "valid_to": raw.get("valid_to") if isinstance(raw.get("valid_to"), str) else None,
        "valid_time_text": raw.get("valid_time_text") if isinstance(raw.get("valid_time_text"), str) else None,
        "event_time_start": normalized_event["event_time_start"],
        "event_time_end": normalized_event["event_time_end"],
        "event_time_precision": normalized_event["event_time_precision"],
    }


_META_MARKERS = (
    "request for concise",
    "single-sentence state",
    "asked for summary",
    "question only",
    "not an observation",
    "formatting request",
)


def is_meta_claim(raw: Dict[str, Any]) -> bool:
    """Reject a small set of unambiguous conversation-act pseudo-memories."""
    text = " ".join(str(raw.get(key) or "") for key in ("subject", "predicate", "value")).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return any(marker in text for marker in _META_MARKERS)
