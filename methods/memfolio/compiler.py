"""Conservative state compiler for extracted conversational claims."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from datetime import date, datetime
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .embeddings import cosine
from .prompts import STRUCTURED_OUTPUT_REPAIR_SYSTEM_PROMPT, UPDATE_SYSTEM_PROMPT
from .schemas import Claim, EvidenceRef, StateOperation
from .store import MemFolioStore
from .validation import normalize_state_slot
from utils.llm_client import OpenAIClient, format_messages, get_usage_tracker


OPERATIONS = {"NEW", "DUPLICATE", "CORROBORATE", "REFINE", "SUPERSEDE", "CONFLICT", "EPISODIC"}
CLASSIFIER_OPERATIONS = OPERATIONS - {"EPISODIC"}
NON_OBSERVATION_MODALITIES = {"planned", "recommended", "hypothetical"}
SAME_EPISODE_RELATIONS = {"restatement", "correction", "state_change", "refinement", "contradiction", "none"}
STATE_VALUE_RELATIONS = {"equivalent", "refinement", "changed", "contradictory", "uncertain"}
RELATION_OPERATIONS = {
    "equivalent": {"DUPLICATE", "CORROBORATE"},
    "refinement": {"REFINE"},
    "changed": {"SUPERSEDE"},
    "contradictory": {"CONFLICT"},
    "uncertain": {"NEW"},
}
SIMILARITY_HISTOGRAM_BINS = (
    "<0.45", "0.45-0.50", "0.50-0.55", "0.55-0.60", "0.60-0.65",
    "0.65-0.70", "0.70-0.75", "0.75-0.80", "0.80-0.85",
    "0.85-0.90", "0.90-0.95", ">=0.95",
)
MARGIN_HISTOGRAM_BINS = (
    "<0.00", "0.00-0.02", "0.02-0.05", "0.05-0.10", "0.10-0.15",
    "0.15-0.20", "0.20-0.30", ">=0.30", "null",
)
LEXICAL_OVERLAP_HISTOGRAM_BINS = (
    "0", "(0,0.25)", "[0.25,0.50)", "[0.50,0.75)",
    "[0.75,1.00)", "1.00", "null",
)
CANDIDATE_GATE_SAMPLE_LIMIT = 100
CLASSIFIER_PAYLOAD_CANDIDATES = 5
CLASSIFIER_PAYLOAD_SIZE_SECTIONS = (
    "system_prompt_chars", "new_claim_chars", "candidate_1_chars",
    "candidate_2_chars", "candidate_3_chars", "candidate_4_chars",
    "candidate_5_chars", "candidate_claims_total_chars",
    "same_session_source_turn_chars", "serialized_user_payload_chars",
)
_STATE_VALUE_RELATION_LABELS = (
    "equivalent", "refinement", "changed", "contradictory", "uncertain", "null",
)
_CANDIDATE_OUTCOME_OPERATIONS = (
    "NEW", "DUPLICATE", "CORROBORATE", "REFINE", "SUPERSEDE", "CONFLICT",
)
_CANDIDATE_DECISION_CLASSES = (
    "direct_new", "obvious_different_dimension_new", "other_classified_new",
    "reconciliation",
)


def similarity_histogram_bin(similarity: float) -> str:
    """Return the deterministic half-open histogram bin for a raw similarity."""
    value = float(similarity)
    if value < 0.45:
        return "<0.45"
    lower = 0.45
    for upper in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        if value < upper:
            return f"{lower:.2f}-{upper:.2f}"
        lower = upper
    return ">=0.95"


def margin_histogram_bin(margin: Optional[float]) -> str:
    """Return a deterministic half-open bin for a raw similarity difference."""
    if margin is None:
        return "null"
    value = float(margin)
    if value < 0.0:
        return "<0.00"
    for lower, upper in (
        (0.00, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.15),
        (0.15, 0.20), (0.20, 0.30),
    ):
        if value < upper:
            return f"{lower:.2f}-{upper:.2f}"
    return ">=0.30"


def lexical_overlap_histogram_bin(value: Optional[float]) -> str:
    """Return a deterministic bin for a Jaccard or containment ratio."""
    if value is None:
        return "null"
    numeric = float(value)
    if numeric == 0.0:
        return "0"
    if numeric < 0.25:
        return "(0,0.25)"
    if numeric < 0.50:
        return "[0.25,0.50)"
    if numeric < 0.75:
        return "[0.50,0.75)"
    if numeric < 1.0:
        return "[0.75,1.00)"
    return "1.00"


def normalized_state_slot_tokens(state_slot: Optional[str]) -> frozenset[str]:
    """Return unique alphanumeric tokens from a normalized state slot."""
    normalized = normalize_state_slot(state_slot or "")
    return frozenset(re.findall(r"[^\W_]+", normalized.casefold(), flags=re.UNICODE))


def state_slot_overlap_features(
    incoming_state_slot: Optional[str], candidate_state_slot: Optional[str],
) -> Dict[str, Any]:
    """Compute generic lexical overlap features for two normalized state slots."""
    incoming_tokens = normalized_state_slot_tokens(incoming_state_slot)
    candidate_tokens = normalized_state_slot_tokens(candidate_state_slot)
    shared_count = len(incoming_tokens.intersection(candidate_tokens))
    union_count = len(incoming_tokens.union(candidate_tokens))
    smaller_count = min(len(incoming_tokens), len(candidate_tokens))
    return {
        "slot_shared_token_count": shared_count,
        "slot_token_jaccard": (
            shared_count / union_count if union_count else None
        ),
        "slot_token_containment": (
            shared_count / smaller_count if smaller_count else None
        ),
    }


def empty_classifier_payload_size_telemetry() -> Dict[str, Any]:
    """Create bounded aggregate character-count telemetry for classifier payloads."""
    return {
        "schema_version": 1,
        "projection": None,
        "measurement": "serialized character counts; payload text is not retained",
        "section_definitions": {
            "new_claim_chars": "JSON characters of the claim object only",
            "candidate_n_chars": "JSON characters of one candidate object, including claim, scores, and same-session turn evidence",
            "candidate_claims_total_chars": "sum of JSON characters of candidate claim objects only",
            "same_session_source_turn_chars": "JSON characters of flattened source-turn evidence objects only",
            "serialized_user_payload_chars": "length of the exact serialized JSON user payload sent to the classifier",
        },
        "sections": {
            name: {"count": 0, "sum": 0, "mean": 0.0, "min": None, "max": None}
            for name in CLASSIFIER_PAYLOAD_SIZE_SECTIONS
        },
    }


def record_classifier_payload_sizes(
    telemetry: Dict[str, Any], values: Dict[str, int], *, projection: str,
) -> None:
    """Add one request's local character counts to section aggregates."""
    telemetry["projection"] = projection
    for name in CLASSIFIER_PAYLOAD_SIZE_SECTIONS:
        value = max(0, int(values.get(name, 0)))
        section = telemetry["sections"][name]
        section["count"] += 1
        section["sum"] += value
        section["mean"] = section["sum"] / section["count"]
        section["min"] = value if section["min"] is None else min(section["min"], value)
        section["max"] = value if section["max"] is None else max(section["max"], value)


def merge_classifier_payload_size_telemetry(
    target: Dict[str, Any], source: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge character-count aggregates without retaining request payloads."""
    if not isinstance(source, dict) or not isinstance(source.get("sections"), dict):
        return target
    if not isinstance(target.get("sections"), dict):
        target.clear()
        target.update(empty_classifier_payload_size_telemetry())
    source_projection = source.get("projection")
    if target.get("projection") in {None, source_projection}:
        target["projection"] = source_projection
    else:
        target["projection"] = "mixed"
    for name in CLASSIFIER_PAYLOAD_SIZE_SECTIONS:
        left = target["sections"][name]
        right = source["sections"].get(name, {})
        count = int(left.get("count", 0)) + int(right.get("count", 0))
        total = int(left.get("sum", 0)) + int(right.get("sum", 0))
        mins = [value for value in (left.get("min"), right.get("min")) if value is not None]
        maxs = [value for value in (left.get("max"), right.get("max")) if value is not None]
        left.update({
            "count": count,
            "sum": total,
            "mean": total / count if count else 0.0,
            "min": min(mins) if mins else None,
            "max": max(maxs) if maxs else None,
        })
    return target


def _empty_feature_bucket() -> Dict[str, Any]:
    return {
        "count": 0,
        "classifier_called_count": 0,
        "non_classifier_count": 0,
        "candidate_no_match_count": 0,
        "candidate_count_total": 0,
        "eligible_candidate_count_total": 0,
        "selected_candidate_count_total": 0,
        "exact_slot_match_count": 0,
        "exact_slot_nonmatch_count": 0,
        "same_state_dimension_true": 0,
        "same_state_dimension_false": 0,
        "same_state_dimension_null": 0,
        "state_value_relation_counts": {label: 0 for label in _STATE_VALUE_RELATION_LABELS},
        "eligible_candidate_count_histogram": {},
        "selected_candidate_count_histogram": {},
        "final_operation_counts": {},
        "decision_class_counts": {},
        "top_candidate_slot_similarity_histogram": {
            **{label: 0 for label in SIMILARITY_HISTOGRAM_BINS}, "null": 0,
        },
        "top_candidate_full_claim_similarity_histogram": {
            **{label: 0 for label in SIMILARITY_HISTOGRAM_BINS}, "null": 0,
        },
        "second_candidate_slot_similarity_histogram": {
            **{label: 0 for label in SIMILARITY_HISTOGRAM_BINS}, "null": 0,
        },
        "slot_similarity_margin_histogram": {
            label: 0 for label in MARGIN_HISTOGRAM_BINS
        },
        "slot_shared_token_count_histogram": {"null": 0},
        "slot_token_jaccard_histogram": {
            label: 0 for label in LEXICAL_OVERLAP_HISTOGRAM_BINS
        },
        "slot_token_containment_histogram": {
            label: 0 for label in LEXICAL_OVERLAP_HISTOGRAM_BINS
        },
    }


def _empty_operation_telemetry() -> Dict[str, Any]:
    bucket = _empty_feature_bucket()
    bucket.update({
        "top_slot_similarity_count": 0,
        "top_full_claim_similarity_count": 0,
        "matched_candidate_rank_counts": {"null": 0},
        "top_slot_similarity_histogram": {label: 0 for label in SIMILARITY_HISTOGRAM_BINS},
        "top_full_claim_similarity_histogram": {label: 0 for label in SIMILARITY_HISTOGRAM_BINS},
    })
    return bucket


def empty_candidate_gate_telemetry() -> Dict[str, Any]:
    """Create the JSON-ready v2 aggregate for candidate decision traces."""
    return {
        "schema_version": 2,
        "feature_coverage_complete": True,
        "matched_candidate_rank_coverage_complete": True,
        "legacy_v1_aggregates": [],
        "similarity_histogram_bins": list(SIMILARITY_HISTOGRAM_BINS),
        "similarity_histogram_boundary_rule": "lower-inclusive, upper-exclusive; final bin is >=0.95",
        "margin_histogram_bins": list(MARGIN_HISTOGRAM_BINS),
        "margin_histogram_boundary_rule": "lower-inclusive, upper-exclusive; negative values use <0.00; null is separate",
        "lexical_overlap_histogram_bins": list(LEXICAL_OVERLAP_HISTOGRAM_BINS),
        "lexical_overlap_histogram_boundary_rule": "zero is separate; remaining intervals are lower-inclusive and upper-exclusive; 1.00 and null are separate",
        "v1_field_semantics": {
            "top_slot_similarity": "maximum slot similarity among all eligible candidates",
            "top_full_claim_similarity": "full-claim similarity of the first candidate after the existing deterministic sort",
        },
        "matched_candidate_rank_definition": (
            "one-based rank in the exact truncated candidate order sent to the classifier; "
            "null for NEW, direct outcomes, or matches normalized away"
        ),
        "sample_policy": "first 100 decisions in deterministic processing order; diagnostic only and not representative for gate selection",
        "query_count": 0,
        "classifier_call_count": 0,
        "non_classifier_count": 0,
        "no_candidate_count": 0,
        "decision_class_counts": {label: 0 for label in _CANDIDATE_DECISION_CLASSES},
        "direct_new_count": 0,
        "obvious_different_dimension_new_count": 0,
        "other_classified_new_count": 0,
        "reconciliation_count": 0,
        "by_classifier_called": {"true": 0, "false": 0},
        "by_exact_slot_match_present": {"true": 0, "false": 0},
        "by_same_state_dimension": {"true": 0, "false": 0, "null": 0},
        "by_state_value_relation": {label: 0 for label in _STATE_VALUE_RELATION_LABELS},
        "matched_candidate_rank_counts": {"null": 0},
        "by_operation": {
            operation: _empty_operation_telemetry()
            for operation in _CANDIDATE_OUTCOME_OPERATIONS
        },
        "by_decision_class": {
            decision_class: _empty_feature_bucket()
            for decision_class in _CANDIDATE_DECISION_CLASSES
        },
        "joint_histograms": {
            name: {decision_class: {} for decision_class in _CANDIDATE_DECISION_CLASSES}
            for name in ("slot_x_full", "slot_x_margin", "slot_x_jaccard")
        },
        "feature_cells": [],
        "samples": [],
    }


def _decision_class(trace: Dict[str, Any]) -> str:
    operation = str(trace["final_operation"])
    classifier_called = bool(trace["classifier_called"])
    if not classifier_called and operation == "NEW":
        return "direct_new"
    if (
        classifier_called
        and operation == "NEW"
        and trace.get("same_state_dimension") is False
        and trace.get("state_value_relation") == "uncertain"
    ):
        return "obvious_different_dimension_new"
    if classifier_called and operation == "NEW":
        return "other_classified_new"
    return "reconciliation"


def _similarity_bin_or_null(value: Optional[float]) -> str:
    return similarity_histogram_bin(value) if value is not None else "null"


def _increment_feature_bucket(
    bucket: Dict[str, Any],
    trace: Dict[str, Any],
    decision_class: str,
    *,
    include_v1_histograms: bool,
) -> None:
    operation = str(trace["final_operation"])
    classifier_called = bool(trace["classifier_called"])
    exact_slot_match = bool(trace["exact_slot_match_present"])
    candidate_no_match = bool(trace["candidate_no_match"])
    eligible_count = int(trace["eligible_candidate_count"])
    selected_count = int(trace["selected_candidate_count"])
    same_dimension = trace.get("same_state_dimension")
    same_dimension_key = "null" if same_dimension is None else str(bool(same_dimension)).lower()
    relation = trace.get("state_value_relation")
    relation_key = relation if relation in _STATE_VALUE_RELATION_LABELS[:-1] else "null"

    bucket["count"] += 1
    bucket["classifier_called_count"] += int(classifier_called)
    bucket["non_classifier_count"] += int(not classifier_called)
    bucket["candidate_no_match_count"] += int(candidate_no_match)
    bucket["candidate_count_total"] += eligible_count
    bucket["eligible_candidate_count_total"] += eligible_count
    bucket["selected_candidate_count_total"] += selected_count
    bucket["exact_slot_match_count"] += int(exact_slot_match)
    bucket["exact_slot_nonmatch_count"] += int(not exact_slot_match)
    bucket[f"same_state_dimension_{same_dimension_key}"] += 1
    bucket["state_value_relation_counts"][relation_key] += 1
    bucket["eligible_candidate_count_histogram"][str(eligible_count)] = (
        bucket["eligible_candidate_count_histogram"].get(str(eligible_count), 0) + 1
    )
    bucket["selected_candidate_count_histogram"][str(selected_count)] = (
        bucket["selected_candidate_count_histogram"].get(str(selected_count), 0) + 1
    )
    bucket["final_operation_counts"][operation] = (
        bucket["final_operation_counts"].get(operation, 0) + 1
    )
    bucket["decision_class_counts"][decision_class] = (
        bucket["decision_class_counts"].get(decision_class, 0) + 1
    )

    candidate_slot = trace.get("top_candidate_slot_similarity")
    candidate_full = trace.get("top_candidate_full_claim_similarity")
    second_slot = trace.get("second_candidate_slot_similarity")
    margin = trace.get("slot_similarity_margin")
    shared_count = trace.get("slot_shared_token_count")
    jaccard = trace.get("slot_token_jaccard")
    containment = trace.get("slot_token_containment")
    bucket["top_candidate_slot_similarity_histogram"][_similarity_bin_or_null(candidate_slot)] += 1
    bucket["top_candidate_full_claim_similarity_histogram"][_similarity_bin_or_null(candidate_full)] += 1
    bucket["second_candidate_slot_similarity_histogram"][_similarity_bin_or_null(second_slot)] += 1
    bucket["slot_similarity_margin_histogram"][margin_histogram_bin(margin)] += 1
    shared_key = "null" if shared_count is None else str(int(shared_count))
    bucket["slot_shared_token_count_histogram"][shared_key] = (
        bucket["slot_shared_token_count_histogram"].get(shared_key, 0) + 1
    )
    bucket["slot_token_jaccard_histogram"][lexical_overlap_histogram_bin(jaccard)] += 1
    bucket["slot_token_containment_histogram"][lexical_overlap_histogram_bin(containment)] += 1

    if include_v1_histograms:
        slot_similarity = trace.get("top_slot_similarity")
        if slot_similarity is not None:
            histogram_bin = similarity_histogram_bin(slot_similarity)
            bucket["top_slot_similarity_count"] += 1
            bucket["top_slot_similarity_histogram"][histogram_bin] += 1
        full_similarity = trace.get("top_full_claim_similarity")
        if full_similarity is not None:
            histogram_bin = similarity_histogram_bin(full_similarity)
            bucket["top_full_claim_similarity_count"] += 1
            bucket["top_full_claim_similarity_histogram"][histogram_bin] += 1


def _feature_cell_signature(cell: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        str(cell["decision_class"]),
        bool(cell["exact_slot_match_present"]),
        str(cell["slot_similarity_bin"]),
        str(cell["full_similarity_bin"]),
        str(cell["margin_bin"]),
        str(cell["jaccard_bin"]),
        str(cell["containment_bin"]),
    )


def _add_feature_cell(telemetry: Dict[str, Any], cell: Dict[str, Any]) -> None:
    signature = _feature_cell_signature(cell)
    for existing in telemetry["feature_cells"]:
        if _feature_cell_signature(existing) == signature:
            existing.pop("eligible_candidate_count", None)
            existing["count"] += int(cell.get("count", 1))
            break
    else:
        telemetry["feature_cells"].append({
            key: cell[key]
            for key in (
                "decision_class", "exact_slot_match_present", "slot_similarity_bin",
                "full_similarity_bin", "margin_bin", "jaccard_bin",
                "containment_bin",
            )
        } | {"count": int(cell.get("count", 1))})
    telemetry["feature_cells"].sort(key=_feature_cell_signature)


def record_candidate_gate_decision(
    telemetry: Dict[str, Any], trace: Dict[str, Any],
) -> None:
    """Add one finalized, compact candidate-query outcome to its aggregate."""
    if telemetry.get("schema_version") != 2:
        raise ValueError("candidate decisions can only be recorded into telemetry schema v2")
    operation = str(trace["final_operation"])
    classifier_called = bool(trace["classifier_called"])
    exact_slot_match = bool(trace["exact_slot_match_present"])
    candidate_no_match = bool(trace["candidate_no_match"])
    same_dimension = trace.get("same_state_dimension")
    same_dimension_key = "null" if same_dimension is None else str(bool(same_dimension)).lower()
    relation = trace.get("state_value_relation")
    relation_key = relation if relation in _STATE_VALUE_RELATION_LABELS[:-1] else "null"
    decision_class = _decision_class(trace)

    telemetry["query_count"] += 1
    telemetry["classifier_call_count"] += int(classifier_called)
    telemetry["non_classifier_count"] += int(not classifier_called)
    telemetry["no_candidate_count"] += int(candidate_no_match)
    telemetry["decision_class_counts"][decision_class] += 1
    telemetry[f"{decision_class}_count"] += 1
    telemetry["by_classifier_called"][str(classifier_called).lower()] += 1
    telemetry["by_exact_slot_match_present"][str(exact_slot_match).lower()] += 1
    telemetry["by_same_state_dimension"][same_dimension_key] += 1
    telemetry["by_state_value_relation"][relation_key] += 1
    rank = trace.get("matched_candidate_rank")
    rank_key = str(int(rank)) if rank is not None else "null"
    telemetry["matched_candidate_rank_counts"][rank_key] = (
        telemetry["matched_candidate_rank_counts"].get(rank_key, 0) + 1
    )

    bucket = telemetry["by_operation"].setdefault(operation, _empty_operation_telemetry())
    bucket["matched_candidate_rank_counts"].setdefault(rank_key, 0)
    bucket["matched_candidate_rank_counts"][rank_key] += 1
    _increment_feature_bucket(bucket, trace, decision_class, include_v1_histograms=True)
    decision_bucket = telemetry["by_decision_class"][decision_class]
    _increment_feature_bucket(
        decision_bucket, trace, decision_class, include_v1_histograms=False,
    )

    slot_bin = _similarity_bin_or_null(trace.get("top_candidate_slot_similarity"))
    full_bin = _similarity_bin_or_null(trace.get("top_candidate_full_claim_similarity"))
    margin_bin = margin_histogram_bin(trace.get("slot_similarity_margin"))
    jaccard_bin = lexical_overlap_histogram_bin(trace.get("slot_token_jaccard"))
    containment_bin = lexical_overlap_histogram_bin(trace.get("slot_token_containment"))
    joints = telemetry["joint_histograms"]
    joint_bins = {
        "slot_x_full": f"{slot_bin}|{full_bin}",
        "slot_x_margin": f"{slot_bin}|{margin_bin}",
        "slot_x_jaccard": f"{slot_bin}|{jaccard_bin}",
    }
    for name, joint_bin in joint_bins.items():
        class_bins = joints[name][decision_class]
        class_bins[joint_bin] = class_bins.get(joint_bin, 0) + 1

    _add_feature_cell(telemetry, {
        "decision_class": decision_class,
        "exact_slot_match_present": exact_slot_match,
        "slot_similarity_bin": slot_bin,
        "full_similarity_bin": full_bin,
        "margin_bin": margin_bin,
        "jaccard_bin": jaccard_bin,
        "containment_bin": containment_bin,
        "count": 1,
    })

    if len(telemetry["samples"]) < CANDIDATE_GATE_SAMPLE_LIMIT:
        slot_similarity = trace.get("top_slot_similarity")
        full_similarity = trace.get("top_full_claim_similarity")
        telemetry["samples"].append({
            "exact_slot_match_present": exact_slot_match,
            "eligible_candidate_count": int(trace["eligible_candidate_count"]),
            "selected_candidate_count": int(trace["selected_candidate_count"]),
            "top_slot_similarity": (
                round(float(slot_similarity), 6) if slot_similarity is not None else None
            ),
            "top_full_claim_similarity": (
                round(float(full_similarity), 6) if full_similarity is not None else None
            ),
            "top_candidate_slot_similarity": (
                round(float(trace["top_candidate_slot_similarity"]), 6)
                if trace.get("top_candidate_slot_similarity") is not None else None
            ),
            "top_candidate_full_claim_similarity": (
                round(float(trace["top_candidate_full_claim_similarity"]), 6)
                if trace.get("top_candidate_full_claim_similarity") is not None else None
            ),
            "second_candidate_slot_similarity": (
                round(float(trace["second_candidate_slot_similarity"]), 6)
                if trace.get("second_candidate_slot_similarity") is not None else None
            ),
            "slot_similarity_margin": (
                round(float(trace["slot_similarity_margin"]), 6)
                if trace.get("slot_similarity_margin") is not None else None
            ),
            "slot_shared_token_count": trace.get("slot_shared_token_count"),
            "slot_token_jaccard": (
                round(float(trace["slot_token_jaccard"]), 6)
                if trace.get("slot_token_jaccard") is not None else None
            ),
            "slot_token_containment": (
                round(float(trace["slot_token_containment"]), 6)
                if trace.get("slot_token_containment") is not None else None
            ),
            "classifier_called": classifier_called,
            "final_operation": operation,
            "decision_class": decision_class,
            "same_state_dimension": same_dimension,
            "state_value_relation": relation,
            "candidate_no_match": candidate_no_match,
            "matched_candidate_rank": rank,
        })


def _merge_numeric_tree(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, dict):
            child = target.setdefault(key, {})
            _merge_numeric_tree(child, value)
        else:
            target[key] = target.get(key, 0) + int(value)


def _merge_v1_candidate_gate_telemetry(
    target: Dict[str, Any], source: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge original schema-v1 telemetry without adding absent v2 features."""
    for key in ("query_count", "classifier_call_count", "non_classifier_count", "no_candidate_count"):
        target[key] += int(source.get(key, 0))
    for key in (
        "by_classifier_called", "by_exact_slot_match_present",
        "by_same_state_dimension", "by_state_value_relation",
    ):
        for label, count in source.get(key, {}).items():
            target[key][label] = target[key].get(label, 0) + int(count)
    for operation, source_bucket in source.get("by_operation", {}).items():
        target_bucket = target["by_operation"].setdefault(operation, _empty_v1_operation_telemetry())
        for key, value in source_bucket.items():
            if isinstance(value, dict):
                for label, count in value.items():
                    target_bucket.setdefault(key, {})[label] = target_bucket.get(key, {}).get(label, 0) + int(count)
            else:
                target_bucket[key] = target_bucket.get(key, 0) + int(value)
    remaining = CANDIDATE_GATE_SAMPLE_LIMIT - len(target["samples"])
    if remaining > 0:
        target["samples"].extend(dict(sample) for sample in source.get("samples", [])[:remaining])
    return target


def _empty_v1_operation_telemetry() -> Dict[str, Any]:
    """Schema-v1 bucket shape for compatibility with old checkpoints."""
    return {
        "count": 0,
        "classifier_called_count": 0,
        "non_classifier_count": 0,
        "candidate_no_match_count": 0,
        "eligible_candidate_count_total": 0,
        "selected_candidate_count_total": 0,
        "exact_slot_match_count": 0,
        "exact_slot_nonmatch_count": 0,
        "same_state_dimension_true": 0,
        "same_state_dimension_false": 0,
        "same_state_dimension_null": 0,
        "state_value_relation_counts": {label: 0 for label in _STATE_VALUE_RELATION_LABELS},
        "top_slot_similarity_count": 0,
        "top_full_claim_similarity_count": 0,
        "top_slot_similarity_histogram": {label: 0 for label in SIMILARITY_HISTOGRAM_BINS},
        "top_full_claim_similarity_histogram": {label: 0 for label in SIMILARITY_HISTOGRAM_BINS},
    }


def merge_candidate_gate_telemetry(
    target: Dict[str, Any], source: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge telemetry versions without fabricating features absent from v1."""
    target_version = target.get("schema_version")
    source_version = source.get("schema_version")
    if target_version not in {1, 2} or source_version not in {1, 2}:
        raise ValueError("unsupported candidate-gate telemetry schema")
    if target_version == 1 and source_version == 1:
        return _merge_v1_candidate_gate_telemetry(target, source)

    if target_version == 1:
        legacy_target = copy.deepcopy(target)
        target.clear()
        target.update(empty_candidate_gate_telemetry())
        target["feature_coverage_complete"] = False
        target["matched_candidate_rank_coverage_complete"] = False
        target["legacy_v1_aggregates"].append(legacy_target)
        target_version = 2

    if source_version == 1:
        target["feature_coverage_complete"] = False
        target["matched_candidate_rank_coverage_complete"] = False
        target["legacy_v1_aggregates"].append(copy.deepcopy(source))
        return target

    target_has_rank_data = "matched_candidate_rank_counts" in target
    source_has_rank_data = "matched_candidate_rank_counts" in source
    if not target_has_rank_data:
        target["matched_candidate_rank_counts"] = {"null": 0}
    for bucket in target.get("by_operation", {}).values():
        bucket.setdefault("matched_candidate_rank_counts", {"null": 0})
    if not source_has_rank_data or not target_has_rank_data:
        target["matched_candidate_rank_coverage_complete"] = False

    scalar_keys = (
        "query_count", "classifier_call_count", "non_classifier_count",
        "no_candidate_count", "direct_new_count",
        "obvious_different_dimension_new_count", "other_classified_new_count",
        "reconciliation_count",
    )
    for key in scalar_keys:
        target[key] += int(source.get(key, 0))
    for key in (
        "decision_class_counts", "by_classifier_called",
        "by_exact_slot_match_present", "by_same_state_dimension",
        "by_state_value_relation", "by_operation", "by_decision_class",
        "joint_histograms",
    ):
        _merge_numeric_tree(target[key], source.get(key, {}))
    if source_has_rank_data:
        _merge_numeric_tree(
            target["matched_candidate_rank_counts"],
            source["matched_candidate_rank_counts"],
        )
    for source_cell in source.get("feature_cells", []):
        _add_feature_cell(target, source_cell)
    remaining = CANDIDATE_GATE_SAMPLE_LIMIT - len(target["samples"])
    if remaining > 0:
        target["samples"].extend(
            copy.deepcopy(source.get("samples", [])[:remaining])
        )
    target["feature_coverage_complete"] = bool(
        target.get("feature_coverage_complete", True)
        and source.get("feature_coverage_complete", True)
    )
    target["matched_candidate_rank_coverage_complete"] = bool(
        target.get("matched_candidate_rank_coverage_complete", True)
        and source.get("matched_candidate_rank_coverage_complete", True)
    )
    target["legacy_v1_aggregates"].extend(
        copy.deepcopy(source.get("legacy_v1_aggregates", []))
    )
    if target["legacy_v1_aggregates"]:
        target["feature_coverage_complete"] = False
    return target


@dataclass
class CompileResult:
    operation: str
    matched_claim_id: Optional[str] = None
    result_claim_id: Optional[str] = None
    decision_confidence: Optional[float] = None
    used_update_llm: bool = False
    fallback_reason: Optional[str] = None
    same_session: bool = False
    same_session_relation: str = "none"
    transition_guard: Optional[str] = None
    candidate_gate_trace: Optional[Dict[str, Any]] = None

    def __eq__(self, other: Any) -> bool:
        return self.operation == (other.operation if isinstance(other, CompileResult) else other)



def normalized_subject(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().casefold())


def normalized_content(claim: Claim) -> Tuple[str, str, str, str, str, str, str]:
    qualifiers = json.dumps(claim.qualifiers or {}, ensure_ascii=True, sort_keys=True, default=str)
    return tuple(normalized_subject(value) for value in (
        claim.subject_id or claim.subject_key,
        claim.predicate,
        claim.value,
        qualifiers,
        claim.polarity,
        claim.modality,
        claim.persistence,
    ))


def normalized_state_content(claim: Claim) -> Tuple[str, str, str, str, str, str]:
    """Compare exact state values without requiring predicate wording to match."""
    qualifiers = json.dumps(claim.qualifiers or {}, ensure_ascii=True, sort_keys=True, default=str)
    return tuple(normalized_subject(value) for value in (
        claim.subject_id or claim.subject_key,
        normalize_state_slot(claim.state_slot),
        claim.value,
        qualifiers,
        claim.polarity,
        claim.modality,
    ))


class StateCompiler:
    """Applies auditable operations while favoring preservation over compression."""

    def __init__(self, store: MemFolioStore, embedder: Any, llm_client: Any, candidate_top_k: int = 5, min_similarity: float = 0.45, min_confidence: float = 0.55, update_temperature: float = 0.0, update_max_tokens: int = 800, current_candidate_top_k: int = 3, update_prompt_projection: str = "full") -> None:
        self.store, self.embedder, self.llm_client = store, embedder, llm_client
        self.candidate_top_k = max(1, int(candidate_top_k))
        self.current_candidate_top_k = max(1, int(current_candidate_top_k))
        if update_prompt_projection not in {"full", "compact"}:
            raise ValueError("update_prompt_projection must be full or compact")
        self.update_prompt_projection = update_prompt_projection
        self.classifier_payload_size_telemetry = empty_classifier_payload_size_telemetry()
        self.classifier_payload_size_telemetry["projection"] = update_prompt_projection
        self.min_similarity, self.min_confidence = float(min_similarity), float(min_confidence)
        self.update_temperature, self.update_max_tokens = float(update_temperature), int(update_max_tokens)
        self.update_llm_calls = 0
        self.update_parse_failures = 0
        self.update_repair_calls = 0
        self.update_repair_successes = 0
        self.update_repair_failures = 0
        self.state_candidate_queries = 0
        self.state_candidate_no_match_count = 0
        self.state_candidate_exact_slot_match_count = 0
        self.state_candidate_semantic_slot_match_count = 0
        self.state_candidates_rejected_below_threshold = 0
        self.different_state_dimension_guard_count = 0
        self.supersede_temporal_guard_count = 0
        self.supersede_record_time_fallback_count = 0
        self.retroactive_correction_applied_count = 0
        self.state_value_relation_equivalent_count = 0
        self.state_value_relation_refinement_count = 0
        self.state_value_relation_changed_count = 0
        self.state_value_relation_contradictory_count = 0
        self.state_value_relation_uncertain_count = 0
        self.state_value_relation_guard_count = 0
        self.invalid_update_output_previews: List[str] = []
        # Singular alias retained for callers that expose one diagnostic field.
        self.invalid_update_output_preview = self.invalid_update_output_previews
        self.invalid_update_output_sha256: List[str] = []

    @staticmethod
    def slot_text(claim: Claim) -> str:
        return normalize_state_slot(claim.state_slot).replace("_", " ")

    def _slot_embedding(self, claim: Claim, supplied: Optional[Sequence[float]]) -> List[float]:
        if supplied:
            return list(supplied)
        return list(self.embedder.embed_documents([self.slot_text(claim)])[0])

    def _candidates(
        self,
        claim: Claim,
        embedding: Sequence[float],
        slot_embedding: Sequence[float],
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Claim, float, float, bool]]:
        self.state_candidate_queries += 1
        eligible = []
        claim_slot = normalize_state_slot(claim.state_slot)
        for candidate_id, candidate in self.store.claims.items():
            if (candidate.subject_id or candidate.subject_key) != (claim.subject_id or claim.subject_key):
                continue
            if candidate.persistence != "state" or candidate.status not in {"active", "contested"} or candidate.modality in NON_OBSERVATION_MODALITIES:
                continue
            if claim.persistence != "state" or claim.modality in NON_OBSERVATION_MODALITIES:
                continue
            candidate_slot = normalize_state_slot(candidate.state_slot)
            exact_slot = bool(claim_slot and claim_slot == candidate_slot)
            slot_similarity = cosine(slot_embedding, self.store.claim_slot_embeddings.get(candidate_id, []))
            if not exact_slot and slot_similarity < self.min_similarity:
                self.state_candidates_rejected_below_threshold += 1
                continue
            if exact_slot:
                self.state_candidate_exact_slot_match_count += 1
            else:
                self.state_candidate_semantic_slot_match_count += 1
            full_similarity = cosine(embedding, self.store.claim_embeddings.get(candidate_id, []))
            eligible.append((candidate, slot_similarity, full_similarity, exact_slot))
        eligible.sort(key=lambda item: (-int(item[3]), -item[1], -item[2], item[0].claim_id))
        result = eligible[:min(self.candidate_top_k, self.current_candidate_top_k)]
        if not result:
            self.state_candidate_no_match_count += 1
        if telemetry is not None:
            exact_slot_match_present = any(item[3] for item in eligible)
            top_candidate = eligible[0] if eligible else None
            second_candidate = eligible[1] if len(eligible) > 1 else None
            lexical_features = (
                state_slot_overlap_features(claim_slot, top_candidate[0].state_slot)
                if top_candidate is not None
                else {
                    "slot_shared_token_count": None,
                    "slot_token_jaccard": None,
                    "slot_token_containment": None,
                }
            )
            slot_margin = None
            if (
                not exact_slot_match_present
                and top_candidate is not None
                and second_candidate is not None
            ):
                slot_margin = top_candidate[1] - second_candidate[1]
            telemetry.update({
                "exact_slot_match_present": exact_slot_match_present,
                "eligible_candidate_count": len(eligible),
                "selected_candidate_count": len(result),
                "top_slot_similarity": max(
                    (item[1] for item in eligible), default=None,
                ),
                # The compiler's existing deterministic sort defines the strongest
                # candidate. Keep these v1 fields' established meanings: the slot
                # value is a global maximum, while full-claim similarity comes
                # from the first sorted candidate.
                "top_full_claim_similarity": top_candidate[2] if top_candidate else None,
                # These explicitly named v2 values always describe one candidate.
                "top_candidate_slot_similarity": (
                    top_candidate[1] if top_candidate else None
                ),
                "top_candidate_full_claim_similarity": (
                    top_candidate[2] if top_candidate else None
                ),
                "second_candidate_slot_similarity": (
                    second_candidate[1] if second_candidate else None
                ),
                "second_candidate_full_claim_similarity": (
                    second_candidate[2] if second_candidate else None
                ),
                "slot_similarity_margin": slot_margin,
                **lexical_features,
                "candidate_no_match": not eligible,
            })
        return result

    @staticmethod
    def _finalize_candidate_trace(
        trace: Dict[str, Any],
        operation: str,
        *,
        classifier_called: bool,
        decision: Optional[Dict[str, Any]] = None,
        matched_candidate_rank: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Attach the applied operation and normalized classifier fields."""
        finalized = dict(trace)
        finalized.update({
            "selected_candidate_count": (
                int(trace.get("selected_candidate_count", 0))
                if classifier_called else 0
            ),
            "classifier_called": classifier_called,
            "final_operation": operation,
            "same_state_dimension": (
                decision.get("same_state_dimension") if classifier_called and decision else None
            ),
            "state_value_relation": (
                decision.get("state_value_relation") if classifier_called and decision else None
            ),
            "matched_candidate_rank": (
                matched_candidate_rank
                if classifier_called and operation != "NEW" else None
            ),
        })
        return finalized

    @staticmethod
    def _compact_prompt_claim(claim_data: Dict[str, Any], *, candidate: bool) -> Dict[str, Any]:
        """Project a claim to the fields needed for relation classification."""
        fields = ([
            "code", "predicate", "state_slot", "value", "qualifiers", "polarity",
            "modality", "status",
        ] if candidate else [
            "predicate", "state_slot", "value", "qualifiers", "polarity", "modality",
        ]) + [
            "recorded_at", "valid_from", "valid_to", "valid_time_text",
            "event_time_start", "event_time_end", "event_time_precision",
        ]
        projected = {
            field: claim_data.get(field)
            for field in fields if field != "qualifiers"
        }
        qualifiers = claim_data.get("qualifiers")
        if qualifiers:
            projected["qualifiers"] = qualifiers
        return {field: projected[field] for field in fields if field in projected}

    def _prompt_claim_for_projection(
        self, claim: Claim, *, include_code: bool = True,
    ) -> Dict[str, Any]:
        value = self._prompt_claim(claim, include_code=include_code)
        if self.update_prompt_projection == "full":
            return value
        return self._compact_prompt_claim(value, candidate=include_code)

    def _classify(self, claim: Claim, candidates: Sequence[Tuple[Claim, float, float, bool]]) -> Dict[str, Any]:
        cache_kwargs = ({"_local_cache_validator": lambda content: bool(validate_update_decision(parse_json(content)))}
                        if isinstance(self.llm_client, OpenAIClient) else {})
        same_session = any(
            any(ref.episode_id == ref_new.episode_id for ref in candidate.evidence for ref_new in claim.evidence)
            for candidate, _, _, _ in candidates
        )
        if self.update_prompt_projection == "full":
            # Keep the existing request content and JSON structure exactly.
            payload = {
                "new_claim": self._prompt_claim(claim, include_code=False),
                "new_claim_source_turns": self._source_turns(claim) if same_session else [],
                "candidates": [
                    {
                        "claim": self._prompt_claim(candidate),
                        "slot_similarity": slot_score,
                        "full_claim_similarity": full_score,
                        "exact_state_slot_match": exact_slot,
                        "candidate_claim_source_turns": self._source_turns(candidate, episode_ids={ref.episode_id for ref in claim.evidence}) if any(ref.episode_id in {item.episode_id for item in claim.evidence} for ref in candidate.evidence) else [],
                    }
                    for candidate, slot_score, full_score, exact_slot in candidates
                ],
            }
        else:
            new_claim_source_turns = self._source_turns(claim) if same_session else []
            compact_candidates = []
            for candidate, slot_score, full_score, exact_slot in candidates:
                candidate_episode_ids = {ref.episode_id for ref in claim.evidence}
                candidate_turns = (
                    self._source_turns(candidate, episode_ids=candidate_episode_ids)
                    if any(ref.episode_id in candidate_episode_ids for ref in candidate.evidence)
                    else []
                )
                compact_candidates.append({
                    "claim": self._prompt_claim_for_projection(candidate),
                    "slot_similarity": slot_score,
                    "full_claim_similarity": full_score,
                    "exact_state_slot_match": exact_slot,
                    "candidate_claim_source_turns": candidate_turns,
                })
            payload = {
                "new_claim": self._prompt_claim_for_projection(claim, include_code=False),
                "new_claim_source_turns": new_claim_source_turns,
                "candidates": compact_candidates,
            }
        serialized_user_payload = json.dumps(payload, ensure_ascii=True)
        messages = format_messages(serialized_user_payload, UPDATE_SYSTEM_PROMPT)
        candidate_entries = payload["candidates"]
        source_turns = list(payload["new_claim_source_turns"])
        source_turns.extend(
            turn
            for item in candidate_entries
            for turn in item["candidate_claim_source_turns"]
        )
        payload_sizes = {
            "system_prompt_chars": len(UPDATE_SYSTEM_PROMPT),
            "new_claim_chars": len(json.dumps(payload["new_claim"], ensure_ascii=True)),
            "candidate_claims_total_chars": sum(
                len(json.dumps(item["claim"], ensure_ascii=True))
                for item in candidate_entries
            ),
            "same_session_source_turn_chars": (
                len(json.dumps(source_turns, ensure_ascii=True)) if source_turns else 0
            ),
            "serialized_user_payload_chars": len(serialized_user_payload),
        }
        for index in range(CLASSIFIER_PAYLOAD_CANDIDATES):
            payload_sizes[f"candidate_{index + 1}_chars"] = (
                len(json.dumps(candidate_entries[index], ensure_ascii=True))
                if index < len(candidate_entries) else 0
            )
        record_classifier_payload_sizes(
            self.classifier_payload_size_telemetry,
            payload_sizes,
            projection=self.update_prompt_projection,
        )
        self.update_llm_calls += 1
        raw_content = ""
        with get_usage_tracker().scope("memfolio.update_classify"):
            try:
                response = self.llm_client.chat(messages, temperature=self.update_temperature, max_tokens=self.update_max_tokens, response_format={"type": "json_object"}, **cache_kwargs)
            except TypeError as exc:
                if "response_format" not in str(exc).lower() and "unexpected keyword" not in str(exc).lower() and "positional" not in str(exc).lower():
                    raise
                try:
                    response = self.llm_client.chat(messages, temperature=self.update_temperature, max_tokens=self.update_max_tokens, **cache_kwargs)
                except TypeError as fallback_exc:
                    # Keep compatibility with minimal test/dummy clients while
                    # retaining configured settings for providers that support them.
                    if "temperature" not in str(fallback_exc).lower() and "max_tokens" not in str(fallback_exc).lower() and "unexpected keyword" not in str(fallback_exc).lower():
                        raise
                    response = self.llm_client.chat(messages)
            raw_content = str(getattr(response, "content", "") or "")
        try:
            parsed = validate_update_decision(parse_json(raw_content))
        except ValueError:
            self.update_parse_failures += 1
            self.update_repair_calls += 1
            repair_prompt = (
                "Convert the previous classifier output to the required schema. "
                "Do not reconsider evidence, invent a new semantic judgment, or add facts. "
                "Return one valid JSON object only. Required schema: "
                '{"matched_claim_id": string|null, "operation": "NEW|DUPLICATE|CORROBORATE|REFINE|SUPERSEDE|CONFLICT", '
                '"same_state_dimension": boolean, "state_value_relation": "equivalent|refinement|changed|contradictory|uncertain", "same_episode_relation": "restatement|correction|state_change|refinement|contradiction|none", '
                '"confidence": number, "rationale": string}. Previous output:\n' + raw_content
            )
            try:
                with get_usage_tracker().scope("memfolio.update_repair"):
                    try:
                        repaired = self.llm_client.chat(format_messages(repair_prompt, STRUCTURED_OUTPUT_REPAIR_SYSTEM_PROMPT), temperature=self.update_temperature, max_tokens=self.update_max_tokens, response_format={"type": "json_object"}, **cache_kwargs)
                    except TypeError as exc:
                        if "response_format" not in str(exc).lower() and "unexpected keyword" not in str(exc).lower() and "positional" not in str(exc).lower():
                            raise
                        repair_messages = format_messages(repair_prompt, STRUCTURED_OUTPUT_REPAIR_SYSTEM_PROMPT)
                        try:
                            repaired = self.llm_client.chat(repair_messages, temperature=self.update_temperature, max_tokens=self.update_max_tokens, **cache_kwargs)
                        except TypeError as fallback_exc:
                            if "temperature" not in str(fallback_exc).lower() and "max_tokens" not in str(fallback_exc).lower() and "unexpected keyword" not in str(fallback_exc).lower():
                                raise
                            repaired = self.llm_client.chat(repair_messages)
                parsed = validate_update_decision(parse_json(str(getattr(repaired, "content", "") or "")))
                self.update_repair_successes += 1
            except (TypeError, ValueError):
                self.update_repair_failures += 1
                if len(self.invalid_update_output_previews) < 3:
                    self.invalid_update_output_previews.append(raw_content[:500])
                    self.invalid_update_output_sha256.append(hashlib.sha256(raw_content.encode("utf-8")).hexdigest())
                return {"matched_claim_id": None, "operation": "NEW", "confidence": 0.0, "rationale": "invalid classifier response", "fallback_reason": "invalid_classifier_response", "same_episode_relation": "none", "same_state_dimension": False, "state_value_relation": "uncertain"}
        operation = parsed["operation"]
        matched = parsed.get("matched_claim_id")
        code_to_id = {item.code: item.claim_id for item, _, _, _ in candidates if item.code}
        known_ids = {item.claim_id for item, _, _, _ in candidates}
        if matched in code_to_id:
            matched = code_to_id[matched]
        fallback_reason = None
        if matched not in known_ids:
            fallback_reason = "unknown_matched_claim" if matched is not None else None
            matched = None
        if operation == "NEW":
            matched = None
        state_value_relation = parsed["state_value_relation"]
        setattr(
            self,
            f"state_value_relation_{state_value_relation}_count",
            getattr(self, f"state_value_relation_{state_value_relation}_count") + 1,
        )
        return {"matched_claim_id": matched, "operation": operation, "confidence": parsed["confidence"], "rationale": parsed["rationale"][:500], "fallback_reason": fallback_reason, "same_episode_relation": parsed["same_episode_relation"], "same_state_dimension": parsed["same_state_dimension"], "state_value_relation": state_value_relation}

    @staticmethod
    def _shared_episode_ids(left: Claim, right: Claim) -> set[str]:
        return {ref.episode_id for ref in left.evidence}.intersection(ref.episode_id for ref in right.evidence)

    def evidence_turn_positions(self, claim: Claim, episode_id: str) -> List[int]:
        """Resolve cited evidence order from immutable episode turns, never ID text."""
        episode = self.store.episodes.get(episode_id)
        if not episode:
            return []
        cited = {turn_id for ref in claim.evidence if ref.episode_id == episode_id for turn_id in ref.source_turn_ids}
        return [index for index, turn in enumerate(episode.turn_evidence) if turn.turn_id in cited]

    def _new_evidence_is_later(self, claim: Claim, matched: Claim, episode_ids: set[str], allow_same: bool = False) -> bool:
        for episode_id in sorted(episode_ids):
            new_positions = self.evidence_turn_positions(claim, episode_id)
            old_positions = self.evidence_turn_positions(matched, episode_id)
            if new_positions and old_positions:
                return min(new_positions) >= min(old_positions) if allow_same else min(new_positions) > max(old_positions)
        return False

    def _guard_same_session_transition(self, operation: str, claim: Claim, matched: Claim, relation: str) -> Tuple[str, Optional[str], Optional[str]]:
        """Protect state lifecycle from unsupported within-episode mutations."""
        shared = self._shared_episode_ids(claim, matched)
        if not shared:
            return operation, matched.claim_id, None
        if operation == "CORROBORATE":
            return "DUPLICATE", matched.claim_id, "same_session_corrob_downgraded"
        if operation == "SUPERSEDE":
            if relation in {"correction", "state_change"} and self._new_evidence_is_later(claim, matched, shared):
                return operation, matched.claim_id, None
            return ("DUPLICATE", matched.claim_id, "same_session_supersede_guard") if relation == "restatement" else ("NEW", None, "same_session_supersede_guard")
        if operation == "REFINE":
            if relation in {"refinement", "correction", "state_change"} and self._new_evidence_is_later(claim, matched, shared, allow_same=True):
                return operation, matched.claim_id, None
            return ("DUPLICATE", matched.claim_id, "same_session_refine_guard") if relation == "restatement" else ("NEW", None, "same_session_refine_guard")
        if operation == "CONFLICT":
            if relation == "contradiction":
                return operation, matched.claim_id, None
            return ("DUPLICATE", matched.claim_id, "same_session_conflict_guard") if relation == "restatement" else ("NEW", None, "same_session_conflict_guard")
        return operation, matched.claim_id, None

    def _source_turns(self, claim: Claim, episode_ids: Optional[set[str]] = None) -> List[Dict[str, Any]]:
        """Return bounded, exact claim provenance for same-session decisions."""
        turns: List[Dict[str, Any]] = []
        for ref in claim.evidence:
            if episode_ids is not None and ref.episode_id not in episode_ids:
                continue
            episode = self.store.episodes.get(ref.episode_id)
            if not episode:
                continue
            for turn in episode.turn_evidence:
                if turn.turn_id not in ref.source_turn_ids:
                    continue
                turns.append({"episode_code": episode.code or "episode", "turn_id": turn.turn_id, "speaker": turn.speaker, "role": turn.role, "text": turn.text})
                if len(turns) == 4:
                    return turns
        return turns

    def _prompt_claim(self, claim: Claim, *, include_code: bool = True) -> Dict[str, Any]:
        """Serialize claims for an LLM without exposing canonical memory IDs."""
        value = asdict(claim)
        value.pop("claim_id", None)
        value.pop("code", None)
        value["evidence"] = [
            {
                "episode_code": self.store.episodes.get(ref.episode_id).code
                if self.store.episodes.get(ref.episode_id) and self.store.episodes[ref.episode_id].code else "episode",
                "source_session_id": ref.source_session_id,
                "source_turn_ids": ref.source_turn_ids,
                "support_type": ref.support_type,
            }
            for ref in claim.evidence
        ]
        if include_code:
            value["code"] = claim.code or "claim"
        return value

    @staticmethod
    def _parse_date(value: Optional[str]) -> Optional[date]:
        """Parse already-normalized ISO dates without guessing from prose."""
        if not isinstance(value, str) or not value.strip():
            return None
        text = value.strip()
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
        except ValueError:
            try:
                return date.fromisoformat(text)
            except ValueError:
                return None

    def _close_superseded_interval(self, old: Claim, claim: Claim, relation: str) -> None:
        """Close a predecessor only at a safe ordinary or explicit correction boundary."""
        guarded = False
        old_start = self._parse_date(old.valid_from)
        old_end = self._parse_date(old.valid_to)
        if old_start is not None and old_end is not None and old_end < old_start:
            old.valid_to = None
            guarded = True
        claim_start = self._parse_date(claim.valid_from)
        claim_end = self._parse_date(claim.valid_to)
        if claim_start is not None and claim_end is not None and claim_end < claim_start:
            claim.valid_to = None
        if not claim.valid_from:
            if guarded:
                self.supersede_temporal_guard_count += 1
            return
        transition = self._parse_date(claim.valid_from)
        if transition is None:
            guarded = True

        old_recorded = self._parse_date(old.recorded_at)
        if transition is not None and ((old.valid_from and old_start is None) or (old.recorded_at and old_recorded is None)):
            guarded = True
            transition = None
        elif transition is not None and relation == "correction" and (old_start is None or transition >= old_start):
            self.retroactive_correction_applied_count += 1
        elif transition is not None and relation == "correction" and old_start is not None and transition < old_start:
            guarded = True
            transition = None
        elif transition is not None:
            floors = [item for item in (old_start, old_recorded) if item is not None]
            if floors and transition < max(floors):
                guarded = True
                transition = None

        if transition is None:
            fallback = self._parse_date(claim.recorded_at)
            if fallback is None:
                if guarded:
                    self.supersede_temporal_guard_count += 1
                return
            if old_start is not None and fallback < old_start:
                guarded = True
            else:
                old.valid_to = claim.recorded_at
                self.supersede_record_time_fallback_count += 1
            if guarded:
                self.supersede_temporal_guard_count += 1
                return
            return
        if guarded:
            self.supersede_temporal_guard_count += 1
        old.valid_to = claim.valid_from

    def apply(self, claim: Claim, episode_id: str, embedding: Sequence[float], slot_embedding: Optional[Sequence[float]] = None) -> CompileResult:
        """Compile one observation and return the operation applied."""
        if claim.persistence == "history":
            claim.state_slot = None
            return self._record_new(claim, episode_id, embedding, "NEW", "historical background", "non_state_history")
        if claim.persistence == "episode" or claim.modality in NON_OBSERVATION_MODALITIES:
            return self._record_new(claim, episode_id, embedding, "EPISODIC", "non-persistent or non-observation claim", slot_embedding=slot_embedding)
        if not claim.state_slot:
            claim.state_slot = normalize_state_slot(claim.predicate)
        resolved_slot_embedding = self._slot_embedding(claim, slot_embedding)
        candidate_trace: Dict[str, Any] = {}
        candidates = self._candidates(
            claim, embedding, resolved_slot_embedding, telemetry=candidate_trace,
        )
        same_content = [item for item, _, _, exact_slot in candidates if exact_slot and normalized_state_content(item) == normalized_state_content(claim)]
        if same_content:
            matched = same_content[0]
            support_type = "duplicate" if any(ref.episode_id == episode_id for ref in matched.evidence) else "corroboration"
            operation = "DUPLICATE" if support_type == "duplicate" else "CORROBORATE"
            self.store.attach_claim_evidence(matched.claim_id, claim.evidence[0], support_type)
            self._audit(claim, episode_id, matched.claim_id, matched.claim_id, operation, 1.0, "identical normalized semantic content")
            trace = self._finalize_candidate_trace(
                candidate_trace, operation, classifier_called=False,
            )
            return CompileResult(
                operation, matched.claim_id, matched.claim_id, 1.0, False,
                "exact_duplicate" if operation == "DUPLICATE" else "exact_corroboration",
                operation == "DUPLICATE", candidate_gate_trace=trace,
            )
        if not candidates:
            result = self._record_new(
                claim, episode_id, embedding, "NEW",
                "no same-subject state-slot candidate", "no_candidate",
                resolved_slot_embedding,
            )
            result.candidate_gate_trace = self._finalize_candidate_trace(
                candidate_trace, "NEW", classifier_called=False,
            )
            return result
        decision = self._classify(claim, candidates)
        operation, matched_id = decision["operation"], decision["matched_claim_id"]
        same_session = False
        transition_guard = None
        fallback_reason = decision.get("fallback_reason")
        historical_target = False
        if operation in {"SUPERSEDE", "REFINE", "CONFLICT"} and matched_id:
            matched = self.store.claims[matched_id]
            if matched.status not in {"active", "contested"}:
                operation, matched_id = "NEW", None
                fallback_reason = "historical_transition_target"
                historical_target = True
        if decision["confidence"] < self.min_confidence:
            operation, matched_id = "NEW", None
            if not historical_target:
                fallback_reason = "below_confidence_threshold"
        elif matched_id is None and operation != "NEW":
            operation = "NEW"
            fallback_reason = fallback_reason or "unknown_matched_claim"
        elif operation in {"DUPLICATE", "CORROBORATE", "REFINE", "SUPERSEDE", "CONFLICT"} and not decision.get("same_state_dimension", False):
            operation, matched_id = "NEW", None
            fallback_reason = "different_state_dimension"
            self.different_state_dimension_guard_count += 1
        elif operation not in RELATION_OPERATIONS[decision["state_value_relation"]]:
            operation, matched_id = "NEW", None
            fallback_reason = "state_value_relation_guard"
            self.state_value_relation_guard_count += 1
        elif decision["state_value_relation"] == "equivalent" and matched_id and operation == "DUPLICATE":
            matched = self.store.claims[matched_id]
            if not self._shared_episode_ids(claim, matched):
                operation = "CORROBORATE"
        if matched_id:
            matched = self.store.claims[matched_id]
            same_session = bool(self._shared_episode_ids(claim, matched))
            if same_session:
                operation, matched_id, transition_guard = self._guard_same_session_transition(operation, claim, matched, decision.get("same_episode_relation", "none"))
                if transition_guard:
                    fallback_reason = transition_guard
        if operation in {"DUPLICATE", "CORROBORATE"} and matched_id:
            matched = self.store.claims[matched_id]
            if matched.status not in {"active", "contested"}:
                operation, matched_id = "NEW", None
                fallback_reason = "historical_match"
            else:
                self.store.attach_claim_evidence(matched.claim_id, claim.evidence[0], "duplicate" if operation == "DUPLICATE" else "corroboration")
                self._audit(claim, episode_id, matched_id, matched_id, operation, decision["confidence"], decision["rationale"])
                trace = self._finalize_candidate_trace(
                    candidate_trace, operation, classifier_called=True,
                    decision=decision,
                    matched_candidate_rank=(
                        next((index for index, item in enumerate(candidates, 1)
                              if item[0].claim_id == matched_id), None)
                        if matched_id and operation != "NEW" else None
                    ),
                )
                return CompileResult(
                    operation, matched_id, matched_id, decision["confidence"], True,
                    fallback_reason, same_session,
                    decision.get("same_episode_relation", "none"), transition_guard,
                    trace,
                )
        if operation == "EPISODIC":
            return self._record_new(claim, episode_id, embedding, operation, decision["rationale"], "non_observation", resolved_slot_embedding)
        self.store.add_claim(claim, list(embedding), resolved_slot_embedding)
        if matched_id:
            old = self.store.claims[matched_id]
            if operation == "SUPERSEDE":
                old.status = "superseded"
                self._close_superseded_interval(old, claim, decision.get("same_episode_relation", "none"))
                self.store.add_relation_pair(claim.claim_id, old.claim_id, "SUPERSEDES")
            elif operation == "REFINE":
                old.status = "refined"
                self.store.add_relation_pair(claim.claim_id, old.claim_id, "REFINES")
            elif operation == "CONFLICT":
                old.status = claim.status = "contested"
                self.store.add_relation_pair(claim.claim_id, old.claim_id, "CONFLICTS_WITH")
        self._audit(claim, episode_id, matched_id, claim.claim_id, operation, decision["confidence"], decision["rationale"])
        trace = self._finalize_candidate_trace(
            candidate_trace, operation, classifier_called=True, decision=decision,
            matched_candidate_rank=(
                next((index for index, item in enumerate(candidates, 1)
                      if item[0].claim_id == matched_id), None)
                if matched_id and operation != "NEW" else None
            ),
        )
        return CompileResult(
            operation, matched_id, claim.claim_id, decision["confidence"], True,
            fallback_reason, same_session,
            decision.get("same_episode_relation", "none"), transition_guard, trace,
        )

    def _record_new(self, claim: Claim, episode_id: str, embedding: Sequence[float], operation: str, rationale: str, fallback_reason: Optional[str] = None, slot_embedding: Optional[Sequence[float]] = None) -> CompileResult:
        if operation == "EPISODIC":
            claim.persistence = "episode"
            claim.status = "standalone"
        elif claim.persistence == "history":
            claim.status = "standalone"
        self.store.add_claim(claim, list(embedding), list(slot_embedding) if slot_embedding is not None else None)
        self._audit(claim, episode_id, None, claim.claim_id, operation, 1.0, rationale)
        return CompileResult(operation, None, claim.claim_id, 1.0, False, fallback_reason)

    def _audit(self, claim: Claim, episode_id: str, matched: Optional[str], result: Optional[str], operation: str, confidence: float, rationale: str) -> str:
        record = StateOperation(operation_id=self.store.stable_id("O", [episode_id, claim.claim_id, len(self.store.operations), operation]), episode_id=episode_id, observation=asdict(claim), matched_claim_id=matched, result_claim_id=result, operation=operation, confidence=confidence, rationale=rationale, recorded_at=claim.recorded_at)
        self.store.add_operation(record)
        return operation


def parse_json(content: str) -> Dict[str, Any]:
    """Parse the final structured JSON payload without trusting reasoning prose."""
    cleaned = re.sub(r"<(?:(?:think|thinking|reasoning))>.*?</(?:(?:think|thinking|reasoning))>", "", content or "", flags=re.I | re.S).strip()
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.I | re.S)
    candidates = fenced or [cleaned]
    for candidate in reversed(candidates):
        try:
            if candidate is cleaned:
                value = json.loads(candidate)
            else:
                value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except (TypeError, json.JSONDecodeError):
            continue
    raise ValueError("missing JSON object")


def validate_update_decision(
    value: Any,
    candidate_claim_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Validate and normalize the classifier decision schema."""
    if not isinstance(value, dict):
        raise ValueError("classifier decision must be an object")
    operation = value.get("operation")
    if not isinstance(operation, str) or operation.upper() not in CLASSIFIER_OPERATIONS:
        raise ValueError("invalid classifier operation")
    if "matched_claim_id" not in value:
        raise ValueError("matched_claim_id is required")
    matched = value.get("matched_claim_id")
    if matched is not None and not isinstance(matched, str):
        raise ValueError("matched_claim_id must be a string or null")
    normalized_operation = operation.upper()
    if normalized_operation == "NEW":
        # Some classifiers emit their strongest candidate alongside a NEW
        # decision. The candidate is semantically irrelevant for NEW, so
        # canonicalize it locally instead of spending a repair call.
        matched = None
    if normalized_operation != "NEW" and candidate_claim_ids is not None and matched not in candidate_claim_ids:
        raise ValueError("matched_claim_id must be a supplied candidate")
    if "same_state_dimension" not in value:
        raise ValueError("same_state_dimension is required")
    same_state_dimension = value.get("same_state_dimension")
    if not isinstance(same_state_dimension, bool):
        raise ValueError("same_state_dimension must be boolean")
    if "same_episode_relation" not in value:
        raise ValueError("same_episode_relation is required")
    relation = value.get("same_episode_relation")
    if "confidence" not in value:
        raise ValueError("confidence is required")
    if not isinstance(relation, str) or relation.casefold() not in SAME_EPISODE_RELATIONS:
        raise ValueError("invalid same_episode_relation")
    if "state_value_relation" not in value:
        raise ValueError("state_value_relation is required")
    state_value_relation = value.get("state_value_relation")
    if not isinstance(state_value_relation, str) or state_value_relation.casefold() not in STATE_VALUE_RELATIONS:
        raise ValueError("invalid state_value_relation")
    confidence = value.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be numeric")
    confidence = float(confidence)
    if not math.isfinite(confidence):
        raise ValueError("confidence must be finite")
    rationale = value.get("rationale", "")
    if not isinstance(rationale, str):
        raise ValueError("rationale must be a string")
    return {
        "operation": normalized_operation,
        "matched_claim_id": matched,
        "same_state_dimension": same_state_dimension,
        "same_episode_relation": relation.casefold(),
        "state_value_relation": state_value_relation.casefold(),
        "confidence": max(0.0, min(1.0, confidence)),
        "rationale": rationale,
    }
