"""Result collection and report generation module."""

import json
import hashlib
import math
import os
import uuid
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Tuple

from metrics import MetricResult
from utils.json_artifacts import dump_json_artifact, score_summary


CONTEXT_EFFICIENCY_SUMMARY_VERSION = 1
RETRIEVAL_RECORDS_SCHEMA_VERSION = 8


def _fsync_directory(path: Path) -> None:
    """Make an atomic replacement durable on filesystems that support fsync."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _dump_json_atomic(path: Path, payload: Dict[str, Any], *, indent: Optional[int] = 2) -> None:
    """Use the same write/fsync/replace discipline as run checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            dump_json_artifact(payload, handle, indent=indent)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _readable_bytes(size: int) -> str:
    """Render an on-disk byte count without changing the authoritative value."""
    value = float(max(0, size))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{int(size)} B"


def _artifact_role(label: str | None, path: Path) -> str:
    """Classify emitted and discovered artifacts through one stable role map."""
    value = (label or "").lower()
    name = path.name.lower()
    parent = path.parent.name.lower()
    if value in {"result", "query_answer", "retrieval_records", "checkpoint", "memory_build"}:
        return value
    if value.startswith("batch_manifest") or (parent == "batch" and "manifest" in name):
        return "batch_manifest"
    if value in {"finalized_journal", "query_journal"} or name == "locomo_query_results.jsonl":
        return "finalized_journal"
    if value in {"query_checkpoint", "checkpoint"} or name == "locomo_query_checkpoint.json":
        return "checkpoint"
    if "memory_build" in value or name.endswith("_memory_build.json"):
        return "memory_build"
    if parent == "batch" and "input" in name:
        return "batch_request_input"
    if parent == "batch" and "output" in name:
        return "batch_response_output"
    return "other_run_artifact"


def _number(value: Any) -> Optional[float]:
    """Accept finite numeric diagnostics and leave old/malformed fields absent."""
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _deterministic_percentile(values: List[float], percentile: float) -> Optional[float]:
    """Nearest-rank percentile (ceil(p*n)-1) over a sorted finite sample."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _distribution(values: List[float], *, maximum: bool = True) -> Dict[str, Any]:
    """Summarize only covered values; nulls make schema evolution explicit."""
    result: Dict[str, Any] = {
        "unit": "tokens",
        "coverage_count": len(values),
        "sum": sum(values) if values else None,
        "mean": (math.fsum(values) / len(values)) if values else None,
        "p50": _deterministic_percentile(values, 0.50),
        "p95": _deterministic_percentile(values, 0.95),
    }
    if maximum:
        result["maximum"] = max(values) if values else None
    return result


def _compact_method_retrieval(diagnostics: Dict[str, Any]) -> Dict[str, Any]:
    """Project MemFolio's audit record without copying rendered source prose."""
    scalar_keys = (
        "retrieval_record_schema_version", "retrieval_diagnostics_level",
        "selected_ids", "included_ids", "answer_context_sha256",
        "raw_evidence_context_sha256", "raw_evidence_rendered_turn_keys_sha256",
        "selected_context_tokens", "included_context_tokens",
        "structured_scaffold_token_count", "raw_evidence_token_count",
        "residual_source_tokens_after_expansion", "context_truncated",
        "final_context_truncated_source_block_count",
        "selected_claim_count", "selected_episode_count", "selected_turn_count",
        "selected_raw_turn_count", "selected_memory_object_count",
        "selected_candidate_count", "effective_retrieved_record_count",
        "claim_candidate_count", "episode_candidate_count", "turn_candidate_count",
        "candidate_count", "deduplicated_turn_count",
        "deduplicated_selected_turn_count", "duplicate_source_turns_omitted_count",
        "estimated_duplicate_excerpt_tokens_removed",
        "presentation_source_tokens_before_expansion",
        "presentation_source_turn_count_before_expansion",
        "net_source_representation_token_delta", "raw_evidence_estimated_tokens_used",
        "raw_evidence_anchor_fallback_turn_count", "answer_visible_anchor_missing_count",
        "answer_visible_distinct_source_turn_count", "final_visible_source_session_count",
        "raw_evidence_token_budget",
        "raw_evidence_unresolved_anchor_count", "raw_evidence_anchors_kept_by_cap",
        "raw_evidence_anchors_dropped_by_cap", "raw_evidence_budget_allocation_mode",
        "raw_evidence_expansion_enabled", "raw_evidence_rendered_turn_count",
        "final_visible_turn_ledger_route_counts", "final_visible_representation_counts",
        "retrieval_stage_candidate_counts", "retrieval_stage_candidates_sha256",
        "retrieval_score_shape_probe", "source_representation_accounting",
        "effective_prompt_contract_sha256", "system_prompt_sha256",
        "structured_scaffold_mode", "answer_grounding_instruction",
        "raw_evidence_render_mode", "raw_evidence_legacy_token_count",
    )
    compact = {key: diagnostics[key] for key in scalar_keys if key in diagnostics}
    # Treatment-only scaffold internals are useful when explicitly requested,
    # but do not belong in each routine compact query record.
    if diagnostics.get("retrieval_diagnostics_level") == "full":
        for key in (
            "structured_scaffold_full_episode_count",
            "structured_scaffold_pointer_episode_count",
            "structured_scaffold_full_direct_turn_count",
            "structured_scaffold_pointer_direct_turn_count",
            "structured_scaffold_tokens_before_deduplication",
            "structured_scaffold_tokens_after_deduplication",
            "structured_scaffold_tokens_saved",
            "structured_scaffold_raw_turn_ledger_sha256",
            "structured_scaffold_invariant_fallback_count",
            "structured_scaffold_pointer_ids_count",
            "structured_scaffold_pointer_ids_sha256",
            "raw_evidence_shared_timestamp_block_count",
            "raw_evidence_mixed_timestamp_block_count",
            "raw_evidence_fallback_line_count",
            "raw_evidence_invariant_failure_count",
        ):
            if key in diagnostics:
                compact[key] = diagnostics[key]
    compact["final_visible_turn_ledger"] = [
        {
            key: entry.get(key)
            for key in (
                "episode_id", "turn_id", "source_session_id", "routes",
                "complete_rendered_line",
            )
            if key in entry
        }
        for entry in diagnostics.get("final_visible_turn_ledger", [])
        if isinstance(entry, dict)
    ]
    for key in (
        "raw_evidence_requested_anchors_by_type", "raw_evidence_resolved_anchors_by_type",
        "raw_evidence_kept_anchors_by_type", "raw_evidence_dropped_anchors_by_type",
        "raw_evidence_anchor_count_by_type", "raw_evidence_unresolved_anchors_by_type",
        "raw_evidence_cap_rejections",
    ):
        if isinstance(diagnostics.get(key), dict):
            compact[key] = diagnostics[key]
    return compact


def _concise_retrieval_summary(
    diagnostics: Dict[str, Any], retrieval_quality: Any,
    retrieval_reference: Dict[str, Any], retrieved_count: int,
) -> Dict[str, Any]:
    """Keep answer records inspectable without duplicating retrieval ledgers."""
    summary: Dict[str, Any] = {
        "canonical_source": retrieval_reference.get("source", "none"),
        "record_id": retrieval_reference.get("record_id"),
        "retrieved_memory_count": retrieved_count,
    }
    for key in (
        "selected_context_tokens", "included_context_tokens",
        "structured_scaffold_token_count", "raw_evidence_token_count",
        "context_truncated", "selected_candidate_count",
    ):
        if key in diagnostics:
            summary[key] = diagnostics[key]
    if isinstance(retrieval_quality, dict):
        for source, target in (
            ("selected_episode_archive_exact_turn", "selected"),
            ("answer_visible_exact_turn", "visible"),
        ):
            metric = retrieval_quality.get(source)
            if isinstance(metric, dict):
                summary[target] = {
                    key: metric[key]
                    for key in ("recall", "hit", "precision", "available")
                    if key in metric
                }
    return summary


def _encode_schema8_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compact per-query retrieval records without changing their semantic view."""
    route_dictionary = sorted({
        str(route)
        for record in records
        for diagnostics in [record.get("method_retrieval", {})]
        if isinstance(diagnostics, dict)
        for entry in diagnostics.get("final_visible_turn_ledger", [])
        if isinstance(entry, dict)
        for route in entry.get("routes", [])
    })
    route_bits = {route: 1 << index for index, route in enumerate(route_dictionary)}
    detail_columns = sorted({
        key
        for record in records
        for detail in record.get("retrieved_memory_details", [])
        if isinstance(detail, dict)
        for key in detail
    })
    detail_column_numbers = {key: index for index, key in enumerate(detail_columns)}

    # Values that occur on every detail row have one canonical declaration.
    detail_rows = [
        detail for record in records
        for detail in record.get("retrieved_memory_details", [])
        if isinstance(detail, dict)
    ]
    defaults = {
        key: detail_rows[0][key]
        for key in detail_columns
        if detail_rows and all(key in row and row[key] == detail_rows[0][key] for row in detail_rows)
    }
    default_keys = (
        "structured_scaffold_mode", "answer_grounding_instruction",
        "raw_evidence_render_mode", "retrieval_diagnostics_level",
    )
    diagnostic_rows = [
        record.get("method_retrieval", {}) for record in records
        if isinstance(record.get("method_retrieval"), dict)
    ]
    retrieval_defaults = {
        key: (diagnostic_rows[0].get(key) if diagnostic_rows else None)
        for key in default_keys
        if diagnostic_rows and all(row.get(key) == diagnostic_rows[0].get(key) for row in diagnostic_rows)
    }
    # This declaration is versioned because v5-v7 encoded omitted slots as
    # unknown; only v8 may hydrate a four-slot ledger row to true.
    retrieval_defaults["complete_rendered_line"] = True
    encoded = []
    for source in records:
        record = dict(source)
        # IDs are intentionally per-record. Real queries do not share one
        # selection list, and a synthetic run-level default is unsafe.
        diagnostics = record.get("method_retrieval")
        if isinstance(diagnostics, dict):
            diagnostics = dict(diagnostics)
            for name in retrieval_defaults:
                if name != "complete_rendered_line":
                    diagnostics.pop(name, None)
            canonical_ids = record.get("retrieved_memory_ids")
            if isinstance(canonical_ids, list):
                for name in ("selected_ids", "included_ids"):
                    if diagnostics.get(name) == canonical_ids:
                        diagnostics.pop(name, None)
            record["method_retrieval"] = diagnostics
        details = record.get("retrieved_memory_details")
        if isinstance(details, list):
            record["retrieved_memory_details"] = [
                [
                    [detail_column_numbers[key], value]
                    for key, value in sorted(detail.items())
                    if key not in defaults
                ] if isinstance(detail, dict) else detail
                for detail in details
            ]
        if isinstance(diagnostics, dict) and isinstance(diagnostics.get("final_visible_turn_ledger"), list):
            ledger = []
            for entry in diagnostics["final_visible_turn_ledger"]:
                if not isinstance(entry, dict):
                    continue
                row = [
                    entry.get("episode_id"), entry.get("turn_id"),
                    sum(route_bits.get(str(route), 0) for route in entry.get("routes", [])),
                    entry.get("source_session_id"),
                ]
                # Normal complete rows have a documented v8 default. Keep an
                # explicit false or null exceptional legacy value losslessly.
                if "complete_rendered_line" in entry and entry["complete_rendered_line"] is not True:
                    row.append(entry["complete_rendered_line"])
                ledger.append(row)
            diagnostics["final_visible_turn_ledger"] = ledger
            record["method_retrieval"] = diagnostics
        encoded.append(record)
    return {
        "records": encoded,
        "memory_detail_columns": detail_columns,
        "memory_detail_defaults": defaults,
        "route_dictionary": route_dictionary,
        "retrieval_defaults": retrieval_defaults,
    }


# Kept as a private compatibility alias for downstream analysis scripts that
# imported the v7 helper while moving their artifacts through the resolver.
_encode_schema7_records = _encode_schema8_records


def _context_efficiency_summary(records: List[Dict[str, Any]], raw_budget: Any) -> Dict[str, Any]:
    """Aggregate written retrieval diagnostics with deterministic nearest-rank percentiles."""
    fields = {
        "included_context_tokens": "included_context_tokens",
        "selected_context_tokens": "selected_context_tokens",
        "structured_scaffold_tokens": "structured_scaffold_token_count",
        "legacy_equivalent_raw_evidence_tokens": "raw_evidence_legacy_token_count",
        "raw_evidence_tokens": "raw_evidence_token_count",
        "residual_source_tokens": "residual_source_tokens_after_expansion",
        "presentation_source_tokens_before_expansion": "presentation_source_tokens_before_expansion",
    }
    samples = {name: [] for name in fields}
    counters = {
        "fallback_anchor_turns": 0, "queries_with_fallback_anchor": 0,
        "missing_visible_anchors": 0, "queries_with_missing_visible_anchors": 0,
        "duplicate_source_turns": 0, "estimated_duplicate_tokens_omitted": 0,
        "context_truncated_queries": 0, "final_truncated_source_blocks": 0,
        "answer_visible_distinct_source_turns": 0,
    }
    schema_versions, levels = set(), set()
    for record in records:
        diagnostic = record.get("method_retrieval", {})
        if not isinstance(diagnostic, dict):
            continue
        for name, key in fields.items():
            value = _number(diagnostic.get(key))
            if value is not None:
                samples[name].append(value)
        for counter, key in (
            ("fallback_anchor_turns", "raw_evidence_anchor_fallback_turn_count"),
            ("missing_visible_anchors", "answer_visible_anchor_missing_count"),
            ("duplicate_source_turns", "duplicate_source_turns_omitted_count"),
            ("estimated_duplicate_tokens_omitted", "estimated_duplicate_excerpt_tokens_removed"),
            ("final_truncated_source_blocks", "final_context_truncated_source_block_count"),
            ("answer_visible_distinct_source_turns", "answer_visible_distinct_source_turn_count"),
        ):
            value = _number(diagnostic.get(key))
            if value is not None:
                counters[counter] += value
        if _number(diagnostic.get("raw_evidence_anchor_fallback_turn_count")) not in (None, 0):
            counters["queries_with_fallback_anchor"] += 1
        if _number(diagnostic.get("answer_visible_anchor_missing_count")) not in (None, 0):
            counters["queries_with_missing_visible_anchors"] += 1
        if diagnostic.get("context_truncated") is True:
            counters["context_truncated_queries"] += 1
        if diagnostic.get("retrieval_record_schema_version") is not None:
            schema_versions.add(str(diagnostic["retrieval_record_schema_version"]))
        if diagnostic.get("retrieval_diagnostics_level") is not None:
            levels.add(str(diagnostic["retrieval_diagnostics_level"]))
    distributions = {
        name: _distribution(values, maximum=name in {"included_context_tokens", "selected_context_tokens", "residual_source_tokens"})
        for name, values in samples.items()
    }
    raw_budget_number = _number(raw_budget)
    raw_sum = distributions["raw_evidence_tokens"]["sum"]
    legacy_raw_sum = distributions["legacy_equivalent_raw_evidence_tokens"]["sum"]
    return {
        "version": CONTEXT_EFFICIENCY_SUMMARY_VERSION,
        "percentile_convention": "nearest_rank: ceil(p * n) - 1 over sorted finite covered values",
        "query_count": len(records),
        "diagnostics_coverage_count": sum(isinstance(record.get("method_retrieval"), dict) for record in records),
        "retrieval_record_schema_versions": sorted(schema_versions),
        "retrieval_diagnostics_levels": sorted(levels),
        **distributions,
        "raw_budget_utilization": {
            "unit": "fraction_of_configured_raw_evidence_token_budget",
            "configured_raw_evidence_token_budget": raw_budget_number,
            "coverage_count": len(samples["raw_evidence_tokens"]),
            "total_utilization": (raw_sum / (raw_budget_number * len(samples["raw_evidence_tokens"])) if raw_sum is not None and raw_budget_number and samples["raw_evidence_tokens"] else None),
            "mean": ((raw_sum / len(samples["raw_evidence_tokens"])) / raw_budget_number if raw_sum is not None and raw_budget_number and samples["raw_evidence_tokens"] else None),
        },
        "raw_evidence_rendering": {
            "coverage_count": len(samples["raw_evidence_tokens"]),
            "legacy_equivalent_raw_tokens": distributions["legacy_equivalent_raw_evidence_tokens"],
            "final_rendered_raw_tokens": distributions["raw_evidence_tokens"],
            "total_tokens_saved": (
                legacy_raw_sum - raw_sum
                if legacy_raw_sum is not None and raw_sum is not None else None
            ),
            "fraction_saved": (
                (legacy_raw_sum - raw_sum) / legacy_raw_sum
                if legacy_raw_sum not in (None, 0) and raw_sum is not None else None
            ),
            "shared_timestamp_blocks": sum(
                int(_number(record.get("method_retrieval", {}).get("raw_evidence_shared_timestamp_block_count")) or 0)
                for record in records if isinstance(record.get("method_retrieval"), dict)
            ),
            "mixed_timestamp_blocks": sum(
                int(_number(record.get("method_retrieval", {}).get("raw_evidence_mixed_timestamp_block_count")) or 0)
                for record in records if isinstance(record.get("method_retrieval"), dict)
            ),
            "fallback_lines": sum(
                int(_number(record.get("method_retrieval", {}).get("raw_evidence_fallback_line_count")) or 0)
                for record in records if isinstance(record.get("method_retrieval"), dict)
            ),
            "invariant_failures": sum(
                int(_number(record.get("method_retrieval", {}).get("raw_evidence_invariant_failure_count")) or 0)
                for record in records if isinstance(record.get("method_retrieval"), dict)
            ),
        },
        "net_source_representation_token_delta": _distribution([
            value for record in records
            if isinstance(record.get("method_retrieval"), dict)
            for value in [_number(record["method_retrieval"].get("net_source_representation_token_delta"))]
            if value is not None
        ], maximum=False),
        "fallback_anchor_turns": counters["fallback_anchor_turns"],
        "queries_with_fallback_anchor": counters["queries_with_fallback_anchor"],
        "missing_visible_anchors": counters["missing_visible_anchors"],
        "queries_with_missing_visible_anchors": counters["queries_with_missing_visible_anchors"],
        "duplicate_source_turns": counters["duplicate_source_turns"],
        "estimated_duplicate_tokens_omitted": counters["estimated_duplicate_tokens_omitted"],
        "context_truncated_query_count": counters["context_truncated_queries"],
        "final_truncated_source_block_count": counters["final_truncated_source_blocks"],
        "answer_visible_distinct_source_turn_count": counters["answer_visible_distinct_source_turns"],
        "artifact_byte_sizes": {},
    }


def _true_duration_seconds(report: "EvaluationReport") -> float:
    """Return wall time with one authoritative failed-operation duration removed."""
    metadata = report.metadata
    failure_duration = _failure_duration_from_metadata(metadata)
    return max(
        report.duration_seconds - max(float(failure_duration), 0.0),
        0.0,
    )


def _nonnegative_duration(value: Any) -> Optional[float]:
    """Parse a duration without allowing malformed or negative telemetry through."""
    try:
        duration = float(value)
    except (TypeError, ValueError):
        return None
    return duration if duration >= 0.0 else None


def _failure_duration_from_metadata(metadata: Dict[str, Any]) -> float:
    """Select one failure-duration source in explicit precedence order.

    The aggregate scalar may already combine terminal failures with recovered
    retries, so lower-priority sources are alternatives rather than additions.
    """
    explicit_duration = _nonnegative_duration(
        metadata.get("api_failure_duration_seconds")
    )
    if explicit_duration is not None:
        return explicit_duration

    failures = metadata.get("api_failures")
    if isinstance(failures, list) and failures:
        failure_durations = []
        for failure in failures:
            if not isinstance(failure, dict):
                continue
            duration = _nonnegative_duration(failure.get("duration_seconds"))
            if duration is not None:
                failure_durations.append(duration)
        if failure_durations:
            return sum(failure_durations)

    llm_usage = metadata.get("llm_usage")
    if isinstance(llm_usage, dict):
        total_usage = llm_usage.get("total")
        if isinstance(total_usage, dict):
            usage_duration = _nonnegative_duration(
                total_usage.get("failure_duration_seconds")
            )
            if usage_duration is not None:
                return usage_duration
    return 0.0


def _failure_counts_from_usage(llm_usage: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize failed attempts and retries without duplicating failure logs."""
    phases = {
        "memorize": dict(llm_usage.get("memorize_phase") or {}),
        "query": dict(llm_usage.get("query_phase") or {}),
        "judge": dict(llm_usage.get("judge_phase") or {}),
    }
    by_phase = {
        phase: {
            "failed_attempts": int(stats.get("failed_attempts", 0) or 0),
            "retry_count": int(stats.get("retry_count", 0) or 0),
        }
        for phase, stats in phases.items()
    }
    total = dict(llm_usage.get("total") or {})
    return {
        "total_failed_attempts": int(total.get("failed_attempts", 0) or 0),
        "total_retries": int(total.get("retry_count", 0) or 0),
        "by_phase": by_phase,
    }


def _efficiency_with_timing_semantics(report: "EvaluationReport") -> Dict[str, Any]:
    """Avoid presenting unavailable batch per-request latency as a real zero."""
    efficiency = dict(report.summary.get("efficiency", {}))
    stage_usage = report.metadata.get("stage_usage", {})
    batch_stages = stage_usage.get("batch_stages", []) if isinstance(stage_usage, dict) else []
    if not batch_stages:
        return efficiency
    efficiency["query_time_kind"] = "per_request_latency_unavailable_for_batch"

    def stage_wall_time(stage: Dict[str, Any]) -> Any:
        if not isinstance(stage, dict):
            return None
        for field in (
            "end_to_end_wall_time_seconds",
            "batch_overall_latency_seconds",
            "overall_latency_seconds",
            "batch_wall_time_seconds",
            "wall_time_seconds",
        ):
            if stage.get(field) is not None:
                return stage[field]
        usage = stage.get("usage", {})
        return usage.get("wall_time") if isinstance(usage, dict) else None

    efficiency["stage_wall_time_seconds"] = {
        name: stage_wall_time(stage_usage.get(name, {}))
        for name in ("retrieval_preparation", "answer_generation", "judge")
    }
    efficiency["batch_stage_count"] = len(batch_stages)
    return efficiency


_USAGE_TOTAL_FIELDS = (
    "input_tokens", "output_tokens", "visible_output_tokens", "thinking_tokens",
    "total_tokens", "call_count", "successful_calls", "attempted_calls",
    "failed_attempts", "retry_count", "operation_count", "total_latency",
    "wall_time", "failure_duration_seconds",
    "provider_cost_usd", "provider_cost_observed_calls", "local_cache_saved_cost_usd",
    "provider_cached_input_tokens", "provider_cache_write_tokens", "provider_cache_hit_count",
    "local_cache_hit_count", "local_cache_miss_count", "local_cache_saved_input_tokens",
    "local_cache_saved_output_tokens",
)


def _usage_for_phases(
    usage: Any,
    phases: Tuple[str, ...],
    *,
    include_total: bool = True,
) -> Dict[str, Any]:
    """Keep usage that belongs to an artifact, excluding unrelated stages."""
    if not isinstance(usage, dict):
        return {}
    selected: Dict[str, Any] = {}
    totals = {field: 0 for field in _USAGE_TOTAL_FIELDS}
    tier_counts: Dict[str, int] = {}
    for phase in phases:
        phase_key = f"{phase}_phase"
        phase_usage = usage.get(phase_key)
        if not isinstance(phase_usage, dict):
            continue
        selected[phase_key] = phase_usage
        for field in _USAGE_TOTAL_FIELDS:
            value = phase_usage.get(field, 0)
            if isinstance(value, (int, float)):
                totals[field] += value
        for tier, count in (phase_usage.get("provider_service_tier_counts") or {}).items():
            tier_counts[tier] = tier_counts.get(tier, 0) + int(count)
    operations = usage.get("operations")
    if isinstance(operations, dict):
        selected_operations = {
            phase: operations[phase]
            for phase in phases
            if isinstance(operations.get(phase), dict)
        }
        if selected_operations:
            selected["operations"] = selected_operations
    if selected and include_total:
        totals["provider_service_tier_counts"] = tier_counts
        successful_calls = totals["successful_calls"]
        totals["avg_latency"] = (
            totals["total_latency"] / successful_calls if successful_calls else 0.0
        )
        totals["logical_call_count"] = totals["call_count"]
        totals["provider_cache_hit_rate"] = (
            totals["provider_cache_hit_count"] / successful_calls if successful_calls else 0.0
        )
        totals["provider_cost_coverage"] = (
            round(totals["provider_cost_observed_calls"] / totals["call_count"], 6)
            if totals["call_count"] else 0.0
        )
        lookups = totals["local_cache_hit_count"] + totals["local_cache_miss_count"]
        totals["local_cache_hit_rate"] = totals["local_cache_hit_count"] / lookups if lookups else 0.0
        selected["total"] = totals
    return selected


def _artifact_references(
    prefix: str,
    *,
    include_result: bool,
    include_memory_build: bool,
    include_query_answer: bool,
) -> Dict[str, str]:
    """Refer to sibling artifacts rather than copying their contents."""
    references: Dict[str, str] = {}
    if include_result:
        references["result"] = f"{prefix}_result.json"
    if include_memory_build:
        references["memory_build"] = f"{prefix}_memory_build.json"
    if include_query_answer:
        references["query_answer"] = f"{prefix}_query_answer.json"
    return references


@dataclass
class EvaluationReport:
    """Evaluation report data structure."""
    method_name: str
    model_name: str
    dataset_name: str
    start_time: str
    end_time: str
    duration_seconds: float
    summary: Dict[str, Any]
    detailed_results: List[Dict[str, Any]] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["true_duration_seconds"] = _true_duration_seconds(self)
        return data

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


class ResultCollector:
    """Result collector for generating evaluation reports."""

    def __init__(self):
        self._results: List[MetricResult] = []
        self._results_by_context: Dict[int, List[MetricResult]] = {}
        self.last_api_failure_path: Optional[Path] = None

    def _persistence_boundary(self, name: str) -> None:
        """Test hook at a fully synced artifact publication boundary."""

    def add_result(self, result: MetricResult, context_id: Optional[int] = None) -> None:
        self._results.append(result)

        if context_id is not None:
            if context_id not in self._results_by_context:
                self._results_by_context[context_id] = []
            self._results_by_context[context_id].append(result)

    def get_all_results(self) -> List[MetricResult]:
        return self._results.copy()

    def get_results_by_context(self, context_id: int) -> List[MetricResult]:
        return self._results_by_context.get(context_id, []).copy()

    def get_context_ids(self) -> List[int]:
        return list(self._results_by_context.keys())

    def save_reports(
        self,
        report: EvaluationReport,
        output_dir: Path,
        memory_build_logs: List[Dict[str, Any]],
        *,
        include_result: bool = True,
        include_memory_build: bool = True,
        include_query_answer: bool = True,
        include_api_failures: bool = True,
        use_method_subdir: bool = True,
        artifact_prefix: Optional[str] = None,
    ) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
        """Save only the report files produced by the active execution stage.

        ``artifact_prefix`` is reserved for protocols with a durable
        checkpoint identity.  Legacy callers retain timestamped artifacts.
        """
        method_subdir = self._get_method_subdir(report.method_name, report.model_name)
        method_output_dir = (
            output_dir / method_subdir if use_method_subdir else output_dir
        )
        method_output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = artifact_prefix or (
            f"{report.dataset_name}_{report.method_name}_{report.model_name}_{timestamp}"
        )
        prefix = prefix.replace("/", "-").replace("\\", "-")
        artifact_references = _artifact_references(
            prefix,
            include_result=include_result,
            include_memory_build=include_memory_build,
            include_query_answer=include_query_answer,
        )
        if (method_output_dir / "run_config.json").is_file():
            artifact_references["run_config"] = "run_config.json"
        if (method_output_dir / "memory_source.json").is_file():
            artifact_references["memory_source"] = "memory_source.json"
        if (method_output_dir / "source_state.json").is_file():
            artifact_references["source_state"] = "source_state.json"
        if report.metadata.get("locomo_protocol") == "native_unified":
            for name, filename in (
                ("native_retrieval", "native_unified_retrieval.json"),
                ("reader_answers", "native_unified_reader_answers.json"),
                ("judge_cache", "native_unified_judge_cache.json"),
                ("logical_usage", "native_unified_logical_usage.json"),
                ("batch_stage_summary", "native_unified_batch_stages.json"),
                ("memory_snapshot_manifest", "native_unified_memory_manifest.json"),
            ):
                if (method_output_dir / filename).is_file():
                    artifact_references[name] = filename
            source_references = report.metadata.get("native_artifact_references", {})
            if isinstance(source_references, dict):
                for name, relative in source_references.items():
                    if not isinstance(name, str) or not isinstance(relative, str):
                        continue
                    if (method_output_dir / relative).is_file():
                        artifact_references[name] = relative
            for stage in (report.metadata.get("stage_usage") or {}).get("batch_stages", []):
                if isinstance(stage, dict) and stage.get("manifest_path"):
                    manifest = method_output_dir / str(stage["manifest_path"])
                    if manifest.is_file():
                        artifact_references[f"batch_manifest_{stage.get('stage', 'unknown')}"] = str(stage["manifest_path"])

        memory_build_path = (
            self._save_memory_build_json(
                report, memory_build_logs, method_output_dir, prefix,
                {key: value for key, value in artifact_references.items() if key != "memory_build"},
            )
            if include_memory_build else None
        )
        if memory_build_path is not None:
            self._persistence_boundary("memory_build")
        query_answer_path = (
            self._save_query_answer_json(
                report, method_output_dir, prefix,
                {key: value for key, value in artifact_references.items() if key != "query_answer"},
            )
            if include_query_answer else None
        )
        if query_answer_path is not None:
            self._persistence_boundary("query_answer")
        result_path = (
            self._save_result_json(
                report, method_output_dir, prefix,
                {key: value for key, value in artifact_references.items() if key != "result"},
            )
            if include_result else None
        )
        if result_path is not None:
            self._persistence_boundary("result")
        if result_path is not None:
            retrieval_path = method_output_dir / f"{prefix}_retrieval_records.json"
            checkpoint_path = method_output_dir / "locomo_query_checkpoint.json"
            artifact_paths = {"result": result_path}
            if query_answer_path is not None:
                artifact_paths["query_answer"] = query_answer_path
            if retrieval_path.is_file():
                artifact_paths["retrieval_records"] = retrieval_path
            if checkpoint_path.is_file():
                artifact_paths["checkpoint"] = checkpoint_path
            self.finalize_context_efficiency_summary(result_path, artifact_paths)
        self.last_api_failure_path = None
        failure_counts = _failure_counts_from_usage(
            report.metadata.get("llm_usage") or {}
        )
        if include_api_failures and (
            report.metadata.get("api_failures")
            or failure_counts["total_failed_attempts"]
        ):
            self.last_api_failure_path = self._save_api_failures_json(
                report, method_output_dir, prefix
            )

        # Run-scoped artifacts form one recoverable publication set. Publish
        # its manifest last so a restart can validate or replace partial files.
        if artifact_prefix is not None:
            manifest_entries = []
            for role, path in (
                ("result", result_path),
                ("memory_build", memory_build_path),
                ("query_answer", query_answer_path),
                ("retrieval_records", method_output_dir / f"{prefix}_retrieval_records.json"),
                ("api_failures", self.last_api_failure_path),
            ):
                if path is None or not path.is_file():
                    continue
                raw = path.read_bytes()
                manifest_entries.append({
                    "role": role,
                    "filename": path.name,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "bytes": len(raw),
                    "schema_version": 1,
                })
            status = (
                "checkpoint"
                if report.metadata.get("memory_build_artifact_status") == "checkpoint"
                else "published"
            )
            manifest = {"schema_version": 1, "status": status, "artifacts": manifest_entries}
            manifest_path = method_output_dir / "artifact_manifest.json"
            _dump_json_atomic(manifest_path, manifest)
            self._persistence_boundary("artifact_manifest")

        return result_path, memory_build_path, query_answer_path

    def _save_result_json(
        self,
        report: EvaluationReport,
        output_dir: Path,
        prefix: str,
        artifact_references: Dict[str, str],
    ) -> Path:
        """Save evaluation metrics file (result.json)."""
        filepath = output_dir / f"{prefix}_result.json"

        is_locomo = report.dataset_name == "locomo"
        result_summary = {
            "total_queries": report.summary.get("total", 0),
            "overall_avg_score": report.summary.get(
                "overall_avg_score",
                report.summary.get("mean_f1", 0.0) if is_locomo else 0.0,
            ),
            "by_type": report.summary.get("by_type", {}),
            "by_metric": report.summary.get("by_metric", {}),
        }
        if is_locomo:
            result_summary.update({
                "mean_f1": report.summary.get("mean_f1", 0.0),
                "f1_query_count": report.summary.get("f1_query_count", 0),
                "queries_f1_ge_0_5": report.summary.get("queries_f1_ge_0_5", 0),
                "fraction_f1_ge_0_5": report.summary.get("fraction_f1_ge_0_5", 0.0),
                "metric_variants": report.summary.get("metric_variants", {}),
                "retrieval_quality": report.summary.get("retrieval_quality", {}),
            })
            if report.metadata.get("locomo_protocol") == "native_unified":
                native_headlines = (
                    "official_f1_cat_1_4", "llm_judge_accuracy_cat_1_4",
                    "llm_judge_correct_count_cat_1_4", "llm_judge_query_count_cat_1_4",
                    "primary_metric_label", "primary_categories",
                    "selected_primary_f1", "selected_primary_categories",
                    "selected_primary_query_count", "selected_primary_judge_accuracy",
                    "selected_primary_judge_correct_count", "selected_primary_judge_query_count",
                    "adversarial_abstention_accuracy", "adversarial_query_count",
                    "support_metric_version", "support_metric_label", "provenance_metric_label",
                    "verified_source_support", "verified_source_support_count", "source_support_query_count",
                    "delivered_gold_turn_recall", "delivered_gold_turn_recall_availability_count",
                    "delivered_gold_turn_recall_unavailable_count", "complete_delivered_support",
                    "complete_delivered_support_availability_count", "complete_delivered_support_unavailable_count",
                    "provenance_gold_turn_recall", "provenance_complete_support", "provenance_support_availability_count",
                    "evidence_recall_at_context_budget", "evidence_recall_coverage_count",
                    "full_evidence_chain_recall", "full_evidence_chain_coverage_count",
                    "rendered_context_token_coverage_count",
                    "mean_rendered_context_tokens", "p50_rendered_context_tokens",
                    "p95_rendered_context_tokens", "max_rendered_context_tokens",
                    "mean_native_retrieved_item_count",
                )
                result_summary.update({
                    key: report.summary.get(key) for key in native_headlines
                    if key in report.summary
                })
        else:
            result_summary.update({
                "correct_count": report.summary.get("correct", 0),
                "overall_accuracy": report.summary.get("overall_accuracy", 0.0),
            })
            if "paper_avg" in report.summary:
                result_summary["paper_avg"] = report.summary["paper_avg"]
        metric_groups = report.summary.get("metric_groups")
        if isinstance(metric_groups, dict) and metric_groups:
            result_summary["metric_groups"] = metric_groups

        result_data = {
            "method_name": report.method_name,
            "model_name": report.model_name,
            "dataset_name": report.dataset_name,
            "start_time": report.start_time,
            "end_time": report.end_time,
            "duration_seconds": report.duration_seconds,
            "true_duration_seconds": _true_duration_seconds(report),
            "score_summary": score_summary(result_summary),
            "evaluation_coverage": report.metadata.get("evaluation_coverage", {}),
            "run_metadata": (
                report.metadata if report.metadata.get("locomo_protocol") == "native_unified"
                else report.metadata.get("run_metadata", {})
            ),
            "artifact_references": artifact_references,
        }
        retrieval_quality = (
            report.summary.get("retrieval_quality")
            if is_locomo
            else (report.summary.get("metric_groups") or {}).get(
                "retrieval_quality"
            )
        )
        if isinstance(retrieval_quality, dict) and retrieval_quality:
            result_data["retrieval_quality"] = retrieval_quality
        context_efficiency = getattr(self, "_last_context_efficiency_summary", None)
        if isinstance(context_efficiency, dict):
            stage_usage = report.metadata.get("stage_usage")
            batch_stages = stage_usage.get("batch_stages", []) if isinstance(stage_usage, dict) else []
            if isinstance(batch_stages, list) and batch_stages:
                compact_batch_stages = []
                input_bytes_total = 0
                output_bytes_total = 0
                input_bytes_coverage = 0
                output_bytes_coverage = 0
                for stage in batch_stages:
                    if not isinstance(stage, dict):
                        continue
                    entry = {
                        key: stage.get(key)
                        for key in (
                            "stage", "accounting_phase", "provider", "model",
                            "request_count", "input_tokens", "output_tokens",
                            "input_bytes", "output_bytes", "manifest_path",
                            "job_name", "retry_count", "per_request_latency_unavailable_for_batch",
                        )
                        if key in stage
                    }
                    compact_batch_stages.append(entry)
                    if isinstance(stage.get("input_bytes"), (int, float)):
                        input_bytes_total += int(stage["input_bytes"])
                        input_bytes_coverage += 1
                    if isinstance(stage.get("output_bytes"), (int, float)):
                        output_bytes_total += int(stage["output_bytes"])
                        output_bytes_coverage += 1
                context_efficiency["batch_io"] = {
                    "stage_count": len(compact_batch_stages),
                    "stages": compact_batch_stages,
                    "input_bytes": {
                        "total": input_bytes_total if input_bytes_coverage else None,
                        "coverage_count": input_bytes_coverage,
                    },
                    "output_bytes": {
                        "total": output_bytes_total if output_bytes_coverage else None,
                        "coverage_count": output_bytes_coverage,
                    },
                }
            result_data["context_efficiency_summary"] = context_efficiency
        for key in ("prompt_protocol", "query_type_aware_prompting"):
            if key in report.metadata:
                result_data[key] = report.metadata[key]
        for key in ("dataset_coverage", "input_modality"):
            if key in report.metadata:
                result_data[key] = report.metadata[key]

        _dump_json_atomic(filepath, result_data)

        return filepath

    def _save_api_failures_json(
        self,
        report: EvaluationReport,
        output_dir: Path,
        prefix: str,
    ) -> Path:
        """Save provider failures outside metric and query-answer outputs."""
        filepath = output_dir / f"{prefix}_api_failures.json"
        failures = report.metadata.get("api_failures", [])
        failure_counts = _failure_counts_from_usage(
            report.metadata.get("llm_usage") or {}
        )
        failure_data = {
            "method_name": report.method_name,
            "model_name": report.model_name,
            "dataset_name": report.dataset_name,
            "summary": report.metadata.get("evaluation_coverage", {}),
            "failure_count": len(failures),
            "failure_counts": failure_counts,
            "failures": failures,
        }

        _dump_json_atomic(filepath, failure_data)

        return filepath

    def _save_memory_build_json(
        self,
        report: EvaluationReport,
        memory_build_logs: List[Dict[str, Any]],
        output_dir: Path,
        prefix: str,
        artifact_references: Dict[str, str],
    ) -> Path:
        """Save memory build details file (memory_build.json)."""
        filepath = output_dir / f"{prefix}_memory_build.json"

        processed_units = []
        for log in memory_build_logs:
            if log.get("reporting_kind") == "native_unified":
                processed_unit = {
                    "reporting_kind": "native_unified",
                    "unit_id": log.get("unit_id"),
                    "context_id": log.get("context_id"),
                    "source_session_ids": log.get("source_session_ids", []),
                    "session_count": log.get("session_count", 0),
                    "canonical_source_turn_count": log.get("canonical_source_turn_count", 0),
                    "native_memory_item_count": log.get("native_memory_item_count", 0),
                    "build_wall_time_seconds": log.get("build_wall_time_seconds", 0.0),
                    "backend_provenance": log.get("backend_provenance", {}),
                    "backend_capability": log.get("backend_capability", {}),
                    "backend_build_metadata": log.get("backend_build_metadata", {}),
                    "memorize_usage_delta": log.get("memorize_usage_delta", {}),
                    "snapshot_path": log.get("snapshot_path"),
                    "restored_from_snapshot": log.get("restored_from_snapshot", False),
                }
            # MemFolio compilation produces records, not legacy memory chunks.
            elif log.get("reporting_kind") in {"memfolio", "event_state"}:
                raw_build_metrics = log.get("build_metrics", {})
                if not isinstance(raw_build_metrics, dict):
                    raw_build_metrics = {}
                processed_unit = {
                    "unit_id": log.get("unit_id"),
                    "context_id": log.get("context_id"),
                    "session_ids": log.get("session_ids", []),
                    "session_count": log.get("session_count", 0),
                    "total_time": log.get("total_time", 0.0),
                    "inserted_record_count": log.get("inserted_record_count", 0),
                    "final_store": log.get("final_store", {}),
                    "build_metrics": {
                        key: value
                        for key, value in raw_build_metrics.items()
                        if key != "chunk_count"
                    },
                    "staged_session_count": log.get("staged_session_count", 0),
                    "restored_from_snapshot": log.get("restored_from_snapshot", False),
                }

            # Check if this is the new per-session format (MedMemoryBench)
            elif "session_builds" in log:
                # New format: per-session builds
                processed_sessions = []
                for sb in log.get("session_builds", []):
                    build_result = sb.get("build_result", {})
                    processed_sessions.append({
                        "source_uid": sb.get("source_uid"),
                        "session_id": sb.get("session_id"),
                        "session_index": sb.get("session_index"),
                        "method": build_result.get("method", ""),
                        "action": build_result.get("action", ""),
                        "time_cost": build_result.get("time_cost", 0.0),
                        "input_content": build_result.get("input_content", ""),
                        "stored_content": build_result.get("stored_content", ""),
                        "extraction_result": build_result.get("extraction_result", ""),
                        "all_passages": build_result.get("all_passages", []),
                        "memory_entries": build_result.get("memory_entries", []),
                        "chunk_count": build_result.get("chunk_count", 0),
                        "wall_time_seconds": sb.get(
                            "wall_time_seconds", build_result.get("time_cost", 0.0)
                        ),
                        "build_metrics": sb.get("build_metrics", {}),
                        "extra": {
                            k: v for k, v in build_result.items()
                            if k not in ["method", "action", "time_cost", "input_content",
                                        "stored_content", "extraction_result", "all_passages",
                                        "memory_entries", "chunk_count", "success"]
                        },
                        "error": sb.get("error"),  # Include error if present
                    })

                processed_unit = {
                    "unit_id": log.get("unit_id"),
                    "context_id": log.get("context_id"),
                    "session_ids": log.get("session_ids", []),
                    "session_count": log.get("session_count", 0),
                    "total_time": log.get("total_time", 0.0),
                    "total_passages": log.get("total_passages", 0),
                    "build_metrics": log.get("build_metrics", {}),
                    "memory_size": log.get("memory_size"),
                    "feature_configuration": log.get("feature_configuration", {}),
                    "restored_from_snapshot": log.get("restored_from_snapshot", False),
                    "session_builds": processed_sessions,
                }

            # Check if this is the new chunk_builds format (LoCoMo)
            elif "chunk_builds" in log:
                # LoCoMo format: per-chunk builds
                processed_chunks = []
                for cb in log.get("chunk_builds", []):
                    build_result = cb.get("build_result", {})
                    processed_chunks.append({
                        "chunk_index": cb.get("chunk_index"),
                        "session_ids": cb.get("session_ids", []),
                        "session_count": cb.get("session_count", 0),
                        "input_chars": cb.get("input_chars", 0),
                        "input_tokens_est": cb.get("input_tokens_est", 0),
                        "time_cost": cb.get("time_cost", 0.0),
                        "method": build_result.get("method", ""),
                        "action": build_result.get("action", ""),
                        "input_content": build_result.get("input_content", ""),
                        "stored_content": build_result.get("stored_content", ""),
                        "extraction_result": build_result.get("extraction_result", ""),
                        "all_passages": build_result.get("all_passages", []),
                        "memory_entries": build_result.get("memory_entries", []),
                        "chunk_count": build_result.get("chunk_count", 0),
                        "extra": {
                            k: v for k, v in build_result.items()
                            if k not in ["method", "action", "time_cost", "input_content",
                                        "stored_content", "extraction_result", "all_passages",
                                        "memory_entries", "chunk_count", "success"]
                        },
                        "error": cb.get("error"),  # Include error if present
                    })

                processed_unit = {
                    "unit_id": log.get("unit_id"),
                    "context_id": log.get("context_id"),
                    "session_ids": log.get("session_ids", []),
                    "session_count": log.get("session_count", 0),
                    "chunk_count": log.get("chunk_count", 0),
                    "chunk_size_config": log.get("chunk_size_config", 0),
                    "total_time": log.get("total_time", 0.0),
                    "total_entries": log.get("total_entries", 0),
                    "total_stored_chunks": log.get("total_stored_chunks", 0),
                    "chunk_builds": processed_chunks,
                }

            else:
                # Legacy format: single build_result per unit
                build_result = log.get("build_result", {})
                processed_unit = {
                    "unit_id": log.get("unit_id"),
                    "context_id": log.get("context_id"),
                    "session_ids": log.get("session_ids", []),
                    "session_count": log.get("session_count", 0),
                    "method": build_result.get("method", ""),
                    "action": build_result.get("action", ""),
                    "time_cost": build_result.get("time_cost", 0.0),
                    "input_content": build_result.get("input_content", ""),
                    "stored_content": build_result.get("stored_content", ""),
                    "extraction_result": build_result.get("extraction_result", ""),
                    "all_passages": build_result.get("all_passages", []),
                    "memory_entries": build_result.get("memory_entries", []),
                    "chunk_count": build_result.get("chunk_count", 0),
                    "extra": {
                        k: v for k, v in build_result.items()
                        if k not in ["method", "action", "time_cost", "input_content",
                                    "stored_content", "extraction_result", "all_passages",
                                    "memory_entries", "chunk_count", "success"]
                    },
                    "build_metrics": log.get("build_metrics", build_result),
                    "final_store": log.get("final_store", {}),
                    "inserted_record_count": log.get(
                        "inserted_record_count", len(build_result.get("memory_entries", []))
                    ),
                    "restored_from_snapshot": log.get("restored_from_snapshot", False),
                }

            processed_units.append(processed_unit)

        build_metrics = report.metadata.get("build_metrics", {})
        if not isinstance(build_metrics, dict):
            build_metrics = {}
        detailed_build_metrics = {
            key: value
            for key, value in build_metrics.items()
            if key not in {
                "feature_configuration", "memory_size", "usage", "totals",
                "unit_count", "session_count",
            }
        }
        build_summary = dict(report.metadata.get("memory_build_summary", {}))
        build_summary.update({
            "total_units": len(processed_units),
            "memory_chunk_size": report.metadata.get("memory_chunk_size"),
        })
        for field_name in ("memory_size", "feature_configuration"):
            value = report.metadata.get(field_name, {})
            if value:
                build_summary[field_name] = value
        raw_build_usage = build_metrics.get("usage")
        if not isinstance(raw_build_usage, dict):
            raw_build_usage = report.metadata.get("llm_usage", {})
        build_usage = _usage_for_phases(
            raw_build_usage, ("memorize",), include_total=False
        )
        if build_usage:
            build_summary["llm_usage"] = build_usage
        elif isinstance(raw_build_usage, dict) and raw_build_usage:
            # Older build metrics can contain only one unlabelled build total.
            build_summary["llm_usage"] = raw_build_usage

        memory_build_data = {
            "method_name": report.method_name,
            "model_name": report.model_name,
            "dataset_name": report.dataset_name,
            "artifact_status": report.metadata.get(
                "memory_build_artifact_status", "complete"
            ),
            "build_summary": build_summary,
            "build_metrics": detailed_build_metrics,
            "run_metadata": report.metadata.get("run_metadata", {}),
            "artifact_references": artifact_references,
            "units": processed_units,
        }
        for key in ("prompt_protocol", "query_type_aware_prompting"):
            if key in report.metadata:
                memory_build_data[key] = report.metadata[key]

        _dump_json_atomic(filepath, memory_build_data)

        return filepath

    def _save_query_answer_json(
        self,
        report: EvaluationReport,
        output_dir: Path,
        prefix: str,
        artifact_references: Dict[str, str],
    ) -> Path:
        """Save query answer details file (query_answer.json)."""
        filepath = output_dir / f"{prefix}_query_answer.json"

        context_by_result = {
            id(result): context_id
            for context_id, results in self._results_by_context.items()
            for result in results
        }
        retrieval_records = []
        query_details = []
        renderer_totals = {
            "shared_timestamp_blocks": 0,
            "mixed_timestamp_blocks": 0,
            "fallback_lines": 0,
            "invariant_failures": 0,
        }
        for index, result in enumerate(report.detailed_results):
            result_object = self._results[index] if index < len(self._results) else None
            retrieved_memories = result.get("retrieved_memories", [])
            if not isinstance(retrieved_memories, list):
                retrieved_memories = []
            memory_ids = []
            for memory in retrieved_memories:
                if not isinstance(memory, dict):
                    continue
                memory_id = memory.get("memory_id", memory.get("id"))
                if memory_id is not None:
                    memory_ids.append(str(memory_id))
            details = result.get("details", {})
            if not isinstance(details, dict):
                details = {}
            method_retrieval = details.get("method_retrieval", {})
            if isinstance(method_retrieval, dict):
                for total_key, diagnostic_key in (
                    ("shared_timestamp_blocks", "raw_evidence_shared_timestamp_block_count"),
                    ("mixed_timestamp_blocks", "raw_evidence_mixed_timestamp_block_count"),
                    ("fallback_lines", "raw_evidence_fallback_line_count"),
                    ("invariant_failures", "raw_evidence_invariant_failure_count"),
                ):
                    renderer_totals[total_key] += int(_number(method_retrieval.get(diagnostic_key)) or 0)
            compact_diagnostics = isinstance(method_retrieval, dict) and method_retrieval.get("retrieval_diagnostics_level") == "compact"
            canonical_memories = (
                [_compact_retrieval_memory(memory) for memory in retrieved_memories]
                if compact_diagnostics else retrieved_memories
            )
            query_artifact_references = details.get("artifact_references", {})
            if not isinstance(query_artifact_references, dict):
                query_artifact_references = {}
            execution_usage = details.get("execution_usage", {})
            if not isinstance(execution_usage, dict):
                execution_usage = {}
            answer_usage = execution_usage.get("answer", {})
            if not isinstance(answer_usage, dict):
                answer_usage = {}
            answer_reference = query_artifact_references.get("answer", {})
            if not isinstance(answer_reference, dict):
                answer_reference = {}
            planner = details.get("planner")
            if not isinstance(planner, dict):
                planner = None
            has_batch_retrieval = bool(
                answer_reference.get("transport") == "batch"
                and answer_reference.get("manifest_path")
                and answer_reference.get("request_id")
            )
            retrieval_reference: Dict[str, Any]
            native_unified_record = details.get("protocol") == "native_unified"
            if not (has_batch_retrieval and not native_unified_record) and (
                retrieved_memories
                or planner is not None
                or native_unified_record
                or details.get("evaluation_status") == "retrieval_only"
            ):
                serialized_diagnostics = (
                    _compact_method_retrieval(method_retrieval)
                    if compact_diagnostics else method_retrieval
                )
                retrieval_records.append({
                    "query_id": result.get("query_id", ""),
                    "context_id": (
                        context_by_result.get(id(result_object))
                        if result_object is not None else None
                    ),
                    "retrieved_memories": canonical_memories,
                    "retrieved_count": result.get("retrieved_count", 0),
                    "query_time": result.get("query_time", 0.0),
                    "evaluation_status": details.get("evaluation_status", "scored"),
                    "retrieval_quality": (
                        details.get("locomo_retrieval_quality")
                        if report.dataset_name == "locomo"
                        else (details.get("metric_groups", {}) or {}).get("retrieval_quality")
                    ),
                    # Canonical retrieval state lives here. Compact query
                    # answers reference this record instead of duplicating
                    # candidate/memory text or the fitted visibility ledger.
                    **({"method_retrieval": serialized_diagnostics}
                       if isinstance(method_retrieval, dict) else {}),
                    **({"planner": planner} if planner is not None else {}),
                })
                # Preserve the established batch-manifest pointer for legacy
                # query artifacts. Native-Unified has a separate canonical
                # retrieval artifact, so it must point there instead.
                if has_batch_retrieval and not native_unified_record:
                    retrieval_reference = {
                        "source": "answer_batch_manifest",
                        "manifest_path": answer_reference["manifest_path"],
                        "request_id": answer_reference["request_id"],
                        "prepared_query_key": "prepared_query",
                    }
                else:
                    retrieval_reference = {
                        "source": "retrieval_records",
                        "record_id": result.get("query_id", ""),
                    }
            elif has_batch_retrieval:
                retrieval_reference = {
                    "source": "answer_batch_manifest",
                    "manifest_path": answer_reference["manifest_path"],
                    "request_id": answer_reference["request_id"],
                    "prepared_query_key": "prepared_query",
                }
            else:
                retrieval_reference = {"source": "none"}
            query_detail = {
                "context_id": (
                    context_by_result.get(id(result_object))
                    if result_object is not None
                    else None
                ),
                "query_id": result.get("query_id", ""),
                "query_type": result.get("query_type", ""),
                "question": result.get("question", ""),
                "expected_answer": result.get("expected_answer", ""),
                "model_output": result.get("model_output", ""),
                "score": result.get("score"),
                "is_correct": result.get("is_correct"),
                "evaluation_status": details.get("evaluation_status", "scored"),
                "retrieved_count": result.get("retrieved_count", 0),
                "retrieved_memory_ids": memory_ids,
                "retrieval_reference": retrieval_reference,
                "query_time": result.get("query_time", 0.0),
                "execution_references": query_artifact_references,
                "execution_usage": execution_usage,
                **({"planner": planner} if planner is not None and not compact_diagnostics else {}),
                "timing": {
                    "kind": (
                        (details.get("timing") or {}).get("query_time_kind")
                        if isinstance(details.get("timing"), dict)
                        and (details.get("timing") or {}).get("query_time_kind")
                        else ("per_request_latency_unavailable_for_batch"
                              if answer_usage.get("transport") == "batch"
                              else "end_to_end_local")
                    ),
                    "query_time_seconds": result.get("query_time", 0.0),
                    "answer_provider_duration_seconds": answer_usage.get(
                        "duration_seconds"
                    ),
                },
                "evaluation_details": {
                    key: value
                    for key, value in details.items()
                    if key not in {"artifact_references", "execution_usage", *( ("method_retrieval", "metric_groups") if compact_diagnostics else ())}
                },
            }
            if compact_diagnostics:
                quality = details.get("locomo_retrieval_quality") if report.dataset_name == "locomo" else (
                    (details.get("metric_groups", {}) or {}).get("retrieval_quality")
                )
                query_detail["retrieval_summary"] = _concise_retrieval_summary(
                    method_retrieval, quality, retrieval_reference, len(retrieved_memories),
                )
                # The canonical retrieval record retains the complete quality
                # payload; keep the readable answer index bounded.
                query_detail["evaluation_details"].pop("locomo_retrieval_quality", None)
            query_details.append(query_detail)

        by_context = {}
        for result in self._results:
            ctx_id = context_by_result.get(id(result))
            if ctx_id is not None:
                if ctx_id not in by_context:
                    by_context[ctx_id] = {
                        "total": 0,
                        "correct": 0,
                        "query_ids": [],
                    }
                by_context[ctx_id]["total"] += 1
                by_context[ctx_id]["correct"] += 1 if result.is_correct else 0
                by_context[ctx_id]["query_ids"].append(result.query_id)

        retrieval_records_path = None
        if retrieval_records:
            retrieval_records_path = output_dir / f"{prefix}_retrieval_records.json"
            memories_by_id: Dict[str, Dict[str, Any]] = {}
            native_unified_protocol = report.metadata.get("locomo_protocol") == "native_unified"
            for record in retrieval_records:
                memories = record.pop("retrieved_memories", [])
                memory_ids, memory_query_details = [], []
                for memory in memories if isinstance(memories, list) else []:
                    if not isinstance(memory, dict):
                        continue
                    memory_id = str(memory.get("memory_id", memory.get("id", "")))
                    if not memory_id:
                        continue
                    canonical, per_query = _split_retrieval_memory(memory)
                    existing = memories_by_id.get(memory_id)
                    if existing is None:
                        memories_by_id[memory_id] = canonical
                    elif existing != canonical:
                        memory_id = f"{memory_id}#{hashlib.sha256(json.dumps(canonical, sort_keys=True, default=str).encode('utf-8')).hexdigest()[:12]}"
                        memories_by_id.setdefault(memory_id, canonical)
                    memory_ids.append(memory_id)
                    memory_query_details.append(per_query)
                record["retrieved_memory_ids"] = memory_ids
                record["retrieved_memory_details"] = memory_query_details
                diagnostics = record.get("method_retrieval", {})
                compact_legacy_diagnostics = (
                    isinstance(diagnostics, dict)
                    and diagnostics.get("retrieval_diagnostics_level") == "compact"
                )
                if (
                    not native_unified_protocol
                    and compact_legacy_diagnostics
                    and diagnostics.get("retrieval_record_schema_version") is None
                ):
                    # Older MemFolio readers inspect this text-free view
                    # directly. The ID dictionary remains authoritative.
                    record["retrieved_memories"] = [
                        _compact_retrieval_memory(memory)
                        for memory in memories
                        if isinstance(memory, dict)
                    ]
                elif (
                    not native_unified_protocol
                    and memory_ids
                    and not compact_legacy_diagnostics
                ):
                    # Keep legacy non-compact artifacts byte-for-byte useful
                    # to downstream scripts that predate the ID dictionary.
                    record["retrieved_memories"] = memories
                # Keep the legacy empty-list shape for retrieval-only misses.
                # Nonempty records use the schema-7 ID/dictionary projection.
                if not memory_ids:
                    record["retrieved_memories"] = []
            compact_records = _encode_schema8_records(retrieval_records)
            retrieval_data = {
                "format": (
                    "memorybench.query_retrieval_records"
                    if report.dataset_name == "locomo"
                    else "medmemorybench.query_retrieval_records"
                ),
                "version": RETRIEVAL_RECORDS_SCHEMA_VERSION,
                "record_schema_version": RETRIEVAL_RECORDS_SCHEMA_VERSION,
                "method_name": report.method_name,
                "model_name": report.model_name,
                "dataset_name": report.dataset_name,
                "memories_by_id": dict(sorted(memories_by_id.items())),
                **compact_records,
            }
            # Retrieval records are machine-facing and deliberately minified;
            # query answers remain the readable artifact.
            _dump_json_atomic(retrieval_records_path, retrieval_data, indent=None)
            self._persistence_boundary("retrieval_records")
            raw_budget = next((
                diagnostic.get("raw_evidence_token_budget")
                for record in retrieval_records
                for diagnostic in [record.get("method_retrieval", {})]
                if isinstance(diagnostic, dict) and diagnostic.get("raw_evidence_token_budget") is not None
            ), None)
            self._last_context_efficiency_summary = _context_efficiency_summary(
                retrieval_records, raw_budget
            )
            self._last_context_efficiency_summary["raw_evidence_rendering"].update(renderer_totals)

        execution_summary = {
            "total_queries": len(query_details),
            "total_query_time": sum(q["query_time"] for q in query_details),
            "avg_query_time": (
                sum(q["query_time"] for q in query_details) / len(query_details)
                if query_details else 0.0
            ),
            "avg_retrieved_count": (
                sum(q["retrieved_count"] for q in query_details) / len(query_details)
                if query_details else 0.0
            ),
        }
        if report.dataset_name == "locomo":
            if (report.metadata.get("stage_usage") or {}).get("batch_stages"):
                execution_summary.update({
                    "query_time_kind": "per_request_latency_unavailable_for_batch",
                    "total_query_time": None,
                    "avg_query_time": None,
                })
        efficiency = _efficiency_with_timing_semantics(report)
        for key in ("query_time_kind", "stage_wall_time_seconds", "batch_stage_count"):
            if key in efficiency:
                execution_summary[key] = efficiency[key]
        stage_usage = report.metadata.get("stage_usage", {})
        batch_jobs = []
        if isinstance(stage_usage, dict):
            for batch_stage in stage_usage.get("batch_stages", []):
                if isinstance(batch_stage, dict):
                    batch_jobs.append({
                        key: value
                        for key, value in batch_stage.items()
                        if key != "token_usage"
                    })

        query_answer_data = {
            "format": (
                "memorybench.query_answers"
                if report.dataset_name == "locomo"
                else "medmemorybench.query_answers"
            ),
            # Version 5 adds explicit LoCoMo stage timing semantics.
            "version": 5 if report.dataset_name == "locomo" else 3,
            "method_name": report.method_name,
            "model_name": report.model_name,
            "dataset_name": report.dataset_name,
            "execution_summary": execution_summary,
            "llm_usage": _usage_for_phases(
                report.metadata.get("llm_usage", {}), ("query", "judge")
            ),
            "artifact_references": artifact_references,
            "batch_jobs": batch_jobs,
            "retrieval_records_path": (
                retrieval_records_path.name if retrieval_records_path is not None else None
            ),
            "by_context": by_context,
            "queries": query_details,
        }
        for key in ("prompt_protocol", "query_type_aware_prompting"):
            if key in report.metadata:
                query_answer_data[key] = report.metadata[key]

        # Query answers are the human-facing index into compact retrieval
        # records, so keep their summary-first streaming output readable.
        _dump_json_atomic(filepath, query_answer_data, indent=2)

        return filepath

    def finalize_context_efficiency_summary(
        self,
        result_path: Path,
        artifact_paths: Dict[str, Path],
    ) -> None:
        """Atomically add final artifact sizes after sibling artifacts are durable."""
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("Cannot finalize context efficiency summary") from exc
        summary = result.get("context_efficiency_summary")
        if not isinstance(summary, dict):
            return
        sizes = {
            name: path.stat().st_size
            for name, path in artifact_paths.items()
            if path.is_file()
        }
        # The result size can affect only its decimal representation; write
        # until that self-reference is stable (normally two passes).
        for _ in range(3):
            summary["artifact_byte_sizes"] = dict(sorted(sizes.items()))
            result["context_efficiency_summary"] = summary
            _dump_json_atomic(result_path, result)
            current_size = result_path.stat().st_size
            if sizes.get("result") == current_size:
                break
            sizes["result"] = current_size
        known_paths = {
            path.resolve(): name for name, path in artifact_paths.items() if path.is_file()
        }
        entries, seen = [], set()
        run_dir = result_path.parent
        for path in sorted((item for item in run_dir.rglob("*") if item.is_file()), key=str):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            label = _artifact_role(known_paths.get(resolved), path)
            entries.append({
                "label": label,
                "path": str(path.relative_to(run_dir)),
                "bytes": path.stat().st_size,
            })
        total = sum(entry["bytes"] for entry in entries)
        legacy_total = sum(sizes.values())
        summary["artifact_byte_sizes"] = dict(sorted(sizes.items()))
        immutable_labels = {
            "result", "query_answer", "retrieval_records", "checkpoint",
            "finalized_journal", "batch_manifest", "memory_build",
        }
        immutable_entries = [entry for entry in entries if entry["label"] in immutable_labels]
        live_entries = [entry for entry in entries if entry["label"] not in immutable_labels]
        external_inputs = external_outputs = 0
        known_external_inputs = known_external_outputs = 0
        remote_references = []
        for path in run_dir.rglob("*manifest*.json"):
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for stage in (manifest.get("jobs") or {}).values():
                if not isinstance(stage, dict):
                    continue
                if stage.get("input_bytes") is not None:
                    external_inputs += int(stage["input_bytes"] or 0)
                    known_external_inputs += 1
                if stage.get("output_bytes") is not None:
                    external_outputs += int(stage["output_bytes"] or 0)
                    known_external_outputs += 1
                for key in ("input_uri", "output_uri", "remote_input_reference", "remote_output_reference"):
                    if stage.get(key):
                        remote_references.append(str(stage[key]))
        summary["complete_run_footprint"] = {
            "version": 1,
            "legacy_evaluation_artifact_subtotal_bytes": legacy_total,
            "legacy_evaluation_artifact_subtotal_readable": _readable_bytes(legacy_total),
            "total_bytes": total,
            "total_readable": _readable_bytes(total),
            "files": entries,
        }
        summary["footprint_accounting"] = {
            "version": 2,
            "finalized_local_artifacts": {
                "bytes": sum(entry["bytes"] for entry in immutable_entries),
                "files": immutable_entries,
            },
            "live_local_files_snapshot": {
                "measured_at": datetime.now().isoformat(),
                "files": [
                    {**entry, "mtime_ns": (run_dir / entry["path"]).stat().st_mtime_ns}
                    for entry in live_entries
                ],
                "bytes": sum(entry["bytes"] for entry in live_entries),
                "label": "snapshot; live files can change after measurement",
            },
            "external_batch_io_bytes": {
                "input_bytes": external_inputs if known_external_inputs else None,
                "output_bytes": external_outputs if known_external_outputs else None,
                "remote_references": sorted(set(remote_references)),
            },
            "deduplicated_local_subtotal_bytes": total,
            "combined_accounting_total_bytes": (
                total + external_inputs + external_outputs
                if known_external_inputs and known_external_outputs else None
            ),
        }
        result["context_efficiency_summary"] = summary
        for _ in range(3):
            _dump_json_atomic(result_path, result)
            current_size = result_path.stat().st_size
            result_entry = next((entry for entry in entries if entry["path"] == result_path.name), None)
            if result_entry is None or result_entry["bytes"] == current_size:
                break
            delta = current_size - result_entry["bytes"]
            total += delta
            legacy_total += delta
            result_entry["bytes"] = current_size
            sizes["result"] = current_size
            summary["artifact_byte_sizes"] = dict(sorted(sizes.items()))
            summary["complete_run_footprint"]["legacy_evaluation_artifact_subtotal_bytes"] = legacy_total
            summary["complete_run_footprint"]["legacy_evaluation_artifact_subtotal_readable"] = _readable_bytes(legacy_total)
            summary["complete_run_footprint"]["total_bytes"] = total
            summary["complete_run_footprint"]["total_readable"] = _readable_bytes(total)

    @staticmethod
    def _get_method_subdir(method_name: str, model_name: str) -> str:
        """Generate method subdirectory name."""
        safe_method = method_name.replace("/", "-").replace("\\", "-")
        safe_model = model_name.replace("/", "-").replace("\\", "-")
        return f"{safe_method}_{safe_model}"

    def save_report(self, report: EvaluationReport, output_dir: Path) -> Path:
        """Save evaluation report (backward compatible method)."""
        memory_build_logs = report.metadata.get("memory_build_logs", [])
        result_path, _, _ = self.save_reports(report, output_dir, memory_build_logs)
        if result_path is None:
            raise RuntimeError("Result report was not written")
        return result_path

    def clear(self) -> None:
        self._results.clear()
        self._results_by_context.clear()
        self.last_api_failure_path = None


def generate_comparison_report(
    reports: List[EvaluationReport],
    output_dir: Path,
) -> Path:
    """Generate multi-method comparison report."""
    comparison = {
        "generated_at": datetime.now().isoformat(),
        "methods": [],
    }

    for report in reports:
        comparison["methods"].append({
            "method_name": report.method_name,
            "model_name": report.model_name,
            "dataset_name": report.dataset_name,
            "duration_seconds": report.duration_seconds,
            "true_duration_seconds": _true_duration_seconds(report),
            "summary": report.summary,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = output_dir / f"comparison_{timestamp}.json"

    with open(filepath, "w", encoding="utf-8") as f:
        dump_json_artifact(comparison, f)

    return filepath
def _compact_retrieval_memory(memory: Any) -> Any:
    """Retain join and metric fields while dropping rendered memory text."""
    if not isinstance(memory, dict):
        return memory
    compact = dict(memory)
    text = compact.pop("memory", None)
    if isinstance(text, str):
        compact["memory_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return compact


_QUERY_SPECIFIC_MEMORY_FIELDS = {
    "dense_score", "fusion_score", "ppr_score", "final_score", "selection_score",
    "temporal_score", "temporal_match_type", "selection_rank", "presentation_rank",
    "selected_rank", "included_in_context", "selected_provenance_evidence",
    "included_provenance_evidence", "episode_evidence_turn_ids", "planner_retrieval",
    "planner_channel_retrieval", "planner_added_to_final", "planner_request_indices",
    "planner_channel_support_count", "planner_fusion_score",
}


def _split_retrieval_memory(memory: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Separate immutable memory data from query-local scores and visibility."""
    canonical = {key: value for key, value in memory.items() if key not in _QUERY_SPECIFIC_MEMORY_FIELDS}
    details = {key: value for key, value in memory.items() if key in _QUERY_SPECIFIC_MEMORY_FIELDS}
    return canonical, details


def resolve_retrieval_records(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return a compatibility view with ordered full retrieval memories."""
    records = payload.get("records", [])
    dictionary = payload.get("memories_by_id", {})
    shared_selected_ids = payload.get("selected_memory_ids")
    detail_columns = payload.get("memory_detail_columns", [])
    detail_defaults = payload.get("memory_detail_defaults", {})
    route_dictionary = payload.get("route_dictionary", [])
    retrieval_defaults = payload.get("retrieval_defaults", {})
    schema_version = payload.get("record_schema_version", payload.get("version"))
    is_schema8 = schema_version == 8
    if not isinstance(records, list):
        return []
    if not isinstance(dictionary, dict):
        dictionary = {}
    resolved = []
    for record in records:
        if not isinstance(record, dict):
            continue
        row = dict(record)
        if "retrieved_memory_ids" not in row and isinstance(shared_selected_ids, list):
            row["retrieved_memory_ids"] = list(shared_selected_ids)
        # Schema-8's dictionary is canonical even when a legacy-compatible
        # inline projection is present. This restores full text and query-local
        # scores without trusting a deliberately compact display projection.
        if isinstance(row.get("retrieved_memory_ids"), list) and dictionary:
            details = row.get("retrieved_memory_details", [])
            memories = []
            for index, memory_id in enumerate(row["retrieved_memory_ids"]):
                memory = dictionary.get(str(memory_id))
                if not isinstance(memory, dict):
                    continue
                restored = dict(memory)
                detail = details[index] if isinstance(details, list) and index < len(details) else None
                if isinstance(detail, dict):
                    restored.update(detail)
                elif isinstance(detail, list) and isinstance(detail_columns, list):
                    hydrated = dict(detail_defaults) if isinstance(detail_defaults, dict) else {}
                    for pair in detail:
                        if not isinstance(pair, list) or len(pair) != 2:
                            continue
                        column, value = pair
                        if isinstance(column, int) and 0 <= column < len(detail_columns):
                            hydrated[str(detail_columns[column])] = value
                    restored.update(hydrated)
                memories.append(restored)
            row["retrieved_memories"] = memories
        diagnostics = row.get("method_retrieval")
        if isinstance(diagnostics, dict):
            diagnostics = dict(diagnostics)
            if is_schema8 and isinstance(retrieval_defaults, dict):
                for key, value in retrieval_defaults.items():
                    if key != "complete_rendered_line":
                        diagnostics.setdefault(key, value)
            canonical_ids = row.get("retrieved_memory_ids")
            if isinstance(canonical_ids, list):
                # Schema 7 omits only exact duplicates; legacy consumers still
                # receive both fields in the compatibility projection.
                diagnostics.setdefault("selected_ids", list(canonical_ids))
                diagnostics.setdefault("included_ids", list(canonical_ids))
        if isinstance(diagnostics, dict) and isinstance(diagnostics.get("final_visible_turn_ledger"), list):
            ledger = diagnostics["final_visible_turn_ledger"]
            if ledger and isinstance(ledger[0], list) and isinstance(route_dictionary, list):
                hydrated_diagnostics = diagnostics
                hydrated_diagnostics["final_visible_turn_ledger"] = [
                    {
                        "episode_id": entry[0] if len(entry) > 0 else None,
                        "turn_id": entry[1] if len(entry) > 1 else None,
                        "routes": [
                            str(route) for bit, route in enumerate(route_dictionary)
                            if len(entry) > 2 and isinstance(entry[2], int) and entry[2] & (1 << bit)
                        ],
                        **({"source_session_id": entry[3]} if len(entry) > 3 and entry[3] is not None else {}),
                        **({"complete_rendered_line": entry[4]} if len(entry) > 4 else (
                            {"complete_rendered_line": retrieval_defaults.get("complete_rendered_line", True)}
                            if is_schema8 and isinstance(retrieval_defaults, dict) else {}
                        )),
                    }
                    for entry in ledger
                    if isinstance(entry, list)
                ]
                row["method_retrieval"] = hydrated_diagnostics
            else:
                row["method_retrieval"] = diagnostics
        elif isinstance(diagnostics, dict):
            row["method_retrieval"] = diagnostics
        resolved.append(row)
    return resolved
