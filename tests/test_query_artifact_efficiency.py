"""Focused contracts for compact query artifacts and final efficiency telemetry."""

import json

from metrics import MetricResult
from src.result import EvaluationReport, ResultCollector


def _result(query_id, diagnostics):
    return MetricResult(
        query_id=query_id,
        query_type="single_hop",
        score=1.0,
        is_correct=True,
        model_output="answer",
        expected_answer="answer",
        retrieved_count=1,
        retrieved_memories=[{
            "id": f"memory-{query_id}", "type": "state_claim",
            "memory": "duplicated rendered memory " * 100,
        }],
        details={"method_retrieval": diagnostics},
    )


def test_context_efficiency_summary_uses_written_compact_diagnostics_and_sizes(tmp_path):
    collector = ResultCollector()
    common = {
        "retrieval_diagnostics_level": "compact",
        "retrieval_record_schema_version": 7,
        "raw_evidence_token_budget": 100,
        "selected_ids": ["one"],
        "included_ids": ["one"],
        "answer_context_sha256": "a" * 64,
        "raw_evidence_context_sha256": "b" * 64,
        "raw_evidence_rendered_turn_keys_sha256": "c" * 64,
        "final_visible_turn_ledger": [{"episode_id": "e", "turn_id": "t", "routes": ["direct_turn"]}],
    }
    first = _result("q1", {
        **common, "included_context_tokens": 10, "selected_context_tokens": 20,
        "structured_scaffold_token_count": 3, "raw_evidence_token_count": 6,
        "residual_source_tokens_after_expansion": 1,
        "presentation_source_tokens_before_expansion": 8,
        "net_source_representation_token_delta": -1,
        "raw_evidence_anchor_fallback_turn_count": 2,
        "answer_visible_anchor_missing_count": 0,
        "duplicate_source_turns_omitted_count": 3,
        "estimated_duplicate_excerpt_tokens_removed": 9,
        "context_truncated": False, "final_context_truncated_source_block_count": 0,
        "answer_visible_distinct_source_turn_count": 1,
    })
    second = _result("q2", {
        **common, "included_context_tokens": 30, "selected_context_tokens": 40,
        "structured_scaffold_token_count": 5, "raw_evidence_token_count": 20,
        "residual_source_tokens_after_expansion": 2,
        "presentation_source_tokens_before_expansion": 12,
        "raw_evidence_anchor_fallback_turn_count": 0,
        "answer_visible_anchor_missing_count": 1,
        "duplicate_source_turns_omitted_count": 1,
        "estimated_duplicate_excerpt_tokens_removed": 4,
        "context_truncated": True, "final_context_truncated_source_block_count": 1,
        "answer_visible_distinct_source_turn_count": 2,
    })
    for index, result in enumerate((first, second), 1):
        collector.add_result(result, context_id=index)
    report = EvaluationReport(
        method_name="memfolio", model_name="model", dataset_name="locomo",
        start_time="start", end_time="end", duration_seconds=1.0,
        summary={"total": 2}, detailed_results=[first.to_dict(), second.to_dict()], metadata={},
    )
    result_path, _, query_path = collector.save_reports(report, tmp_path, [], include_memory_build=False)
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    summary = payload["context_efficiency_summary"]
    assert summary["included_context_tokens"] == {
        "unit": "tokens", "coverage_count": 2, "sum": 40.0, "mean": 20.0,
        "p50": 10.0, "p95": 30.0, "maximum": 30.0,
    }
    assert summary["selected_context_tokens"]["p95"] == 40.0
    assert summary["net_source_representation_token_delta"]["coverage_count"] == 1
    assert summary["fallback_anchor_turns"] == 2
    assert summary["queries_with_missing_visible_anchors"] == 1
    assert summary["raw_budget_utilization"]["total_utilization"] == 0.13
    assert summary["artifact_byte_sizes"]["result"] == result_path.stat().st_size
    assert summary["artifact_byte_sizes"]["query_answer"] == query_path.stat().st_size
    records_path = query_path.with_name(query_path.name.replace("_query_answer.json", "_retrieval_records.json"))
    assert summary["artifact_byte_sizes"]["retrieval_records"] == records_path.stat().st_size
    retrieval_payload = json.loads(records_path.read_text(encoding="utf-8"))
    record = retrieval_payload["records"][0]
    assert "retrieved_memories" not in record
    assert "memory" not in retrieval_payload["memories_by_id"]["memory-q1"]
    assert record["method_retrieval"]["final_visible_turn_ledger"] == [
        ["e", "t", 1, None]
    ]


def test_compact_projection_reduces_verbose_synthetic_audit_without_changing_hashes(tmp_path):
    def write(level):
        collector = ResultCollector()
        diagnostics = {
            "retrieval_diagnostics_level": level,
            "retrieval_record_schema_version": 7,
            "selected_ids": ["claim-1"], "included_ids": ["claim-1"],
            "answer_context_sha256": "a" * 64, "raw_evidence_context_sha256": "b" * 64,
            "raw_evidence_rendered_turn_keys_sha256": "c" * 64,
            "final_visible_turn_ledger": [{"episode_id": "e", "turn_id": "t", "routes": ["claim_provenance"], "line": "x" * 1000}],
            "retrieval_stage_candidates": [{"memory": "x" * 20000}],
            "raw_evidence_resolved_anchors": [{"line": "x" * 20000}],
        }
        result = _result("q", diagnostics)
        collector.add_result(result, context_id="ctx")
        report = EvaluationReport("memfolio", "model", "locomo", "s", "e", 1.0, {"total": 1}, [result.to_dict()])
        _, _, query_path = collector.save_reports(report, tmp_path / level, [], include_memory_build=False)
        return query_path.with_name(query_path.name.replace("_query_answer.json", "_retrieval_records.json"))

    full, compact = write("full"), write("compact")
    assert compact.stat().st_size <= full.stat().st_size * 0.40
    compact_record = json.loads(compact.read_text(encoding="utf-8"))["records"][0]["method_retrieval"]
    assert compact_record["answer_context_sha256"] == "a" * 64
    assert "retrieval_stage_candidates" not in compact_record
