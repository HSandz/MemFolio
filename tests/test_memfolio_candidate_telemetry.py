import json
import math
from types import SimpleNamespace

import pytest

from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator
from methods.base import MemoryBuildResult
from methods.memfolio.compiler import (
    CANDIDATE_GATE_SAMPLE_LIMIT,
    StateCompiler,
    empty_candidate_gate_telemetry,
    lexical_overlap_histogram_bin,
    margin_histogram_bin,
    merge_candidate_gate_telemetry,
    normalized_state_slot_tokens,
    record_candidate_gate_decision,
    similarity_histogram_bin,
    state_slot_overlap_features,
)
from methods.memfolio.schemas import Claim, EvidenceRef
from methods.memfolio.store import MemFolioStore
from methods.memfolio_agent import MemFolioAgent


class Embedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


def _state_claim(claim_id, slot, value, session):
    return Claim(
        claim_id, "User", "primary_user", slot, value,
        persistence="state", state_slot=slot,
        evidence=[EvidenceRef(session, session, ["t1"])],
    )


class _DecisionLLM:
    def __init__(self, operation="NEW", relation="uncertain", same_dimension=False, matched="null", same_episode_relation="none"):
        self.operation = operation
        self.relation = relation
        self.same_dimension = same_dimension
        self.matched = matched
        self.same_episode_relation = same_episode_relation
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(content=(
            '{"matched_claim_id":' + self.matched
            + ',"operation":"' + self.operation
            + '","same_state_dimension":' + str(self.same_dimension).lower()
            + ',"state_value_relation":"' + self.relation
            + '","same_episode_relation":"' + self.same_episode_relation
            + '","confidence":1.0,"rationale":"test"}'
        ))


def test_no_candidate_trace_is_direct_new_without_classifier_call():
    store = MemFolioStore("p")
    llm = _DecisionLLM()
    compiler = StateCompiler(store, Embedder(), llm, min_similarity=0.45)

    result = compiler.apply(
        _state_claim("NEW", "work_location", "remote", "s1"),
        "s1", [1.0, 0.0], [1.0, 0.0],
    )

    trace = result.candidate_gate_trace
    assert result.operation == "NEW"
    assert llm.calls == compiler.update_llm_calls == 0
    assert trace["classifier_called"] is False
    assert trace["candidate_no_match"] is True
    assert trace["eligible_candidate_count"] == 0
    assert trace["selected_candidate_count"] == 0
    assert trace["top_slot_similarity"] is None
    assert trace["top_full_claim_similarity"] is None
    assert trace["final_operation"] == "NEW"
    assert trace["same_state_dimension"] is None
    assert trace["state_value_relation"] is None
    assert trace["top_candidate_slot_similarity"] is None
    assert trace["top_candidate_full_claim_similarity"] is None
    assert trace["second_candidate_slot_similarity"] is None
    assert trace["slot_similarity_margin"] is None
    assert trace["slot_shared_token_count"] is None
    assert trace["slot_token_jaccard"] is None
    assert trace["slot_token_containment"] is None


def test_exact_slot_bypass_is_reported_without_changing_classifier_path():
    store = MemFolioStore("p")
    old = _state_claim("OLD", "work_location", "office", "s0")
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    old_second = _state_claim("OLD2", "work_location", "hybrid", "s0")
    store.add_claim(old_second, [0.0, 1.0], [1.0, 0.0])
    semantic = _state_claim("SEMANTIC", "work_schedule", "night shifts", "s0")
    store.add_claim(semantic, [0.0, 1.0], [0.6, 0.8])
    llm = _DecisionLLM()
    compiler = StateCompiler(store, Embedder(), llm, min_similarity=0.45)

    result = compiler.apply(
        _state_claim("NEW", "work_location", "remote", "s1"),
        "s1", [0.0, 1.0], [0.0, 1.0],
    )

    trace = result.candidate_gate_trace
    assert result.operation == "NEW"
    assert llm.calls == 1
    assert trace["exact_slot_match_present"] is True
    assert trace["eligible_candidate_count"] == 3
    assert trace["selected_candidate_count"] == 3
    # The global maximum belongs to a non-exact candidate; candidate-aligned
    # values still refer to the first exact candidate in the established sort.
    assert trace["top_slot_similarity"] == pytest.approx(0.8)
    assert trace["top_candidate_slot_similarity"] == pytest.approx(0.0)
    assert trace["top_candidate_full_claim_similarity"] == pytest.approx(1.0)
    assert trace["slot_similarity_margin"] is None
    assert trace["second_candidate_slot_similarity"] == 0.0
    assert trace["classifier_called"] is True


def test_candidate_aligned_scores_and_second_candidate_margin_use_existing_sort():
    store = MemFolioStore("p")
    first = _state_claim("FIRST", "contact_method", "email", "s0")
    second = _state_claim("SECOND", "contact_channel", "phone", "s0")
    store.add_claim(first, [0.4, math.sqrt(1 - 0.4 ** 2)], [0.8, 0.6])
    store.add_claim(
        second, [0.95, math.sqrt(1 - 0.95 ** 2)],
        [0.72, math.sqrt(1 - 0.72 ** 2)],
    )
    llm = _DecisionLLM()
    compiler = StateCompiler(store, Embedder(), llm, min_similarity=0.45)

    result = compiler.apply(
        _state_claim("NEW", "preferred_contact_method", "text message", "s1"),
        "s1", [1.0, 0.0], [1.0, 0.0],
    )
    trace = result.candidate_gate_trace

    assert trace["eligible_candidate_count"] == 2
    assert trace["selected_candidate_count"] == 2
    assert trace["top_candidate_slot_similarity"] == pytest.approx(0.8)
    assert trace["top_candidate_full_claim_similarity"] == pytest.approx(0.4)
    # The second candidate has a higher full-claim score, but v2 keeps both
    # top-candidate scores aligned to the first item in the existing sort.
    assert trace["second_candidate_slot_similarity"] == pytest.approx(0.72)
    assert trace["second_candidate_full_claim_similarity"] == pytest.approx(0.95)
    assert trace["slot_similarity_margin"] == pytest.approx(0.08)
    assert trace["slot_shared_token_count"] == 2
    assert trace["slot_token_jaccard"] == pytest.approx(2 / 3)
    assert trace["slot_token_containment"] == pytest.approx(1.0)


def test_single_semantic_candidate_has_null_second_similarity_and_margin():
    store = MemFolioStore("p")
    old = _state_claim("OLD", "contact_method", "email", "s0")
    store.add_claim(old, [1.0, 0.0], [0.8, 0.6])
    compiler = StateCompiler(store, Embedder(), _DecisionLLM(), min_similarity=0.45)

    result = compiler.apply(
        _state_claim("NEW", "preferred_contact_method", "phone", "s1"),
        "s1", [0.0, 1.0], [1.0, 0.0],
    )

    assert result.candidate_gate_trace["eligible_candidate_count"] == 1
    assert result.candidate_gate_trace["second_candidate_slot_similarity"] is None
    assert result.candidate_gate_trace["slot_similarity_margin"] is None


def test_slot_token_overlap_is_deterministic_and_handles_empty_denominators():
    assert normalized_state_slot_tokens("preferred_contact_method") == frozenset({
        "preferred", "contact", "method",
    })
    assert normalized_state_slot_tokens("contact_method") == frozenset({
        "contact", "method",
    })
    assert state_slot_overlap_features(
        "preferred_contact_method", "contact_method",
    ) == {
        "slot_shared_token_count": 2,
        "slot_token_jaccard": pytest.approx(2 / 3),
        "slot_token_containment": pytest.approx(1.0),
    }
    assert state_slot_overlap_features("home_city", "work_schedule") == {
        "slot_shared_token_count": 0,
        "slot_token_jaccard": 0.0,
        "slot_token_containment": 0.0,
    }
    assert state_slot_overlap_features("___", "") == {
        "slot_shared_token_count": 0,
        "slot_token_jaccard": None,
        "slot_token_containment": None,
    }


def test_classifier_new_trace_keeps_raw_candidate_similarities_and_outcome_bucket():
    store = MemFolioStore("p")
    old = _state_claim("OLD", "employer", "Acme", "s0")
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    llm = _DecisionLLM()
    compiler = StateCompiler(store, Embedder(), llm, min_similarity=0.45)

    result = compiler.apply(
        _state_claim("NEW", "workplace", "home office", "s1"),
        "s1", [0.8, 0.6], [0.6, 0.8],
    )
    trace = result.candidate_gate_trace
    aggregate = empty_candidate_gate_telemetry()
    record_candidate_gate_decision(aggregate, trace)

    assert result.operation == "NEW"
    assert llm.calls == 1
    assert compiler.update_repair_calls == 0
    assert trace["top_slot_similarity"] == 0.6
    assert trace["top_full_claim_similarity"] == 0.8
    assert trace["same_state_dimension"] is False
    assert trace["state_value_relation"] == "uncertain"
    new_bucket = aggregate["by_operation"]["NEW"]
    assert new_bucket["classifier_called_count"] == 1
    assert new_bucket["same_state_dimension_false"] == 1
    assert new_bucket["state_value_relation_counts"]["uncertain"] == 1
    assert new_bucket["top_slot_similarity_histogram"]["0.60-0.65"] == 1
    assert new_bucket["top_full_claim_similarity_histogram"]["0.80-0.85"] == 1


def test_useful_refine_outcome_is_recorded_in_its_own_similarity_bucket():
    store = MemFolioStore("p")
    old = _state_claim("OLD", "contact_channel", "email", "s0")
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    llm = _DecisionLLM(
        operation="REFINE", relation="refinement", same_dimension=True,
        matched=json.dumps(old.code),
    )
    compiler = StateCompiler(store, Embedder(), llm, min_similarity=0.45)

    result = compiler.apply(
        _state_claim("NEW", "contact_channel", "work email", "s1"),
        "s1", [0.8, 0.6], [0.6, 0.8],
    )
    aggregate = empty_candidate_gate_telemetry()
    record_candidate_gate_decision(aggregate, result.candidate_gate_trace)

    assert result.operation == "REFINE"
    assert old.status == "refined"
    refine_bucket = aggregate["by_operation"]["REFINE"]
    assert refine_bucket["count"] == 1
    assert refine_bucket["exact_slot_match_count"] == 1
    assert refine_bucket["same_state_dimension_true"] == 1
    assert refine_bucket["state_value_relation_counts"]["refinement"] == 1
    assert refine_bucket["top_slot_similarity_histogram"]["0.60-0.65"] == 1


def test_trace_uses_final_operation_after_existing_transition_guard():
    store = MemFolioStore("p")
    old = _state_claim("OLD", "work_location", "office", "s1")
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    llm = _DecisionLLM(
        operation="SUPERSEDE", relation="changed", same_dimension=True,
        matched=json.dumps(old.code),
    )
    compiler = StateCompiler(store, Embedder(), llm, min_similarity=0.45)

    result = compiler.apply(
        _state_claim("NEW", "work_location", "remote", "s1"),
        "s1", [0.0, 1.0], [0.0, 1.0],
    )

    assert result.operation == "NEW"
    assert result.fallback_reason == "same_session_supersede_guard"
    assert result.candidate_gate_trace["final_operation"] == "NEW"
    assert result.candidate_gate_trace["same_state_dimension"] is True
    assert result.candidate_gate_trace["state_value_relation"] == "changed"


def test_similarity_histogram_bins_cover_boundaries_without_clamping():
    values = (0.449, 0.45, 0.50, 0.60, 0.95, 1.0)
    expected = (
        "<0.45", "0.45-0.50", "0.50-0.55", "0.60-0.65", ">=0.95", ">=0.95",
    )
    assert tuple(similarity_histogram_bin(value) for value in values) == expected

    aggregate = empty_candidate_gate_telemetry()
    for value in values:
        record_candidate_gate_decision(aggregate, {
            "exact_slot_match_present": False,
            "eligible_candidate_count": 1,
            "selected_candidate_count": 1,
            "top_slot_similarity": value,
            "top_full_claim_similarity": value,
            "classifier_called": True,
            "final_operation": "NEW",
            "same_state_dimension": False,
            "state_value_relation": "uncertain",
            "candidate_no_match": False,
        })
    histogram = aggregate["by_operation"]["NEW"]["top_slot_similarity_histogram"]
    assert sum(histogram.values()) == len(values)
    assert [histogram[label] for label in expected] == [1, 1, 1, 1, 2, 2]


def test_margin_and_lexical_histogram_boundaries_are_explicit():
    margins = (-0.001, 0.0, 0.019, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, None)
    expected_margins = (
        "<0.00", "0.00-0.02", "0.00-0.02", "0.02-0.05",
        "0.05-0.10", "0.10-0.15", "0.15-0.20", "0.20-0.30",
        ">=0.30", "null",
    )
    assert tuple(margin_histogram_bin(value) for value in margins) == expected_margins

    overlaps = (0.0, 0.001, 0.25, 0.50, 0.75, 0.999, 1.0, None)
    expected_overlaps = (
        "0", "(0,0.25)", "[0.25,0.50)", "[0.50,0.75)",
        "[0.75,1.00)", "[0.75,1.00)", "1.00", "null",
    )
    assert tuple(lexical_overlap_histogram_bin(value) for value in overlaps) == expected_overlaps


def _telemetry_trace(**overrides):
    trace = {
        "exact_slot_match_present": False,
        "eligible_candidate_count": 2,
        "selected_candidate_count": 2,
        "top_slot_similarity": 0.8,
        "top_full_claim_similarity": 0.4,
        "top_candidate_slot_similarity": 0.8,
        "top_candidate_full_claim_similarity": 0.4,
        "second_candidate_slot_similarity": 0.72,
        "second_candidate_full_claim_similarity": 0.95,
        "slot_similarity_margin": 0.08,
        "slot_shared_token_count": 0,
        "slot_token_jaccard": 0.0,
        "slot_token_containment": 0.0,
        "classifier_called": True,
        "final_operation": "NEW",
        "same_state_dimension": False,
        "state_value_relation": "uncertain",
        "candidate_no_match": False,
    }
    trace.update(overrides)
    return trace


def test_decision_classes_partition_queries_and_expose_class_feature_counts():
    telemetry = empty_candidate_gate_telemetry()
    decisions = (
        _telemetry_trace(
            eligible_candidate_count=0, selected_candidate_count=0,
            top_slot_similarity=None, top_full_claim_similarity=None,
            top_candidate_slot_similarity=None, top_candidate_full_claim_similarity=None,
            second_candidate_slot_similarity=None, second_candidate_full_claim_similarity=None,
            slot_similarity_margin=None, slot_shared_token_count=None,
            slot_token_jaccard=None, slot_token_containment=None,
            classifier_called=False, final_operation="NEW",
            same_state_dimension=None, state_value_relation=None, candidate_no_match=True,
        ),
        _telemetry_trace(),
        _telemetry_trace(
            final_operation="NEW", same_state_dimension=True,
            state_value_relation="changed",
        ),
        _telemetry_trace(
            final_operation="REFINE", same_state_dimension=True,
            state_value_relation="refinement", exact_slot_match_present=True,
            slot_similarity_margin=None,
        ),
    )
    for trace in decisions:
        record_candidate_gate_decision(telemetry, trace)

    assert telemetry["decision_class_counts"] == {
        "direct_new": 1,
        "obvious_different_dimension_new": 1,
        "other_classified_new": 1,
        "reconciliation": 1,
    }
    assert telemetry["direct_new_count"] == 1
    assert telemetry["obvious_different_dimension_new_count"] == 1
    assert telemetry["other_classified_new_count"] == 1
    assert telemetry["reconciliation_count"] == 1
    assert telemetry["query_count"] == sum(telemetry["decision_class_counts"].values())
    assert telemetry["query_count"] == (
        telemetry["classifier_call_count"] + telemetry["non_classifier_count"]
    )
    different_dimension = telemetry["by_decision_class"][
        "obvious_different_dimension_new"
    ]
    assert different_dimension["exact_slot_match_count"] == 0
    assert different_dimension["candidate_count_total"] == 2
    assert different_dimension["eligible_candidate_count_total"] == 2
    assert different_dimension["eligible_candidate_count_histogram"]["2"] == 1
    assert telemetry["by_operation"]["REFINE"]["count"] == 1


def test_joint_histograms_and_sparse_feature_cells_merge_deterministically():
    first = empty_candidate_gate_telemetry()
    second = empty_candidate_gate_telemetry()
    trace = _telemetry_trace()
    record_candidate_gate_decision(first, trace)
    record_candidate_gate_decision(second, trace)
    merge_candidate_gate_telemetry(first, second)

    assert first["joint_histograms"]["slot_x_full"][
        "obvious_different_dimension_new"
    ]["0.80-0.85|<0.45"] == 2
    assert first["joint_histograms"]["slot_x_margin"][
        "obvious_different_dimension_new"
    ]["0.80-0.85|0.05-0.10"] == 2
    assert first["joint_histograms"]["slot_x_jaccard"][
        "obvious_different_dimension_new"
    ]["0.80-0.85|0"] == 2
    assert first["feature_cells"] == [{
        "decision_class": "obvious_different_dimension_new",
        "exact_slot_match_present": False,
        "slot_similarity_bin": "0.80-0.85",
        "full_similarity_bin": "<0.45",
        "margin_bin": "0.05-0.10",
        "jaccard_bin": "0",
        "containment_bin": "0",
        "count": 2,
    }]
    assert sum(cell["count"] for cell in first["feature_cells"]) == first["query_count"]

    alternate = _telemetry_trace(eligible_candidate_count=1, selected_candidate_count=1)
    left = empty_candidate_gate_telemetry()
    right = empty_candidate_gate_telemetry()
    for item in (trace, alternate):
        record_candidate_gate_decision(left, item)
    for item in (alternate, trace):
        record_candidate_gate_decision(right, item)
    assert left["feature_cells"] == right["feature_cells"]
    assert len(left["feature_cells"]) == 1
    assert left["feature_cells"][0]["count"] == 2
    assert "eligible_candidate_count" not in left["feature_cells"][0]
    assert left["by_decision_class"]["obvious_different_dimension_new"][
        "eligible_candidate_count_histogram"
    ] == {"1": 1, "2": 1}

    legacy_v2 = empty_candidate_gate_telemetry()
    legacy_v2["feature_cells"] = [{
        "decision_class": "obvious_different_dimension_new",
        "exact_slot_match_present": False,
        "eligible_candidate_count": 4,
        "slot_similarity_bin": "0.80-0.85",
        "full_similarity_bin": "<0.45",
        "margin_bin": "0.05-0.10",
        "jaccard_bin": "0",
        "containment_bin": "0",
        "count": 1,
    }]
    clean = empty_candidate_gate_telemetry()
    merge_candidate_gate_telemetry(clean, legacy_v2)
    assert "eligible_candidate_count" not in clean["feature_cells"][0]


def test_schema_v1_telemetry_is_preserved_without_inventing_v2_features():
    legacy = {
        "schema_version": 1,
        "query_count": 7,
        "classifier_call_count": 6,
        "non_classifier_count": 1,
        "no_candidate_count": 1,
        "by_classifier_called": {"true": 6, "false": 1},
        "by_exact_slot_match_present": {"true": 2, "false": 5},
        "by_same_state_dimension": {"true": 1, "false": 5, "null": 1},
        "by_state_value_relation": {"uncertain": 5},
        "by_operation": {"NEW": {"count": 7}},
        "samples": [{"top_slot_similarity": 0.71}],
    }
    upgraded = empty_candidate_gate_telemetry()
    merge_candidate_gate_telemetry(upgraded, legacy)

    assert upgraded["schema_version"] == 2
    assert upgraded["feature_coverage_complete"] is False
    assert upgraded["legacy_v1_aggregates"] == [legacy]
    assert upgraded["query_count"] == 0
    assert upgraded["by_decision_class"]["obvious_different_dimension_new"]["count"] == 0
    assert upgraded["feature_cells"] == []


def test_telemetry_samples_are_deterministic_bounded_and_totals_reconcile():
    first = empty_candidate_gate_telemetry()
    second = empty_candidate_gate_telemetry()
    for index in range(CANDIDATE_GATE_SAMPLE_LIMIT + 1):
        no_candidate = index % 2 == 0
        trace = {
            "exact_slot_match_present": False,
            "eligible_candidate_count": 0 if no_candidate else 1,
            "selected_candidate_count": 0 if no_candidate else 1,
            "top_slot_similarity": None if no_candidate else index / 1000,
            "top_full_claim_similarity": None if no_candidate else index / 1000,
            "classifier_called": not no_candidate,
            "final_operation": "NEW",
            "same_state_dimension": None if no_candidate else False,
            "state_value_relation": None if no_candidate else "uncertain",
            "candidate_no_match": no_candidate,
        }
        record_candidate_gate_decision(first, trace)
        record_candidate_gate_decision(second, trace)

    assert first["query_count"] == CANDIDATE_GATE_SAMPLE_LIMIT + 1
    assert first["query_count"] == (
        first["classifier_call_count"] + first["non_classifier_count"]
    )
    assert first["classifier_call_count"] == 50
    assert first["non_classifier_count"] == 51
    assert first["no_candidate_count"] == 51
    assert len(first["samples"]) == CANDIDATE_GATE_SAMPLE_LIMIT
    assert first["samples"] == second["samples"]
    assert first["samples"][0]["candidate_no_match"] is True
    assert first["samples"][-1]["top_slot_similarity"] == 0.099


def test_build_result_exposes_reconciled_candidate_telemetry_and_existing_counters():
    class ExtractAndClassify:
        def chat(self, messages, **kwargs):
            body = messages[-1]["content"]
            if '"new_claim"' in body:
                return SimpleNamespace(content=(
                    '{"matched_claim_id":null,"operation":"NEW",'
                    '"same_state_dimension":false,"state_value_relation":"uncertain",'
                    '"same_episode_relation":"none","confidence":1,"rationale":"new"}'
                ))
            value = "Basic" if "first subscription" in body else "Pro"
            return SimpleNamespace(content=json.dumps({
                "episode_summary": value,
                "claims": [{
                    "subject": "User", "subject_id": "primary_user",
                    "predicate": "uses_plan", "state_slot": "subscription_tier",
                    "value": value, "persistence": "state",
                    "source_turn_ids": ["0"],
                }],
            }))

    llm = ExtractAndClassify()
    agent = MemFolioAgent(
        llm_client=llm, memory_llm_client=llm, embedding_client=Embedder(),
    )
    result = agent.memorize("", memory_items=[
        {"source_session_id": "s1", "source_turn_id": 0, "speaker": "User", "text": "first subscription"},
        {"source_session_id": "s2", "source_turn_id": 0, "speaker": "User", "text": "current subscription"},
    ])

    telemetry = result.extra["candidate_gate_telemetry"]
    assert telemetry["query_count"] == result.extra["state_candidate_queries"] == 2
    assert telemetry["classifier_call_count"] == result.extra["update_llm_calls"] == 1
    assert telemetry["non_classifier_count"] == 1
    assert telemetry["no_candidate_count"] == result.extra["state_candidate_no_match_count"] == 1
    assert telemetry["by_operation"]["NEW"]["count"] == result.extra["new_count"] == 2
    assert telemetry["by_operation"]["NEW"]["same_state_dimension_false"] == 1


def test_unit_and_report_metrics_merge_session_candidate_telemetry():
    session_results = []
    for operation, relation in (("NEW", "uncertain"), ("REFINE", "refinement")):
        session_gate = empty_candidate_gate_telemetry()
        record_candidate_gate_decision(session_gate, {
            "exact_slot_match_present": operation == "REFINE",
            "eligible_candidate_count": 1,
            "selected_candidate_count": 1,
            "top_slot_similarity": 0.6,
            "top_full_claim_similarity": 0.8,
            "classifier_called": True,
            "final_operation": operation,
            "same_state_dimension": operation == "REFINE",
            "state_value_relation": relation,
            "candidate_no_match": False,
        })
        session_results.append({
            "build_result": {"candidate_gate_telemetry": session_gate},
        })

    unit_gate = MedMemoryBenchEvaluator._candidate_gate_metrics_for_unit(session_results)
    assert unit_gate["query_count"] == 2
    assert unit_gate["classifier_call_count"] == 2
    assert unit_gate["by_operation"]["NEW"]["count"] == 1
    assert unit_gate["by_operation"]["REFINE"]["count"] == 1

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(
        method_name="memfolio", build_config={}, retrieval_config={},
    )
    report = evaluator._build_metrics_report(logs=[{
        "unit_id": 0,
        "context_id": 1,
        "session_count": 2,
        "build_metrics": {"candidate_gate_telemetry": unit_gate},
    }])
    assert report["candidate_gate_telemetry"]["query_count"] == 2
    assert report["candidate_gate_telemetry"]["by_operation"]["REFINE"]["count"] == 1


def test_legacy_v1_checkpoint_and_report_remain_readable_and_mark_incomplete():
    legacy = {
        "schema_version": 1,
        "query_count": 1,
        "classifier_call_count": 1,
        "non_classifier_count": 0,
        "no_candidate_count": 0,
        "by_classifier_called": {"true": 1, "false": 0},
        "by_exact_slot_match_present": {"true": 0, "false": 1},
        "by_same_state_dimension": {"true": 0, "false": 1, "null": 0},
        "by_state_value_relation": {"uncertain": 1},
        "by_operation": {"NEW": {"count": 1}},
        "samples": [],
    }
    fresh = empty_candidate_gate_telemetry()
    record_candidate_gate_decision(fresh, _telemetry_trace())
    mixed = MedMemoryBenchEvaluator._candidate_gate_metrics_for_unit([
        {"build_result": {"candidate_gate_telemetry": legacy}},
        {"build_result": {"candidate_gate_telemetry": fresh}},
    ])
    assert mixed["schema_version"] == 2
    assert mixed["query_count"] == 1
    assert mixed["feature_coverage_complete"] is False
    assert mixed["legacy_v1_aggregates"] == [legacy]

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(
        method_name="memfolio", build_config={}, retrieval_config={},
    )
    report = evaluator._build_metrics_report(logs=[{
        "unit_id": 0,
        "context_id": 1,
        "session_count": 1,
        "build_metrics": {"candidate_gate_telemetry": legacy},
    }])
    assert report["candidate_gate_telemetry"] == legacy
    assert report["candidate_gate_telemetry_coverage"][
        "v2_feature_coverage_complete"
    ] is False
    assert report["candidate_gate_telemetry_coverage"][
        "legacy_v1_aggregate_count"
    ] == 1
