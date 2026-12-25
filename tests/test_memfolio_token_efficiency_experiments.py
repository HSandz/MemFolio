"""Offline contracts for independent MemFolio token-efficiency ablations."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from benchmarks.medmemorybench.checkpoint import (
    compute_build_config_hash,
    compute_memory_query_compatibility_hash,
)
from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator
from methods.base import MemoryBuildResult
from methods.memfolio.compiler import (
    StateCompiler,
    empty_candidate_gate_telemetry,
    empty_classifier_payload_size_telemetry,
    record_classifier_payload_sizes,
    record_candidate_gate_decision,
)
from methods.memfolio.prompts import EXTRACTION_SYSTEM_PROMPT, UPDATE_SYSTEM_PROMPT
from methods.memfolio.schemas import Claim, Episode, EvidenceRef, TurnEvidence
from methods.memfolio.store import MemFolioStore
from methods.memfolio_agent import MemFolioAgent
from src.config import DatasetConfig, MethodConfig


ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "configs/method_config/memfolio_gpt-5.1.yaml"


class Embedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class PayloadLLM:
    def __init__(self, operation="NEW", matched_rank=None):
        self.operation = operation
        self.matched_rank = matched_rank
        self.messages = []
        self.payloads = []
        self.kwargs = []

    def chat(self, messages, **kwargs):
        self.messages.append(messages)
        self.kwargs.append(kwargs)
        payload = json.loads(messages[-1]["content"])
        self.payloads.append(payload)
        matched = None
        if self.matched_rank is not None:
            matched = payload["candidates"][self.matched_rank - 1]["claim"]["code"]
        operation = self.operation
        relation = "refinement" if operation == "REFINE" else "uncertain"
        same_dimension = operation == "REFINE"
        return SimpleNamespace(content=json.dumps({
            "matched_claim_id": matched,
            "operation": operation,
            "same_state_dimension": same_dimension,
            "state_value_relation": relation,
            "same_episode_relation": "none",
            "confidence": 1.0,
            "rationale": "offline fixture",
        }))


def _claim(claim_id, value, session, *, slot="contact_method", qualifiers=None):
    return Claim(
        claim_id=claim_id,
        subject="User",
        subject_key="primary_user",
        subject_id="primary_user",
        predicate=slot,
        state_slot=slot,
        value=value,
        qualifiers=qualifiers or {},
        persistence="state",
        evidence=[EvidenceRef(session, session, ["t1"])],
    )


def _candidate_store(count=3):
    store = MemFolioStore("persona")
    for index in range(count):
        old = _claim(f"candidate_{index}", f"method_{index}", f"session_{index}")
        store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    return store


@pytest.mark.parametrize(("rank", "expected_rank"), [(1, 1), (2, 2), (3, 3)])
def test_matched_candidate_rank_is_relative_to_sent_candidate_order(rank, expected_rank):
    store = _candidate_store()
    llm = PayloadLLM(operation="REFINE", matched_rank=rank)
    compiler = StateCompiler(store, Embedder(), llm)

    result = compiler.apply(
        _claim("incoming", "new_method", "incoming_session"),
        "incoming_session", [1.0, 0.0], [1.0, 0.0],
    )

    assert result.operation == "REFINE"
    assert result.candidate_gate_trace["matched_candidate_rank"] == expected_rank
    telemetry = empty_candidate_gate_telemetry()
    record_candidate_gate_decision(telemetry, result.candidate_gate_trace)
    assert telemetry["matched_candidate_rank_counts"][str(expected_rank)] == 1
    assert telemetry["by_operation"]["REFINE"]["matched_candidate_rank_counts"][
        str(expected_rank)
    ] == 1


def test_new_and_unknown_normalized_match_have_null_candidate_rank():
    store = _candidate_store(1)
    llm = PayloadLLM(operation="NEW")
    compiler = StateCompiler(store, Embedder(), llm)
    result = compiler.apply(
        _claim("incoming", "different_method", "s_new"),
        "s_new", [1.0, 0.0], [1.0, 0.0],
    )
    assert result.candidate_gate_trace["matched_candidate_rank"] is None
    telemetry = empty_candidate_gate_telemetry()
    record_candidate_gate_decision(telemetry, result.candidate_gate_trace)
    assert telemetry["matched_candidate_rank_counts"]["null"] == 1
    assert telemetry["by_operation"]["NEW"]["matched_candidate_rank_counts"]["null"] == 1

    class UnknownMatchLLM:
        def chat(self, messages, **kwargs):
            return SimpleNamespace(content=json.dumps({
                "matched_claim_id": "unknown-code",
                "operation": "REFINE",
                "same_state_dimension": True,
                "state_value_relation": "refinement",
                "same_episode_relation": "none",
                "confidence": 1.0,
                "rationale": "invalid match handle",
            }))

    other = StateCompiler(store, Embedder(), UnknownMatchLLM())
    fallback = other.apply(
        _claim("incoming_2", "another_method", "s_new_2"),
        "s_new_2", [1.0, 0.0], [1.0, 0.0],
    )
    assert fallback.operation == "NEW"
    assert fallback.candidate_gate_trace["matched_candidate_rank"] is None


@pytest.mark.parametrize(("top_k", "expected"), [(1, 1), (2, 2), (3, 3)])
def test_current_candidate_top_k_limits_exactly_the_classifier_payload(top_k, expected):
    store = _candidate_store()
    llm = PayloadLLM()
    compiler = StateCompiler(
        store, Embedder(), llm, candidate_top_k=5,
        current_candidate_top_k=top_k,
    )
    result = compiler.apply(
        _claim("incoming", "different_method", "s_new"),
        "s_new", [1.0, 0.0], [1.0, 0.0],
    )
    assert result.operation == "NEW"
    assert len(llm.payloads[0]["candidates"]) == expected
    assert result.candidate_gate_trace["selected_candidate_count"] == expected


def test_full_projection_preserves_existing_classifier_payload_shape_and_sizes():
    store = _candidate_store(1)
    llm = PayloadLLM()
    compiler = StateCompiler(
        store, Embedder(), llm, update_prompt_projection="full",
        update_max_tokens=1024,
    )
    incoming = _claim("incoming", "new_method", "s_new")
    old = next(iter(store.claims.values()))
    result = compiler.apply(incoming, "s_new", [1.0, 0.0], [1.0, 0.0])

    payload = llm.payloads[0]
    expected = {
        "new_claim": compiler._prompt_claim(incoming, include_code=False),
        "new_claim_source_turns": [],
        "candidates": [{
            "claim": compiler._prompt_claim(old),
            "slot_similarity": 1.0,
            "full_claim_similarity": 1.0,
            "exact_state_slot_match": True,
            "candidate_claim_source_turns": [],
        }],
    }
    assert payload == expected
    assert llm.messages[0][-1]["content"] == json.dumps(expected, ensure_ascii=True)
    sections = compiler.classifier_payload_size_telemetry["sections"]
    assert sections["system_prompt_chars"]["sum"] == len(UPDATE_SYSTEM_PROMPT)
    assert sections["serialized_user_payload_chars"]["sum"] == len(llm.messages[0][-1]["content"])
    assert sections["candidate_1_chars"]["sum"] == len(
        json.dumps(payload["candidates"][0], ensure_ascii=True)
    )
    assert sections["candidate_claims_total_chars"]["sum"] == len(
        json.dumps(payload["candidates"][0]["claim"], ensure_ascii=True)
    )
    assert all(section["count"] == 1 for section in sections.values())
    assert llm.kwargs[0]["temperature"] == 0.0
    assert llm.kwargs[0]["max_tokens"] == 1024
    assert llm.kwargs[0]["response_format"] == {"type": "json_object"}
    assert result.candidate_gate_trace["final_operation"] == "NEW"


def test_compact_projection_keeps_semantic_fields_and_same_session_evidence():
    store = MemFolioStore("persona")
    episode = Episode(
        "episode", "persona", "same_session", 0, None, None, ["User"],
        "primary_user", "", "", [
            TurnEvidence("t1", "User", "user", "I use email."),
            TurnEvidence("t2", "User", "user", "I now prefer the work address."),
        ],
    )
    store.add_episode(episode, [1.0, 0.0])
    old = _claim("old", "email", "same_session", qualifiers={"frequency": "daily"})
    old.evidence = [EvidenceRef("episode", "same_session", ["t1"])]
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    incoming = _claim("incoming", "work email", "same_session", qualifiers={"context": "work"})
    incoming.evidence = [EvidenceRef("episode", "same_session", ["t2"])]
    llm = PayloadLLM()
    compiler = StateCompiler(store, Embedder(), llm, update_prompt_projection="compact")

    result = compiler.apply(incoming, "episode", [1.0, 0.0], [1.0, 0.0])
    payload = llm.payloads[0]
    new_claim = payload["new_claim"]
    candidate = payload["candidates"][0]
    candidate_claim = candidate["claim"]
    required_temporal_fields = {
        "recorded_at", "valid_from", "valid_to", "valid_time_text",
        "event_time_start", "event_time_end", "event_time_precision",
    }
    assert {"predicate", "state_slot", "value", "polarity", "modality"} <= set(new_claim)
    assert required_temporal_fields <= set(new_claim)
    assert new_claim["qualifiers"] == {"context": "work"}
    assert {"code", "predicate", "state_slot", "value", "polarity", "modality", "status"} <= set(candidate_claim)
    assert required_temporal_fields <= set(candidate_claim)
    assert candidate_claim["qualifiers"] == {"frequency": "daily"}
    assert not {"claim_id", "subject_key", "subject_id", "persistence", "evidence"} & set(candidate_claim)
    assert candidate["claim"]["code"] == old.code
    assert payload["new_claim_source_turns"][0]["turn_id"] == "t2"
    assert candidate["candidate_claim_source_turns"][0]["turn_id"] == "t1"
    assert candidate["slot_similarity"] == candidate["full_claim_similarity"] == 1.0
    assert candidate["exact_state_slot_match"] is True
    assert len(llm.messages[0][-1]["content"]) < 4000
    assert compiler.classifier_payload_size_telemetry["projection"] == "compact"
    assert result.candidate_gate_trace["classifier_called"] is True


def test_no_state_compiler_stores_atomic_claims_and_reports_zero_compiler_cost():
    class ExtractionLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return SimpleNamespace(content=json.dumps({
                "episode_summary": "Three distinct facts.",
                "claims": [
                    {"subject": "User", "subject_id": "primary_user", "predicate": "current_plan", "state_slot": "subscription_tier", "value": "Pro", "persistence": "state", "source_turn_ids": ["t1"]},
                    {"subject": "User", "subject_id": "primary_user", "predicate": "trip_destination", "value": "Reno", "persistence": "episode", "source_turn_ids": ["t1"]},
                    {"subject": "User", "subject_id": "primary_user", "predicate": "former_role", "value": "editor", "persistence": "history", "source_turn_ids": ["t1"]},
                ],
            }))

    llm = ExtractionLLM()
    agent = MemFolioAgent(
        llm_client=llm, memory_llm_client=llm, embedding_client=Embedder(),
        enable_state_compilation=False,
    )
    result = agent.memorize(
        "Three distinct facts.", source_session_id="s1",
        memory_items=[{"speaker": "User", "text": "Three facts.", "source_turn_id": "t1"}],
    )
    stored = list(agent._store().claims.values())
    assert llm.calls == 1
    assert sorted(claim.persistence for claim in stored) == ["episode", "history", "state"]
    assert result.extra["accepted_claim_count"] == result.extra["uncompiled_claim_count"] == 3
    assert result.extra["state_observation_count"] == 1
    assert result.extra["state_claims_entering_compiler"] == 0
    assert result.extra["compiler_calls"] == result.extra["compiler_tokens"] == 0
    assert result.extra["final_claim_count"] == 3


def test_extraction_policy_atomic_is_prompt_identical_and_selective_is_additive():
    response = json.dumps({"episode_summary": "A short record.", "claims": []})

    class CaptureLLM:
        def __init__(self):
            self.messages = None

        def chat(self, messages, **kwargs):
            self.messages = messages
            return SimpleNamespace(content=response)

    def extract_prompt(mode):
        llm = CaptureLLM()
        agent = MemFolioAgent(
            llm_client=llm, memory_llm_client=llm, embedding_client=Embedder(),
            extraction_policy_mode=mode,
        )
        session = agent._normalize_source_sessions(
            "I currently commute by train.",
            [{"speaker": "User", "text": "I currently commute by train.", "source_turn_id": "t1"}],
            {"source_session_id": "s1"},
        )[0]
        agent._extract(session)
        assert llm.messages[0]["content"] == EXTRACTION_SYSTEM_PROMPT
        return llm.messages[-1]["content"]

    atomic_a = extract_prompt("atomic")
    atomic_b = extract_prompt("atomic")
    selective = extract_prompt("selective_state")
    assert atomic_a == atomic_b
    assert "Persistence selection for this experiment" not in atomic_a
    assert "preserve every distinct" in selective
    assert "Do not delete facts, merge them" in selective
    assert "episode or history" in selective
    assert "commuting by train" in selective and "subscription tier" in selective
    assert "MedMemoryBench" not in selective


def test_copied_profiles_create_independent_gpt_build_ablation_arms():
    baseline_raw = MethodConfig.from_dict(yaml.safe_load(BASELINE_PATH.read_text(encoding="utf-8"))).raw_config
    baseline_raw["build_config"].update({
        "update_prompt_projection": "full",
        "state_current_candidate_top_k": 5,
    })
    dataset = DatasetConfig.from_dict({"dataset_name": "medmemorybench"})
    baseline = MethodConfig.from_dict(baseline_raw)
    expected_arms = {
        "ablation_no_compiler": {"enable_state_compilation": False},
        "top1": {"state_current_candidate_top_k": 1},
        "compact": {"update_prompt_projection": "compact"},
        "compact_top1": {
            "update_prompt_projection": "compact",
            "state_current_candidate_top_k": 1,
        },
    }
    hashes = {compute_build_config_hash(baseline, dataset)}
    compatibility_hashes = {compute_memory_query_compatibility_hash(baseline, dataset)}
    for changes in expected_arms.values():
        raw = json.loads(json.dumps(baseline_raw))
        raw["build_config"].update(changes)
        config = MethodConfig.from_dict(raw)
        assert raw["build_config"]["memfolio_semantic_version"] == "2.12"
        assert config.retrieval_config == baseline.retrieval_config
        expected_build = dict(baseline.build_config)
        expected_build.update(changes)
        assert config.build_config == expected_build
        hashes.add(compute_build_config_hash(config, dataset))
        compatibility_hashes.add(compute_memory_query_compatibility_hash(config, dataset))
        for role in ("query_model", "memorize_model"):
            assert raw[role]["provider"] == "openai"
            assert raw[role]["name"] == "openrouter/openai/gpt-5.1"
        assert raw["judge_model"]["name"] == baseline_raw["judge_model"]["name"]
    assert len(hashes) == len(expected_arms) + 1
    assert len(compatibility_hashes) == len(expected_arms) + 1
    assert baseline.build_config["enable_state_compilation"] is True
    assert baseline.build_config["update_prompt_projection"] in {"full", "compact"}
    assert baseline.build_config["extraction_policy_mode"] == "atomic"
    assert baseline.build_config["state_current_candidate_top_k"] > 0
    assert baseline.build_config["max_claims_per_episode"] == 20
    assert baseline.build_config["max_state_claims_per_episode"] == 20
    assert baseline.build_config["state_candidate_min_similarity"] == 0.45
    assert baseline.build_config["update_max_tokens"] == 1024

    if (
        baseline.build_config["update_prompt_projection"] == "full"
        and baseline.build_config["extraction_policy_mode"] == "atomic"
    ):
        old_baseline_raw = json.loads(json.dumps(baseline_raw))
        old_baseline_raw["build_config"].pop("update_prompt_projection")
        old_baseline_raw["build_config"].pop("extraction_policy_mode")
        assert compute_build_config_hash(
            MethodConfig.from_dict(old_baseline_raw), dataset,
        ) == compute_build_config_hash(baseline, dataset)
        assert compute_memory_query_compatibility_hash(
            MethodConfig.from_dict(old_baseline_raw), dataset,
        ) == compute_memory_query_compatibility_hash(baseline, dataset)


@pytest.mark.parametrize(("key", "invalid"), [
    ("update_prompt_projection", "short"),
    ("extraction_policy_mode", "sparse"),
])
def test_experiment_build_options_validate_and_are_build_owned(key, invalid):
    raw = MethodConfig.from_dict(yaml.safe_load(BASELINE_PATH.read_text(encoding="utf-8"))).raw_config
    invalid_raw = json.loads(json.dumps(raw))
    invalid_raw["build_config"][key] = invalid
    with pytest.raises(ValueError):
        MethodConfig.from_dict(invalid_raw)
    misplaced = json.loads(json.dumps(raw))
    misplaced["build_config"].pop(key)
    misplaced["retrieval_config"][key] = (
        "compact" if key == "update_prompt_projection" else "selective_state"
    )
    with pytest.raises(ValueError, match="build settings in retrieval_config"):
        MethodConfig.from_dict(misplaced)


@pytest.mark.parametrize("shape", ["nested", "persisted", "runtime"], ids=[
    "nested", "persisted", "memory-build-result-to-dict",
])
def test_state_assignment_rebuilds_zero_aggregate_from_sessions_idempotently(
    shape,
):
    first_payloads = empty_classifier_payload_size_telemetry()
    record_classifier_payload_sizes(
        first_payloads, {"serialized_user_payload_chars": 100}, projection="full",
    )
    record_classifier_payload_sizes(
        first_payloads, {"serialized_user_payload_chars": 200}, projection="full",
    )
    second_payloads = empty_classifier_payload_size_telemetry()
    record_classifier_payload_sizes(
        second_payloads, {"serialized_user_payload_chars": 300}, projection="full",
    )
    sessions = [
        {
            "source_uid": "session-1", "session_index": 0,
            "build_result": {"extra": {
                "accepted_claim_count": 4,
                "accepted_state_claim_count": 3,
                "state_observation_count": 3,
                "accepted_episode_claim_count": 1,
                "accepted_history_claim_count": 0,
                "uncompiled_claim_count": 1,
                "state_claims_entering_compiler": 3,
                "compiler_input_claim_count": 4,
                "compiler_calls": 2,
                "compiler_tokens": 300,
                "compiler_input_tokens": 250,
                "compiler_output_tokens": 50,
                "final_claim_count": 4,
                "classifier_payload_size_telemetry": first_payloads,
            }},
        },
        {
            "source_uid": "session-2", "session_index": 1,
            "build_result": {"extra": {
                "accepted_claim_count": 2,
                "accepted_state_claim_count": 1,
                "state_observation_count": 1,
                "accepted_episode_claim_count": 0,
                "accepted_history_claim_count": 1,
                "uncompiled_claim_count": 2,
                "state_claims_entering_compiler": 1,
                "compiler_input_claim_count": 2,
                "compiler_calls": 1,
                "compiler_tokens": 150,
                "compiler_input_tokens": 120,
                "compiler_output_tokens": 30,
                "final_claim_count": 5,
                "classifier_payload_size_telemetry": second_payloads,
            }},
        },
    ]
    if shape == "persisted":
        sessions = [
            {
                **{key: value for key, value in record.items() if key != "build_result"},
                **record["build_result"],
            }
            for record in sessions
        ]
    elif shape == "runtime":
        sessions = [
            {
                **{key: value for key, value in record.items() if key != "build_result"},
                "build_result": MemoryBuildResult(
                    success=True,
                    method="memfolio",
                    extra=record["build_result"]["extra"],
                ).to_dict(),
            }
            for record in sessions
        ]
        assert "accepted_claim_count" in sessions[0]["build_result"]
        assert "extra" not in sessions[0]["build_result"]
    initialized_zero = {
        "schema_version": 1,
        "accepted_claim_count": 0,
        "state_observation_count": 0,
        "episode_claim_count": 0,
        "history_claim_count": 0,
        "uncompiled_claim_count": 0,
        "state_claims_entering_compiler": 0,
        "compiler_input_claim_count": 0,
        "compiler_calls": 0,
        "compiler_tokens": 0,
        "compiler_input_tokens": 0,
        "compiler_output_tokens": 0,
        "final_claim_count": None,
        "classifier_payload_size_telemetry": empty_classifier_payload_size_telemetry(),
    }

    assignment = MedMemoryBenchEvaluator._state_assignment_metrics_for_unit(
        sessions, initialized_zero,
    )
    assert assignment["accepted_claim_count"] == 6
    assert assignment["state_observation_count"] == assignment["state_claim_count"] == 4
    assert assignment["episode_claim_count"] == 1
    assert assignment["history_claim_count"] == 1
    assert assignment["uncompiled_claim_count"] == 3
    assert assignment["state_claims_entering_compiler"] == 4
    assert assignment["compiler_calls"] == 3
    assert assignment["compiler_tokens"] == 450
    assert assignment["compiler_input_tokens"] == 370
    assert assignment["compiler_output_tokens"] == 80
    assert assignment["final_claim_count"] == 5
    payload_section = assignment["classifier_payload_size_telemetry"]["sections"][
        "serialized_user_payload_chars"
    ]
    assert payload_section["count"] == 3
    assert payload_section["sum"] == 600
    assert payload_section["mean"] == 200

    # Re-aggregation after restoring the same committed sessions is a rebuild,
    # not a merge into the previously aggregated values.
    resumed_assignment = MedMemoryBenchEvaluator._state_assignment_metrics_for_unit(
        sessions, assignment,
    )
    assert resumed_assignment == assignment

    def usage(input_tokens, output_tokens, calls):
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "call_count": calls,
        }

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(
        method_name="memfolio", build_config={}, retrieval_config={},
    )
    report = evaluator._build_metrics_report(logs=[{
        "unit_id": 0,
        "context_id": "p1",
        "session_count": 2,
        "session_builds": sessions,
        # Reproduce a stale aggregate restored from an initialized checkpoint.
        "build_metrics": {
            "usage": {
                "memorize_phase": usage(1000, 200, 5),
                "query_phase": usage(0, 0, 0),
                "judge_phase": usage(0, 0, 0),
                "total": usage(1000, 200, 5),
                "operations": {"memorize": {
                    "memfolio.update_classify": usage(370, 80, 3),
                }},
            },
            "state_assignment": initialized_zero,
        },
    }])
    assert report["token_efficiency"]["classifier_calls"] == 3
    assert report["state_assignment"]["compiler_calls"] == 3
    assert (
        report["token_efficiency"]["classifier_calls"]
        == report["state_assignment"]["compiler_calls"]
    )
    assert report["state_assignment"]["final_claim_count"] == 5
    report_payload = report["state_assignment"]["classifier_payload_size_telemetry"][
        "sections"]["serialized_user_payload_chars"]
    assert report_payload["count"] == 3
    assert report_payload["sum"] == 600
    assert report_payload["mean"] == 200


def test_state_assignment_preserves_legacy_aggregate_without_session_metrics():
    legacy = {
        "schema_version": 1,
        "accepted_claim_count": 7,
        "state_observation_count": 3,
        "final_claim_count": 6,
    }
    assert MedMemoryBenchEvaluator._state_assignment_metrics_for_unit(
        [], legacy,
    ) == legacy


def test_state_assignment_and_token_efficiency_metrics_aggregate_for_report():
    payload_sizes = empty_classifier_payload_size_telemetry()
    record_classifier_payload_sizes(
        payload_sizes,
        {"serialized_user_payload_chars": 120, "candidate_1_chars": 40},
        projection="full",
    )
    sessions = [
        {
            "source_uid": "session-1", "session_index": 0,
            "build_result": {"extra": {
                "accepted_claim_count": 3,
                "accepted_state_claim_count": 2,
                "state_observation_count": 2,
                "accepted_episode_claim_count": 1,
                "accepted_history_claim_count": 0,
                "uncompiled_claim_count": 0,
                "state_claims_entering_compiler": 2,
                "compiler_input_claim_count": 3,
                "compiler_calls": 2,
                "compiler_tokens": 900,
                "compiler_input_tokens": 800,
                "compiler_output_tokens": 100,
                "final_claim_count": 2,
                "classifier_payload_size_telemetry": payload_sizes,
            }},
        },
        {
            "source_uid": "session-2", "session_index": 1,
            "build_result": {"extra": {
                "accepted_claim_count": 1,
                "accepted_state_claim_count": 0,
                "state_observation_count": 0,
                "accepted_episode_claim_count": 0,
                "accepted_history_claim_count": 1,
                "uncompiled_claim_count": 0,
                "state_claims_entering_compiler": 0,
                "compiler_input_claim_count": 1,
                "compiler_calls": 0,
                "compiler_tokens": 0,
                "compiler_input_tokens": 0,
                "compiler_output_tokens": 0,
                "final_claim_count": 3,
                "classifier_payload_size_telemetry": empty_classifier_payload_size_telemetry(),
            }},
        },
    ]
    assignment = MedMemoryBenchEvaluator._state_assignment_metrics_for_unit(sessions)
    assert assignment["accepted_claim_count"] == 4
    assert assignment["state_claim_count"] == assignment["state_observation_count"] == 2
    assert assignment["episode_claim_count"] == 1
    assert assignment["history_claim_count"] == 1
    assert assignment["compiler_calls"] == 2
    assert assignment["compiler_tokens"] == 900
    assert assignment["final_claim_count"] == 3
    assert assignment["per_session"][0]["source_uid"] == "session-1"
    assert assignment["classifier_payload_size_telemetry"]["sections"][
        "serialized_user_payload_chars"
    ]["sum"] == 120

    def usage(input_tokens, output_tokens, calls):
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "call_count": calls,
        }

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(
        method_name="memfolio", build_config={}, retrieval_config={},
    )
    usage_stats = {
        "memorize_phase": usage(1000, 200, 3),
        "query_phase": usage(0, 0, 0),
        "judge_phase": usage(0, 0, 0),
        "total": usage(1000, 200, 3),
        "operations": {"memorize": {
            "memfolio.extract": usage(500, 100, 1),
            "memfolio.update_classify": usage(500, 100, 2),
        }},
    }
    report = evaluator._build_metrics_report(logs=[{
        "unit_id": 0,
        "context_id": "p1",
        "session_count": 2,
        "build_metrics": {"usage": usage_stats, "state_assignment": assignment},
    }])
    assert report["token_efficiency"]["total_build_tokens"] == 1200
    assert report["token_efficiency"]["extraction_input_tokens"] == 500
    assert report["token_efficiency"]["classifier_input_tokens"] == 500
    assert report["token_efficiency"]["classifier_calls"] == 2
    assert report["token_efficiency"]["classifier_avg_input_tokens_per_call"] == 250
    assert report["state_assignment"]["accepted_claim_count"] == 4
    assert report["state_assignment"]["final_claim_count"] == 3
