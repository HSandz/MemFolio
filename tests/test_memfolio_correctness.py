import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import methods.memfolio_agent as module
from methods.memfolio.compiler import StateCompiler, parse_json, validate_update_decision
from methods.memfolio.context import expand_claim_evidence, render_claim, select_claim_evidence, select_episode_evidence
from methods.memfolio.schemas import Claim, Episode, EvidenceRef, TurnEvidence
from methods.memfolio.store import MemFolioStore
from methods.memfolio.subjects import resolve_subject_id
from methods.memfolio_agent import MemFolioAgent
from methods.memfolio.validation import claim_semantic_fingerprint, resolve_model_turn_reference, resolve_model_turn_reference_with_form
from benchmarks.medmemorybench.checkpoint import compute_build_config_hash, compute_query_config_hash
from src.config import DatasetConfig, MethodConfig


class Embedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def test_attribute_subjects_are_never_fabricated_speakers():
    assert resolve_subject_id("allergic_to", "primary_user", ["User"], "User") == "primary_user"
    assert resolve_subject_id("lives_in", "primary_user", ["User"], "User") == "primary_user"
    assert resolve_subject_id("Alice", "primary_user", ["Alice", "Bob"], "Alice") == "speaker:alice"
    assert resolve_subject_id("patient", "third_party:father", ["User"], "User") == "third_party:father"
    assert resolve_subject_id("lives_in", "general_non_personal", ["User"], "User") == "general_non_personal"


def test_prefixed_subject_proposals_require_visible_identity_and_safe_display():
    class LLM:
        def chat(self, messages, **kwargs):
            return SimpleNamespace(content=json.dumps({"episode_summary": "allergy", "claims": [{"subject": "speaker:allergic_to", "subject_id": "speaker:allergic_to", "predicate": "allergic_to", "value": "cefuroxime", "source_turn_ids": ["u1"]}]}))

    agent = MemFolioAgent(llm_client=LLM(), memory_llm_client=LLM(), embedding_client=Embedder())
    agent.memorize("", source_session_id=1, memory_items=[{"speaker": "User", "text": "I am allergic to cefuroxime.", "source_turn_id": "u1"}])
    claim = next(iter(agent._store().claims.values()))
    assert (claim.subject_id, claim.subject) == ("primary_user", "User")
    assert "speaker:allergic_to" not in agent.export_memory_state()["claims"][0]["subject_id"]
    assert resolve_subject_id("third_party:blood_pressure", "third_party:father", ["User"], "User") == "third_party:father"
    assert resolve_subject_id("Blood Glucose", "general_non_personal", ["User"], "User") == "general_non_personal"
    assert resolve_subject_id("speaker:Alice", "primary_user", ["Alice", "Bob"], "Alice") == "speaker:alice"


def _same_session_store(turns):
    store = MemFolioStore("p")
    store.add_episode(Episode("s1", "p", "s1", 0, None, None, ["User"], "primary_user", "", "", turns), [1.0, 0.0])
    old = Claim("OLD", "User", "primary_user", "dose", "5 mg", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0])
    return store


def test_same_session_correction_and_unrelated_markers_reach_classifier():
    turns = [
        TurnEvidence(1, "User", "user", "I take 5 mg."),
        TurnEvidence(2, "User", "user", "Sorry, I meant 10 mg."),
        TurnEvidence(3, "User", "user", "The same problem happened again yesterday; I am not nauseated."),
    ]
    store = _same_session_store(turns)
    payloads = []

    class LLM:
        def chat(self, messages, **kwargs):
            payloads.append(json.loads(messages[-1]["content"]))
            return SimpleNamespace(content='{"operation":"SUPERSEDE","state_value_relation":"changed","matched_claim_id":"OLD","same_state_dimension":true,"same_episode_relation":"correction","confidence":1}')

    compiler = StateCompiler(store, Embedder(), LLM())
    result = compiler.apply(Claim("NEW", "User", "primary_user", "dose", "10 mg", evidence=[EvidenceRef("s1", "s1", [2])]), "s1", [1.0, 0.0])
    assert result.operation == "SUPERSEDE"
    assert [turn["turn_id"] for turn in payloads[0]["new_claim_source_turns"]] == [2]
    assert [turn["turn_id"] for turn in payloads[0]["candidates"][0]["candidate_claim_source_turns"]] == [1]


def test_repair_grounding_telemetry_does_not_count_json_only_repair():
    class LLM:
        def __init__(self):
            self.responses = iter([
                "not json",
                json.dumps({"episode_summary": "fact", "claims": [{"subject": "User", "predicate": "lives_in", "value": "Boston", "source_turn_ids": ["u1"]}]}),
            ])

        def chat(self, messages, **kwargs):
            return SimpleNamespace(content=next(self.responses))

    llm = LLM()
    agent = MemFolioAgent(llm_client=llm, memory_llm_client=llm, embedding_client=Embedder())
    result = agent.memorize("", source_session_id=1, memory_items=[{"speaker": "User", "text": "I live in Boston.", "source_turn_id": "u1"}])
    assert result.extra["extract_repair_calls"] == 1
    assert result.extra["repaired_source_turn_id_claim_count"] == 0


def test_repair_grounding_telemetry_counts_only_repaired_claims():
    class LLM:
        def __init__(self):
            self.responses = iter([
                json.dumps({"episode_summary": "fact", "claims": [{"subject": "User", "predicate": "lives_in", "value": "Boston", "source_turn_ids": ["missing"]}]}),
                json.dumps({"episode_summary": "fact", "claims": [{"subject": "User", "predicate": "lives_in", "value": "Boston", "source_turn_ids": ["u1"]}]}),
            ])

        def chat(self, messages, **kwargs):
            return SimpleNamespace(content=next(self.responses))

    llm = LLM()
    agent = MemFolioAgent(llm_client=llm, memory_llm_client=llm, embedding_client=Embedder())
    result = agent.memorize("", source_session_id=1, memory_items=[{"speaker": "User", "text": "I live in Boston.", "source_turn_id": "u1"}])
    assert result.extra["repaired_source_turn_id_claim_count"] == 1


def test_parse_json_ignores_reasoning_blocks_and_selects_structured_payload():
    parsed = parse_json('<think>There may be {"wrong": true}</think>\n```json\n{"claims": []}\n```')
    assert parsed == {"claims": []}


def test_pre_fix_snapshot_semantic_version_is_rejected():
    store = MemFolioStore("p")
    snapshot = store.export()
    snapshot["embedding_artifacts"] = store.export_embedding_artifacts()
    snapshot["schema_version"] = 3
    with pytest.raises(ValueError):
        MemFolioStore.from_export(snapshot)
    snapshot["schema_version"] = 4
    for legacy_version in ("2.5", "2.6", "2.7", "2.8", "2.9", "2.10", "2.11"):
        snapshot["semantic_version"] = legacy_version
        try:
            MemFolioStore.from_export(snapshot)
        except ValueError as exc:
            assert "semantic version" in str(exc)
        else:
            raise AssertionError("pre-fix snapshot was accepted")
    current = store.export()
    current["embedding_artifacts"] = store.export_embedding_artifacts()
    assert MemFolioStore.SEMANTIC_VERSION == "2.12"
    assert MemFolioStore.from_export(current).export()["semantic_version"] == "2.12"


@pytest.mark.parametrize(
    ("value", "allowed", "expected", "form"),
    [
        ("0", {"0", "1"}, "0", None),
        (0, {"0", "1"}, "0", None),
        ("[turn_id=0]", {"0"}, "0", "bracket_turn_id"),
        ("turn_id=0", {"0"}, "0", "assignment_turn_id"),
        ("turn_14", {"14"}, "14", "turn_prefix"),
        ("[turn_id=abc-17]", {"abc-17"}, "abc-17", "bracket_turn_id"),
        ("turn_14", {"turn_14"}, "turn_14", None),
        ("turn_14", {"14", "turn_14"}, "turn_14", None),
        ("[turn_id=turn_14]", {"turn_14"}, "turn_14", "bracket_turn_id"),
    ],
)
def test_model_turn_reference_resolution_is_exact_then_narrow(value, allowed, expected, form):
    assert resolve_model_turn_reference(value, allowed) == expected
    assert resolve_model_turn_reference_with_form(value, allowed)[1] == form


def test_model_turn_reference_resolution_rejects_unknown_and_off_by_one():
    assert resolve_model_turn_reference("turn_99", {"0", "1"}) is None
    assert resolve_model_turn_reference("2", {"0", "1"}) is None
    assert resolve_model_turn_reference("turn_id=0", {"0", "id=0"}) is None


def test_all_memfolio_configs_use_store_semantic_version():
    paths = list(Path("configs/method_config").glob("memfolio*.yaml"))
    assert paths
    for path in paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert MethodConfig.from_dict(config).build_config["memfolio_semantic_version"] == MemFolioStore.SEMANTIC_VERSION


def test_extraction_prompt_allows_literal_wrapper_like_ids():
    captured = []

    class LLM:
        def chat(self, messages, **kwargs):
            captured.append(messages[-1]["content"])
            return SimpleNamespace(content=json.dumps({"episode_summary": "fact", "claims": []}))

    llm = LLM()
    agent = MemFolioAgent(llm_client=llm, memory_llm_client=llm, embedding_client=Embedder())
    agent.memorize("fact", source_session_id=1, memory_items=[{"role": "user", "content": "fact", "source_turn_id": "turn_0"}])
    assert "Use only these canonical source_turn_ids exactly as listed" in captured[0]
    assert "display wrappers such as [turn_id=...] are not IDs" in captured[0]


class _PatchEmbedder:
    def embed_query(self, text):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0] if "Acme" in text else [0.0, 1.0] for text in texts]


class _ProvenanceEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] if "target" in text else [0.0, 1.0] for text in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def _provenance_episode(episode_id, session_id, index, texts):
    turns = [TurnEvidence(str(turn_index), "User", "user", text) for turn_index, text in enumerate(texts)]
    return Episode(episode_id, "ctx", session_id, index, None, None, ["User"], "primary_user", "", "summary", turns)


def test_claim_provenance_selector_prefers_late_query_relevant_refs_and_is_bounded():
    episodes = {f"E{index}": _provenance_episode(f"E{index}", f"s{index}", index, ["irrelevant"] if index < 4 else ["target evidence"]) for index in range(1, 6)}
    claim = Claim("C", "User", "primary_user", "project", "status", evidence=[EvidenceRef(f"E{index}", f"s{index}", ["0"]) for index in range(1, 6)])
    selected = select_claim_evidence(claim, episodes, [1.0, 0.0], _ProvenanceEmbedder(), 2)
    assert len(selected) == 2
    assert [item.episode.episode_id for item in selected] == ["E4", "E5"]


def test_claim_provenance_selector_ranks_turns_then_restores_source_order():
    episode = _provenance_episode("E", "s", 0, ["old one", "target later", "old two", "target latest", "old three"])
    claim = Claim("C", "User", "primary_user", "travel", "Paris", evidence=[EvidenceRef("E", "s", ["0", "1", "2", "3", "4"])])
    selected = select_claim_evidence(claim, {"E": episode}, [1.0, 0.0], _ProvenanceEmbedder(), 1, turn_limit=3)
    assert [turn.turn_id for turn in selected[0].turns] == ["0", "1", "3"]


def test_claim_provenance_selector_ties_fallback_and_zero_limit_are_deterministic():
    episodes = {"E1": _provenance_episode("E1", "s1", 0, ["same"]), "E2": _provenance_episode("E2", "s2", 1, ["same"])}
    claim = Claim("C", "User", "primary_user", "job", "builder", evidence=[EvidenceRef("E1", "s1", ["0"]), EvidenceRef("E2", "s2", ["0"])])
    embedder = _ProvenanceEmbedder()
    outputs = [select_claim_evidence(claim, episodes, [1.0, 0.0], embedder, 1)[0].episode.episode_id for _ in range(4)]
    assert outputs == ["E1"] * 4
    unresolved = Claim("U", "User", "primary_user", "job", "builder", evidence=[EvidenceRef("E1", "s1", ["missing"])])
    assert [turn.turn_id for turn in select_claim_evidence(unresolved, episodes, [1.0, 0.0], embedder, 1)[0].turns] == ["0"]
    assert select_claim_evidence(claim, episodes, [1.0, 0.0], embedder, 0) == []


def test_query_context_uses_selected_provenance_for_dedup_metadata_and_does_not_mutate_store(monkeypatch):
    class LLM:
        def chat(self, *args, **kwargs):
            return SimpleNamespace(content="ok")

    agent = MemFolioAgent(llm_client=LLM(), memory_llm_client=LLM(), embedding_client=_ProvenanceEmbedder(), max_source_excerpts_per_claim=2, max_episode_source_excerpts_total=1)
    episode_items = [
        _provenance_episode("E1", "s1", 0, ["irrelevant origin"]),
        _provenance_episode("E2", "s2", 1, ["irrelevant corroboration"]),
        _provenance_episode("E3", "s3", 2, ["irrelevant corroboration"]),
        _provenance_episode("E4", "s4", 3, ["target corroboration"]),
        _provenance_episode("E5", "s5", 4, ["target latest corroboration"]),
    ]
    claim = Claim("C", "User", "primary_user", "project", "target status", evidence=[EvidenceRef(item.episode_id, item.source_session_id, ["0"]) for item in episode_items])
    for item in episode_items:
        agent._store().add_episode(item, [1.0, 0.0])
    agent._store().add_claim(claim, [1.0, 0.0])
    selected = [{"id": "C", "type": "state_claim", "selected_rank": 1}, {"id": "E5", "type": "episode", "selected_rank": 2}]
    monkeypatch.setattr(module.MemFolioRetriever, "retrieve", lambda self, question, query_vector: (selected, {}))
    before = agent.export_memory_state()
    prepared = agent.prepare_batch_query("Which project status has target evidence?")
    after = agent.export_memory_state()
    context = prepared["messages"][-1]["content"]
    assert "target corroboration" in context and "target latest corroboration" in context
    assert prepared["extra"]["episode_evidence_deduplicated_against_claim_count"] == 2
    included = prepared["extra"]["included_provenance_evidence"]
    assert {item["evidence"]["source_session_id"] for item in included} == {"s4", "s5"}
    assert prepared["extra"]["final_visible_claim_ids"] == ["C"]
    assert "E5" in prepared["extra"]["final_visible_episode_ids"]
    assert set(prepared["extra"]["final_visible_claim_evidence_turn_keys"]) == {"E4:0", "E5:0"}
    assert prepared["extra"]["final_visible_direct_turn_keys"] == []
    assert prepared["extra"]["final_visible_representation_counts"]["claim_evidence_turn"] == 2
    assert prepared["extra"]["final_visible_source_session_count"] >= 2
    assert before == after


def _patch_episode():
    turns = [
        TurnEvidence("0", "User", "user", "I started a new job this week."),
        TurnEvidence("1", "Assistant", "assistant", "That sounds exciting."),
        TurnEvidence("2", "User", "user", "My employer is Acme Systems."),
    ]
    return Episode("E", "ctx", "s1", 0, None, "2026-01-01", ["User", "Assistant"], "primary_user", "", "User discusses starting a new job.", turns)


def test_selected_episode_exposes_relevant_exact_turn_and_keeps_summary():
    class DummyLLM:
        def chat(self, messages, **kwargs):
            return SimpleNamespace(content="ok")

    agent = MemFolioAgent(llm_client=DummyLLM(), memory_llm_client=DummyLLM(), embedding_client=_PatchEmbedder(), retrieve_claims=False, episode_top_k=1, candidate_count=1, evidence_count=1, inject_source_evidence=False)
    agent.set_context_id("ctx")
    episode = _patch_episode()
    agent._store().add_episode(episode, [1.0, 0.0])
    prepared = agent.prepare_batch_query("Which company does the user work for?")
    context = prepared["messages"][-1]["content"]
    assert episode.summary in context and "My employer is Acme Systems." in context
    assert prepared["extra"]["selected_episode_evidence_excerpt_count"] == 2


def test_episode_evidence_selection_is_top_two_and_source_ordered():
    episode = _patch_episode()
    selected = select_episode_evidence(episode, [1.0, 0.0], _PatchEmbedder(), 2)
    assert [turn.turn_id for turn in selected] == ["0", "2"]


def test_selected_episode_turn_is_not_repeated_by_claim_provenance():
    episode = _patch_episode()
    claim = Claim("C", "User", "primary_user", "employer", "Acme Systems", evidence=[EvidenceRef("E", "s1", ["2"])])
    assert expand_claim_evidence(claim, {"E": episode}, {("E", "2")}, 2) == []


def test_final_answer_prompt_uses_codes_for_claims_episodes_and_relations(monkeypatch):
    client = SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content="ok"))
    agent = MemFolioAgent(
        llm_client=client, memory_llm_client=client, embedding_client=Embedder(),
        max_episode_source_excerpts_total=1,
    )
    store = agent._store()
    episode = Episode("Ece09c9653eeb00b0", "ctx", "session-one", 0, None, "2026-01-01", ["User"], "primary_user", "", "Medication discussion.", [TurnEvidence("t1", "User", "user", "I take 5 mg.")])
    old = Claim("C65b6e52c807bd6d1", "User", "primary_user", "dose", "4 mg")
    current = Claim("Cce09c9653eeb00b0", "User", "primary_user", "dose", "5 mg", evidence=[EvidenceRef(episode.episode_id, "session-one", ["t1"])])
    store.add_episode(episode, [1.0, 0.0], [[1.0, 0.0]])
    store.add_claim(old, [1.0, 0.0])
    store.add_claim(current, [1.0, 0.0])
    store.add_relation_pair(current.claim_id, old.claim_id, "SUPERSEDES")
    selected = [
        {"id": current.claim_id, "type": "state_claim", "selected_rank": 1},
        {"id": episode.episode_id, "type": "episode", "selected_rank": 2},
    ]
    monkeypatch.setattr(module.MemFolioRetriever, "retrieve", lambda self, question, query_vector: (selected, {}))

    prompt = agent.prepare_batch_query("What is the current dose?")["messages"][-1]["content"]

    assert "[State c1]" in prompt
    assert "SUPERSEDES c0" in prompt
    # Compact evidence-first rendering may replace an episode summary with its
    # source turn, but it must retain the stable episode handle and evidence.
    assert "e0" in prompt
    assert "I take 5 mg." in prompt
    assert "[Supporting Evidence e0 / session session-one]" in prompt
    for identifier in (episode.episode_id, old.claim_id, current.claim_id):
        assert identifier not in prompt


def test_global_episode_evidence_budget_keeps_summaries_and_retrieval_order(monkeypatch):
    class RankedEmbedder:
        def embed_query(self, text):
            return [1.0, 0.0]

        def embed_documents(self, texts):
            scores = {"E1": 1.0, "E2": 4.0, "E3": 3.0, "E4": 2.0}
            return [[scores[next(key for key in scores if key in text)], 0.0] for text in texts]

    calls = []
    agent = MemFolioAgent(llm_client=SimpleNamespace(chat=lambda *args, **kwargs: calls.append(args) or SimpleNamespace(content="ok")), memory_llm_client=SimpleNamespace(chat=lambda *args, **kwargs: calls.append(args) or SimpleNamespace(content="ok")), embedding_client=RankedEmbedder(), retrieve_claims=False, inject_source_evidence=False, max_episode_source_excerpts_total=2)
    episodes = [Episode(f"E{index}", "ctx", f"s{index}", index, None, None, ["User"], "primary_user", "", f"summary {index}", [TurnEvidence("1", "User", "user", f"E{index} detail")]) for index in range(1, 5)]
    for episode in episodes:
        agent._store().add_episode(episode, [1.0, 0.0])
    selected = [{"id": episode.episode_id, "type": "episode", "selected_rank": index + 1} for index, episode in enumerate(episodes)]
    monkeypatch.setattr(module.MemFolioRetriever, "retrieve", lambda self, question, query_vector: (selected, {}))

    prepared = agent.prepare_batch_query("Which details matter?")
    context = prepared["messages"][-1]["content"]
    assert prepared["extra"]["selected_ids"] == ["E1", "E2", "E3", "E4"]
    assert prepared["extra"]["selected_episode_evidence_excerpt_count"] == 2
    assert prepared["extra"]["episode_evidence_candidate_turn_count"] == 4
    assert "E2 detail" in context and "E3 detail" in context
    assert "E1 detail" not in context and "E4 detail" not in context
    assert all(f"summary {index}" in context for index in range(1, 5))
    assert context.index("E2 detail") < context.index("E3 detail")
    baseline_ranks = [(record["id"], record["selected_rank"]) for record in prepared["retrieved_memories"]]
    agent.max_episode_source_excerpts_total = 0
    without_excerpts = agent.prepare_batch_query("Which details matter?")
    assert [(record["id"], record["selected_rank"]) for record in without_excerpts["retrieved_memories"]] == baseline_ranks
    assert not calls


def test_claim_provenance_is_excluded_from_global_episode_evidence(monkeypatch):
    class RankedEmbedder:
        def embed_query(self, text):
            return [1.0, 0.0]

        def embed_documents(self, texts):
            return [[3.0 if "cited" in text else 2.0, 0.0] for text in texts]

    agent = MemFolioAgent(llm_client=SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content="ok")), memory_llm_client=SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content="ok")), embedding_client=RankedEmbedder(), inject_source_evidence=True, max_episode_source_excerpts_total=1)
    episode = Episode("E2", "ctx", "s2", 0, None, None, ["User"], "primary_user", "", "summary", [TurnEvidence("5", "User", "user", "cited detail"), TurnEvidence("6", "User", "user", "additional detail")])
    claim = Claim("C", "User", "primary_user", "employer", "Acme", evidence=[EvidenceRef("E2", "s2", ["5"])])
    agent._store().add_episode(episode, [1.0, 0.0])
    agent._store().add_claim(claim, [1.0, 0.0])
    selected = [{"id": "C", "type": "state_claim", "selected_rank": 1}, {"id": "E2", "type": "episode", "selected_rank": 2}]
    monkeypatch.setattr(module.MemFolioRetriever, "retrieve", lambda self, question, query_vector: (selected, {}))

    prepared = agent.prepare_batch_query("Which employer?")
    context = prepared["messages"][-1]["content"]
    assert context.count("cited detail") == 1
    assert "additional detail" in context
    assert prepared["extra"]["episode_evidence_deduplicated_against_claim_count"] == 1


@pytest.mark.parametrize("relation", ["equivalent", "refinement", "changed", "contradictory", "uncertain"])
def test_update_schema_accepts_all_state_value_relations(relation):
    operation = {"equivalent": "CORROBORATE", "refinement": "REFINE", "changed": "SUPERSEDE", "contradictory": "CONFLICT", "uncertain": "NEW"}[relation]
    decision = validate_update_decision({"matched_claim_id": None if operation == "NEW" else "C", "operation": operation, "same_state_dimension": True, "state_value_relation": relation, "same_episode_relation": "none", "confidence": 1})
    assert decision["state_value_relation"] == relation


def test_update_schema_requires_valid_state_value_relation():
    decision = {"matched_claim_id": "C", "operation": "CORROBORATE", "same_state_dimension": True, "same_episode_relation": "none", "confidence": 1}
    with pytest.raises(ValueError, match="state_value_relation"):
        validate_update_decision(decision)
    decision["state_value_relation"] = "paraphrase"
    with pytest.raises(ValueError, match="state_value_relation"):
        validate_update_decision(decision)


def _temporal_compiler(decision):
    store = MemFolioStore("ctx")
    old = Claim("OLD", "User", "primary_user", "city", "Boston", recorded_at="2026-01-10", valid_from="2026-01-10", state_slot="residence_location", evidence=[EvidenceRef("s1", "s1", ["0"])])
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    llm = SimpleNamespace(chat=lambda messages, **kwargs: SimpleNamespace(content=decision))
    return store, old, StateCompiler(store, _PatchEmbedder(), llm, min_similarity=0.1)


def test_temporal_supersede_guard_uses_record_time_for_inconsistent_backdating():
    store, old, compiler = _temporal_compiler('{"matched_claim_id":"OLD","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"state_change","confidence":1}')
    new = Claim("NEW", "User", "primary_user", "city", "Tokyo", recorded_at="2026-02-01", valid_from="2026-01-01", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", ["0"])])
    compiler.apply(new, "s2", [1.0, 0.0], [1.0, 0.0])
    assert old.valid_to == "2026-02-01" and compiler.supersede_record_time_fallback_count == 1


def test_temporal_supersede_allows_consistent_valid_time_and_explicit_correction():
    _, old, compiler = _temporal_compiler('{"matched_claim_id":"OLD","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"state_change","confidence":1}')
    new = Claim("NEW", "User", "primary_user", "city", "Tokyo", recorded_at="2026-02-01", valid_from="2026-01-31", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", ["0"])])
    compiler.apply(new, "s2", [1.0, 0.0], [1.0, 0.0])
    assert old.valid_to == "2026-01-31"

    _, old, compiler = _temporal_compiler('{"matched_claim_id":"OLD","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"correction","confidence":1}')
    old.valid_from, old.recorded_at = "2026-01-01", "2026-01-20"
    correction = Claim("NEW", "User", "primary_user", "city", "Tokyo", recorded_at="2026-02-01", valid_from="2026-01-10", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", ["0"])])
    compiler.apply(correction, "s2", [1.0, 0.0], [1.0, 0.0])
    assert old.valid_to == "2026-01-10" and compiler.retroactive_correction_applied_count == 1


def test_temporal_supersede_ignores_unparseable_dates_without_crashing():
    _, old, compiler = _temporal_compiler('{"matched_claim_id":"OLD","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"state_change","confidence":1}')
    old.valid_from = "not-a-date"
    new = Claim("NEW", "User", "primary_user", "city", "Tokyo", recorded_at="not-a-date", valid_from="2026-01-01", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", ["0"])])
    compiler.apply(new, "s2", [1.0, 0.0], [1.0, 0.0])
    assert old.valid_to is None


def test_claim_semantic_fingerprint_is_known_field_and_order_stable():
    left = {"subject": " User ", "subject_id": "primary_user", "predicate": "city", "value": "Boston", "qualifiers": {"b": " 2 ", "a": "1"}, "polarity": "positive", "persistence": "state", "confidence": 0.1, "random": "ignored"}
    right = {"random": "different", "confidence": 0.9, "qualifiers": {"a": "1", "b": " 2 "}, "value": "Boston", "predicate": "city", "subject_id": "primary_user", "subject": "User", "polarity": "positive", "persistence": "state"}
    assert claim_semantic_fingerprint(left) == claim_semantic_fingerprint(right)


@pytest.mark.parametrize("field, replacement", [
    ("polarity", "negative"),
    ("persistence", "history"),
    ("qualifiers", {"frequency": "weekly"}),
    ("state_slot", "travel_destination"),
    ("valid_from", "2025-01-01"),
])
def test_grounding_repair_rejects_semantic_changes(field, replacement):
    original = {"subject": "User", "subject_id": "primary_user", "predicate": "lives_in", "value": "Boston", "qualifiers": {"frequency": "daily"}, "polarity": "positive", "modality": "observed", "persistence": "state", "state_slot": "residence_location", "valid_from": "2026-01-01", "source_turn_ids": ["turn_99"]}
    repaired = {**original, field: replacement, "source_turn_ids": ["0"]}

    class LLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return SimpleNamespace(content=json.dumps({"episode_summary": "fact", "claims": [original] if self.calls == 1 else [repaired]}))

    llm = LLM()
    agent = MemFolioAgent(llm_client=llm, memory_llm_client=llm, embedding_client=Embedder(), enable_state_compilation=False)
    result = agent.memorize("fact", source_session_id=1, memory_items=[{"role": "user", "content": "I live in Boston.", "source_turn_id": "0"}, {"role": "user", "content": "later"}])
    assert not agent._store().claims
    assert result.extra["grounding_repair_semantic_change_rejected_count"] == 1


def test_grounding_repair_accepts_provenance_only_change():
    claim = {"subject": "User", "subject_id": "primary_user", "predicate": "lives_in", "value": "Boston", "qualifiers": {}, "polarity": "positive", "modality": "observed", "persistence": "state", "state_slot": "residence_location", "source_turn_ids": ["turn_99"]}

    class LLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            fixed = {**claim, "source_turn_ids": ["0"]}
            return SimpleNamespace(content=json.dumps({"episode_summary": "fact", "claims": [claim if self.calls == 1 else fixed]}))

    llm = LLM()
    agent = MemFolioAgent(llm_client=llm, memory_llm_client=llm, embedding_client=Embedder(), enable_state_compilation=False)
    result = agent.memorize("fact", source_session_id=1, memory_items=[{"role": "user", "content": "I live in Boston.", "source_turn_id": "0"}, {"role": "user", "content": "later"}])
    assert len(agent._store().claims) == 1
    assert result.extra["grounding_repair_semantic_change_rejected_count"] == 0


def test_rejected_grounding_subset_repair_is_not_cached(tmp_path, monkeypatch):
    from utils.llm_client import OpenAIClient
    from utils.llm_cache import LLMResponseCache

    cache_path = tmp_path / "cache.sqlite"
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "read_write")
    monkeypatch.setenv("LLM_LOCAL_CACHE_PATH", str(cache_path))
    monkeypatch.setenv("LLM_LOCAL_CACHE_NAMESPACE", "subset-repair-test")

    original = {
        "subject": "User", "predicate": "lives_in", "value": "Boston",
        "polarity": "positive", "source_turn_ids": ["unknown"],
    }
    changed = {**original, "polarity": "negative", "source_turn_ids": ["0"]}
    original_response = json.dumps({"episode_summary": "fact", "claims": [original]})
    changed_response = json.dumps({"claims": [changed]})

    class Provider:
        def __init__(self):
            self.calls = []
            self.responses = iter([original_response, changed_response] * 2)

        def create(self, **params):
            self.calls.append(params)
            content = next(self.responses)
            response = SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content=content, refusal=None),
                    finish_reason="stop",
                )],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                model="test-model",
            )
            return response

    client = object.__new__(OpenAIClient)
    client.model, client.temperature, client.max_tokens = "test-model", 0.0, 100
    client.reasoning_effort = client.think = client.local_cache = None
    provider = Provider()
    client.client = SimpleNamespace(
        base_url="https://api.openai.com/v1",
        chat=SimpleNamespace(completions=provider),
    )
    agent = MemFolioAgent(
        llm_client=client, memory_llm_client=client, embedding_client=Embedder(),
        enable_state_compilation=False,
    )
    memory_items = [
        {"role": "user", "content": "I live in Boston.", "source_turn_id": "0"},
        {"role": "user", "content": "Another turn."},
    ]
    session = MemFolioAgent._normalize_source_sessions("fact", memory_items, {})[0]
    result = agent._extract(session)
    assert not result["claims"]
    assert result["grounding_repair_semantic_change_rejected_count"] == 1
    first_count = len(provider.calls)
    assert first_count == 2

    # The original extraction and subset repair both reach the provider again.
    result = agent._extract(session)
    assert result["grounding_repair_semantic_change_rejected_count"] == 1
    assert len(provider.calls) == first_count + 2
    assert provider.calls[1]["messages"] == provider.calls[3]["messages"]
    cache = LLMResponseCache.from_environment()
    records = cache._connect(create=False)
    if records is not None:
        try:
            cached_contents = [
                json.loads(row[0])["content"]
                for row in records.execute("SELECT normalized_response_json FROM llm_response_cache")
            ]
        finally:
            records.close()
    else:
        cached_contents = []
    assert changed_response not in cached_contents


def test_repair_validation_is_quiet_and_partial_recovery_is_explicit():
    valid = {"subject": "User", "predicate": "editor", "value": "vim", "source_turn_ids": ["0"]}
    invalid = {"subject": "User", "predicate": "deadline", "value": "Friday", "source_turn_ids": ["turn_99"]}

    class LLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(content=json.dumps({"episode_summary": "facts", "claims": [valid, invalid]}))
            return SimpleNamespace(content=json.dumps({"claims": [{"bad": 1}, "malformed", {"value": 4}]}))

    llm = LLM()
    agent = MemFolioAgent(llm_client=llm, memory_llm_client=llm, embedding_client=Embedder(), enable_state_compilation=False)
    result = agent.memorize("facts", source_session_id=1, memory_items=[{"role": "user", "content": "facts"}, {"role": "user", "content": "more"}])
    assert len(agent._store().claims) == 1
    assert result.extra["extract_claim_validation_failures"] == 0
    assert result.extra["invalid_claim_subset_repair_successes"] == 0
    assert result.extra["invalid_claim_subset_repair_failures"] == 1


def test_memfolio_semantic_version_and_query_evidence_budget_hash_ownership():
    class Config:
        method_name = "memfolio"
        method_type = "agentic_memory"
        embedding = None
        memorize_model = None

        def __init__(self, version, budget=2):
            self.build_config = {"memfolio_semantic_version": version}
            self.retrieval_config = {"max_episode_source_excerpts_total": budget}

        def snapshot_build_config(self):
            return self.build_config

        def query_config(self):
            return self.retrieval_config

    dataset = SimpleNamespace(dataset_name="synthetic")
    assert compute_build_config_hash(Config("2.11"), dataset) != compute_build_config_hash(Config("2.12"), dataset)
    assert compute_build_config_hash(Config("2.12", 2), dataset) == compute_build_config_hash(Config("2.12", 3), dataset)
    assert compute_query_config_hash(Config("2.12", 2), dataset) != compute_query_config_hash(Config("2.12", 3), dataset)


def test_memfolio_config_ownership_and_inert_query_settings():
    base_data = {
        "method_name": "memfolio",
        "method_type": "agentic_memory",
        "build_config": {"extraction_max_tokens": 1200},
        "retrieval_config": {
            "claim_top_k": 20,
            "query_memory_guard_enabled": True,
            "query_memory_reserve_mb": 512,
        },
    }
    base = MethodConfig.from_dict(base_data)
    dataset = DatasetConfig.from_dict({"dataset_name": "medmemorybench"})

    misplaced_build = {
        **base_data,
        "retrieval_config": {"extraction_max_tokens": 1200},
    }
    with pytest.raises(ValueError, match="build settings in retrieval_config"):
        MethodConfig.from_dict(misplaced_build)
    misplaced_state_cap = {
        **base_data,
        "retrieval_config": {**base_data["retrieval_config"], "max_state_claims_per_episode": 10},
    }
    with pytest.raises(ValueError, match="build settings in retrieval_config"):
        MethodConfig.from_dict(misplaced_state_cap)
    misplaced_retrieval = {
        **base_data,
        "build_config": {"selector_mode": "topk"},
    }
    with pytest.raises(ValueError, match="retrieval settings in build_config"):
        MethodConfig.from_dict(misplaced_retrieval)
    duplicated = {
        **base_data,
        "build_config": {
            "extraction_max_tokens": 1200,
            "claim_top_k": 20,
        },
    }
    with pytest.raises(ValueError, match="settings declared in both sections"):
        MethodConfig.from_dict(duplicated)

    valid_config = Path("configs/method_config/memfolio_qwen_medical.yaml")
    assert MethodConfig.from_dict(yaml.safe_load(valid_config.read_text()))

    build_changed = MethodConfig.from_dict({
        **base_data,
        "build_config": {"extraction_max_tokens": 1800},
    })
    assert compute_build_config_hash(base, dataset) != compute_build_config_hash(
        build_changed, dataset
    )

    state_cap_ten = MethodConfig.from_dict({
        **base_data,
        "build_config": {"extraction_max_tokens": 1200, "max_state_claims_per_episode": 10},
    })
    state_cap_eleven = MethodConfig.from_dict({
        **base_data,
        "build_config": {"extraction_max_tokens": 1200, "max_state_claims_per_episode": 11},
    })
    assert state_cap_ten.build_config["max_state_claims_per_episode"] == 10
    assert compute_build_config_hash(state_cap_ten, dataset) != compute_build_config_hash(
        state_cap_eleven, dataset
    )

    gpt_config = MethodConfig.from_dict(yaml.safe_load(
        Path("configs/method_config/memfolio_gpt-5.1.yaml").read_text()
    ))
    assert gpt_config.build_config["extraction_max_tokens"] == 12800
    assert gpt_config.build_config["max_claims_per_episode"] == 20
    assert gpt_config.build_config["max_state_claims_per_episode"] == 20
    assert gpt_config.build_config["update_max_tokens"] == 1024
    assert gpt_config.build_config["state_candidate_min_similarity"] == 0.45

    inert_changed = MethodConfig.from_dict({
        **base_data,
        "retrieval_config": {
            "claim_top_k": 20,
            "query_memory_guard_enabled": False,
            "query_memory_reserve_mb": 2048,
            "query_memory_max_fraction": 0.9,
            "query_memory_min_available_mb": 1024,
            "query_worker_memory_estimate_mb": 3072,
            "query_manager_reuse_mode": "worker_local",
        },
    })
    assert compute_query_config_hash(base, dataset) == compute_query_config_hash(
        inert_changed, dataset
    )
    retrieval_changed = MethodConfig.from_dict({
        **base_data,
        "retrieval_config": {
            **base_data["retrieval_config"],
            "claim_top_k": 21,
        },
    })
    assert compute_query_config_hash(base, dataset) != compute_query_config_hash(
        retrieval_changed, dataset
    )


def test_preparation_omits_slot_embeddings_for_non_state_claims():
    class RecordingEmbedder(Embedder):
        def __init__(self):
            self.document_calls = []

        def embed_documents(self, texts):
            self.document_calls.append(list(texts))
            return super().embed_documents(texts)

    class LLM:
        def chat(self, messages, **kwargs):
            return SimpleNamespace(content=json.dumps({
                "episode_summary": "state and history",
                "claims": [
                    {"subject": "User", "predicate": "lives_in", "value": "Boston", "persistence": "state", "state_slot": "residence_location", "source_turn_ids": ["u1"]},
                    {"subject": "User", "predicate": "former_employer", "value": "Acme", "persistence": "history", "source_turn_ids": ["u1"]},
                ],
            }))

    embedder = RecordingEmbedder()
    agent = MemFolioAgent(llm_client=LLM(), memory_llm_client=LLM(), embedding_client=embedder)
    prepared = agent.prepare_memory_sessions("", source_session_id="s1", memory_items=[{"speaker": "User", "text": "I live in Boston and formerly worked at Acme.", "source_turn_id": "u1"}])[0]
    history_index = next(index for index, claim in enumerate(prepared.claims) if claim.persistence == "history")
    assert prepared.claim_slot_embeddings[history_index] == []
    assert "" not in [text for call in embedder.document_calls for text in call]


def test_state_slot_is_compiler_only_metadata():
    claim = Claim("C", "User", "primary_user", "lives_in", "Boston", state_slot="residence_location")
    assert "State slot" not in claim.semantic_text()
    assert StateCompiler.slot_text(claim) == "residence location"
    assert "State slot" not in render_claim(claim, [], {claim.claim_id: claim})


def test_update_response_format_fallback_preserves_generation_settings():
    calls = []

    class Client:
        def chat(self, messages, **kwargs):
            calls.append(kwargs)
            if "response_format" in kwargs:
                raise TypeError("response_format is unsupported")
            return SimpleNamespace(content=json.dumps({
                "matched_claim_id": "OLD",
                "operation": "SUPERSEDE", "state_value_relation": "changed",
                "same_state_dimension": True,
                "same_episode_relation": "none",
                "confidence": 1.0,
                "rationale": "changed",
            }))

    store = MemFolioStore("p")
    store.add_claim(Claim("OLD", "User", "primary_user", "city", "Boston", state_slot="residence_location", evidence=[EvidenceRef("s1", "s1", [1])]), [1.0, 0.0], [1.0, 0.0])
    compiler = StateCompiler(store, Embedder(), Client(), min_similarity=0.1, update_temperature=0.2, update_max_tokens=123)
    result = compiler.apply(Claim("NEW", "User", "primary_user", "city", "Tokyo", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", [2])]), "s2", [1.0, 0.0], [1.0, 0.0])
    assert result.operation == "SUPERSEDE"
    assert calls[0]["temperature"] == 0.2 and calls[0]["max_tokens"] == 123
    assert "response_format" not in calls[1]
    assert calls[1]["temperature"] == 0.2 and calls[1]["max_tokens"] == 123


def test_update_repair_response_format_fallback_preserves_generation_settings():
    calls = []

    class Client:
        def chat(self, messages, **kwargs):
            calls.append(kwargs)
            if "response_format" in kwargs:
                raise TypeError("response_format is unsupported")
            content = "not json" if len(calls) == 2 else json.dumps({
                "matched_claim_id": "OLD", "operation": "SUPERSEDE", "state_value_relation": "changed",
                "same_state_dimension": True, "same_episode_relation": "none",
                "confidence": 1.0, "rationale": "changed",
            })
            return SimpleNamespace(content=content)

    store = MemFolioStore("p")
    store.add_claim(Claim("OLD", "User", "primary_user", "city", "Boston", state_slot="residence_location", evidence=[EvidenceRef("s1", "s1", [1])]), [1.0, 0.0], [1.0, 0.0])
    compiler = StateCompiler(store, Embedder(), Client(), min_similarity=0.1, update_temperature=0.2, update_max_tokens=123)
    result = compiler.apply(Claim("NEW", "User", "primary_user", "city", "Tokyo", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", [2])]), "s2", [1.0, 0.0], [1.0, 0.0])
    assert result.operation == "SUPERSEDE"
    assert calls[2]["temperature"] == 0.2 and calls[2]["max_tokens"] == 123
    assert "response_format" not in calls[3]
    assert calls[3]["temperature"] == 0.2 and calls[3]["max_tokens"] == 123


def test_ungrounded_claim_is_dropped_but_episode_is_retained():
    class LLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(content=json.dumps({"episode_summary": "fact", "claims": [{"subject": "patient", "predicate": "city", "value": "Boston", "source_turn_ids": ["missing"]}]}))
            return SimpleNamespace(content="not json")

    llm = LLM()
    agent = MemFolioAgent(llm_client=llm, memory_llm_client=llm, embedding_client=Embedder())
    result = agent.memorize("I live in Boston.", source_session_id=1, memory_items=[{"speaker": "User", "text": "I live in Boston.", "source_turn_id": "t1"}])
    assert len(agent._store().episodes) == 1
    assert not agent._store().claims
    assert result.extra["unknown_source_turn_id_claim_count"] == 1
    assert result.extra["rejected_ungrounded_claim_count"] == 1


def test_wrapper_references_preserve_mixed_multi_turn_claims_without_repair():
    class LLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return SimpleNamespace(content=json.dumps({
                "episode_summary": "preferences",
                "claims": [
                    {"subject": "User", "predicate": "editor", "value": "vim", "source_turn_ids": ["[turn_id=0]"]},
                    {"subject": "User", "predicate": "deadline", "value": "Friday", "source_turn_ids": ["turn_2"]},
                ],
            }))

    llm = LLM()
    agent = MemFolioAgent(llm_client=llm, memory_llm_client=llm, embedding_client=Embedder(), enable_state_compilation=False)
    result = agent.memorize("wrapper", source_session_id=1, memory_items=[
        {"role": "user", "content": "I use vim."},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "The deadline is Friday."},
    ])
    assert llm.calls == 1
    assert {claim.evidence[0].source_turn_ids[0] for claim in agent._store().claims.values()} == {"0", "2"}
    assert result.extra["normalized_source_turn_reference_count"] == 2
    assert result.extra["unknown_source_turn_id_claim_count"] == 0


def test_invalid_claim_subset_does_not_delete_valid_claims_when_repair_fails():
    class LLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(content=json.dumps({"episode_summary": "facts", "claims": [
                    {"subject": "User", "predicate": "editor", "value": "vim", "source_turn_ids": ["0"]},
                    {"subject": "User", "predicate": "deadline", "value": "Friday", "source_turn_ids": ["turn_99"]},
                    {"subject": "User", "predicate": "shell", "value": "zsh", "source_turn_ids": ["2"]},
                ]}))
            return SimpleNamespace(content="not json")

    llm = LLM()
    agent = MemFolioAgent(llm_client=llm, memory_llm_client=llm, embedding_client=Embedder(), enable_state_compilation=False)
    result = agent.memorize("wrapper", source_session_id=1, memory_items=[
        {"role": "user", "content": "I use vim."},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "I use zsh."},
    ])
    assert len(agent._store().claims) == 2
    assert result.extra["valid_claims_preserved_despite_other_claim_errors"] == 2
    assert result.extra["invalid_claim_subset_repair_calls"] == 1
    assert result.extra["invalid_claim_subset_repair_failures"] == 1


def test_invalid_claim_subset_repair_merges_only_newly_valid_claims():
    class LLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(content=json.dumps({"episode_summary": "facts", "claims": [
                    {"subject": "User", "predicate": "editor", "value": "vim", "source_turn_ids": ["0"]},
                    {"subject": "User", "predicate": "deadline", "value": "Friday", "source_turn_ids": ["turn_99"]},
                ]}))
            return SimpleNamespace(content=json.dumps({"claims": [
                {"subject": "User", "predicate": "editor", "value": "vim", "source_turn_ids": ["0"], "random_debug": True},
                {"subject": "User", "predicate": "deadline", "value": "Friday", "source_turn_ids": ["1"]},
            ]}))

    llm = LLM()
    agent = MemFolioAgent(llm_client=llm, memory_llm_client=llm, embedding_client=Embedder(), enable_state_compilation=False)
    result = agent.memorize("wrapper", source_session_id=1, memory_items=[
        {"role": "user", "content": "I use vim."},
        {"role": "user", "content": "The deadline is Friday."},
    ])
    assert len(agent._store().claims) == 2
    assert result.extra["invalid_claim_subset_repair_successes"] == 1
    assert result.extra["repaired_source_turn_id_claim_count"] == 1


def test_literal_external_wrapper_like_source_id_is_preserved():
    class LLM:
        def chat(self, messages, **kwargs):
            return SimpleNamespace(content=json.dumps({"episode_summary": "fact", "claims": [
                {"subject": "User", "predicate": "editor", "value": "vim", "source_turn_ids": ["turn_2"]},
            ]}))

    agent = MemFolioAgent(llm_client=LLM(), memory_llm_client=LLM(), embedding_client=Embedder(), enable_state_compilation=False)
    result = agent.memorize("wrapper", source_session_id=1, memory_items=[{"role": "user", "content": "I use vim.", "source_turn_id": "turn_2"}])
    claim = next(iter(agent._store().claims.values()))
    assert claim.evidence[0].source_turn_ids == ["turn_2"]
    assert result.extra["normalized_source_turn_reference_count"] == 0


def test_multi_source_grounding_is_atomic():
    class LLM:
        def chat(self, messages, **kwargs):
            if "claim subset" in messages[-1]["content"]:
                return SimpleNamespace(content="not json")
            return SimpleNamespace(content=json.dumps({"episode_summary": "fact", "claims": [
                {"subject": "User", "predicate": "editor", "value": "vim", "source_turn_ids": ["0", "turn_99"]},
            ]}))

    agent = MemFolioAgent(llm_client=LLM(), memory_llm_client=LLM(), embedding_client=Embedder())
    result = agent.memorize("wrapper", source_session_id=1, memory_items=[{"role": "user", "content": "I use vim."}])
    assert not agent._store().claims
    assert result.extra["rejected_ungrounded_claim_count"] == 1


def test_same_session_restatement_is_classified_from_source_turns():
    store = MemFolioStore("p")
    claim = Claim("OLD", "User", "primary_user", "retinal_status", "present", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(claim, [1.0, 0.0])
    from methods.memfolio.schemas import Episode, TurnEvidence
    store.add_episode(Episode("s1", "p", "s1", 0, None, None, ["User"], "primary_user", "", "", [TurnEvidence(1, "User", "user", "mild retinal changes are present"), TurnEvidence(2, "User", "user", "the retinal changes were recalled")]), [1.0, 0.0])
    captured = []
    compiler = StateCompiler(store, Embedder(), SimpleNamespace(chat=lambda messages, **kwargs: (captured.append(messages[-1]["content"]) or SimpleNamespace(content='{"operation":"DUPLICATE","state_value_relation":"equivalent","matched_claim_id":"OLD","same_state_dimension":true,"same_episode_relation":"restatement","confidence":1}'))))
    repeated = Claim("NEW", "User", "primary_user", "retinal_status", "recalled", evidence=[EvidenceRef("s1", "s1", [2])])
    assert compiler.apply(repeated, "s1", [1.0, 0.0]).operation == "DUPLICATE"
    assert "new_claim_source_turns" in captured[0]
    assert "candidate_claim_source_turns" in captured[0]
