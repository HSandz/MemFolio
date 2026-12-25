import json
from types import SimpleNamespace

import pytest

import methods.memfolio.compiler as compiler_module
from methods.memfolio.compiler import StateCompiler
from methods.memfolio.embeddings import cosine
from methods.memfolio.schemas import Claim, Episode, EvidenceRef, StateOperation, TurnEvidence
from methods.memfolio.store import MemFolioStore


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


def claim(store, episode, value, subject="Alice", predicate="dose"):
    return Claim(store.stable_id("C", [episode, value, subject]), subject, subject.casefold(), predicate, value, evidence=[EvidenceRef(episode, episode, [1])])


def _state_with_transient_artifacts(store):
    state = store.export()
    state["embedding_artifacts"] = store.export_embedding_artifacts()
    return state


def test_memory_codes_are_persisted_backfilled_and_do_not_replace_internal_keys():
    store = MemFolioStore("ctx")
    episode = Episode(
        "Ece09c9653eeb00b0", "ctx", "session-one", 0, None, "2026-01-01",
        ["User"], "primary_user", "", "Medication discussion.",
        [TurnEvidence("t1", "User", "user", "I take 5 mg.")],
    )
    claim = Claim(
        "Cce09c9653eeb00b0", "User", "primary_user", "dose", "5 mg",
        evidence=[EvidenceRef(episode.episode_id, "session-one", ["t1"])],
    )
    store.add_episode(episode, [1.0, 0.0], [[1.0, 0.0]])
    store.add_claim(claim, [1.0, 0.0])
    store.add_operation(StateOperation("Oce09c9653eeb00b0", episode.episode_id, {}, None, claim.claim_id, "NEW", 1.0, "stored", None))

    exported = store.export()
    assert exported["episodes"][0]["code"] == "e0"
    assert exported["claims"][0]["code"] == "c0"
    assert exported["state_operations"][0]["code"] == "o0"
    assert episode.episode_id in store.episodes
    assert claim.claim_id in store.claims

    legacy = _state_with_transient_artifacts(store)
    for section in ("episodes", "claims", "state_operations"):
        for item in legacy[section]:
            item.pop("code")
    restored = MemFolioStore.from_export(legacy)

    assert restored.episodes[episode.episode_id].code == "e0"
    assert restored.claims[claim.claim_id].code == "c0"
    assert restored.operations[0].code == "o0"
    assert restored.turn_metadata[next(iter(restored.turn_metadata))]["episode_id"] == episode.episode_id
    assert restored.export()["claims"][0]["code"] == "c0"


def test_update_classifier_sees_codes_and_maps_its_code_response_to_internal_id():
    store = MemFolioStore("ctx")
    old_episode = Episode("Ece09c9653eeb00b0", "ctx", "session-one", 0, None, None, ["User"], "primary_user", "", "old", [TurnEvidence("t1", "User", "user", "I take 5 mg.")])
    new_episode = Episode("E65b6e52c807bd6d1", "ctx", "session-two", 1, None, None, ["User"], "primary_user", "", "new", [TurnEvidence("t1", "User", "user", "I take 6 mg.")])
    store.add_episode(old_episode, [1.0, 0.0], [[1.0, 0.0]])
    store.add_episode(new_episode, [1.0, 0.0], [[1.0, 0.0]])
    old = Claim("Cce09c9653eeb00b0", "User", "primary_user", "dose", "5 mg", evidence=[EvidenceRef(old_episode.episode_id, "session-one", ["t1"])])
    store.add_claim(old, [1.0, 0.0])
    captured = []

    class Classifier:
        def chat(self, messages, **kwargs):
            captured.append(messages[-1]["content"])
            return SimpleNamespace(content=json.dumps({
                "matched_claim_id": "c0", "operation": "SUPERSEDE",
                "same_state_dimension": True, "state_value_relation": "changed",
                "same_episode_relation": "none", "confidence": 1.0,
            }))

    incoming = Claim("C65b6e52c807bd6d1", "User", "primary_user", "dose", "6 mg", evidence=[EvidenceRef(new_episode.episode_id, "session-two", ["t1"])])
    result = StateCompiler(store, FakeEmbedder(), Classifier(), min_similarity=0.1).apply(
        incoming, new_episode.episode_id, [1.0, 0.0], [1.0, 0.0],
    )

    assert result.matched_claim_id == old.claim_id
    payload = captured[0]
    assert '"code": "c0"' in payload and '"episode_code": "e0"' in payload
    for identifier in (old.claim_id, incoming.claim_id, old_episode.episode_id, new_episode.episode_id):
        assert identifier not in payload


def test_stable_ids_and_snapshot_round_trip_preserve_vectors():
    store = MemFolioStore("patient")
    assert store.stable_id("E", [1, "x"]) == store.stable_id("E", [1, "x"])
    c = claim(store, "s1", "500 mg")
    c.state_slot = "medication_dose"
    store.add_claim(c, [1.0, 0.0], [0.0, 1.0])
    restored = MemFolioStore.from_export(_state_with_transient_artifacts(store))
    assert restored.context_id == "patient"
    assert restored.claims[c.claim_id].value == "500 mg"
    assert restored.claim_embeddings[c.claim_id] == [1.0, 0.0]
    assert restored.claims[c.claim_id].state_slot == "medication_dose"
    assert restored.claim_slot_embeddings[c.claim_id] == [0.0, 1.0]


def test_schema_v5_inline_snapshot_remains_readable():
    store = MemFolioStore("patient")
    episode = Episode(
        "E1",
        "patient",
        "source-1",
        0,
        None,
        None,
        ["Alice"],
        "primary_user",
        "",
        "summary",
        [TurnEvidence("t1", "Alice", "user", "source text")],
    )
    store.add_episode(episode, [0.125, -0.25], [[0.5, 0.75]])
    store.add_claim(
        Claim(
            "C1",
            "Alice",
            "alice",
            "dose",
            "500 mg",
            evidence=[EvidenceRef("E1", "source-1", ["t1"])],
        ),
        [0.25, -0.5],
        [-0.75, 0.125],
    )
    artifacts = store.export_embedding_artifacts()
    legacy = store.export()
    legacy["schema_version"] = 5
    legacy.pop("embedding_artifacts")
    for name, descriptor in artifacts.items():
        legacy[name] = {
            identifier: descriptor["values"][row].tolist()
            for row, identifier in enumerate(descriptor["ids"])
        }

    restored = MemFolioStore.from_export(legacy)

    for name in MemFolioStore.EMBEDDING_ARTIFACT_NAMES:
        assert getattr(restored, name) == getattr(store, name)


def test_episode_store_rejects_reused_method_source_uid():
    store = MemFolioStore("patient")
    episode = Episode("E1", "patient", "src_p1_r0", 0, None, None, [], "primary_user", "", "")
    store.add_episode(episode, [1.0, 0.0])

    with pytest.raises(ValueError, match="source identity collision"):
        store.add_episode(episode, [1.0, 0.0])


def test_history_claim_bypasses_state_compilation_and_slot_storage():
    store = MemFolioStore("patient")
    store.add_claim(Claim("STATE", "Alice", "alice", "city", "Boston", evidence=[EvidenceRef("s1", "s1", [1])]), [1.0, 0.0], [1.0, 0.0])
    calls = []
    compiler = StateCompiler(store, FakeEmbedder(), SimpleNamespace(chat=lambda *args, **kwargs: calls.append((args, kwargs))))
    history = Claim("HISTORY", "Alice", "alice", "former_employer", "Acme", persistence="history", state_slot="former_employer", evidence=[EvidenceRef("s2", "s2", [2])])

    result = compiler.apply(history, "s2", [0.0, 1.0])

    assert result.operation == "NEW"
    assert history.status == "standalone"
    assert history.state_slot is None
    assert "HISTORY" not in store.claim_slot_embeddings
    assert compiler.state_candidate_queries == 0
    assert compiler.state_candidate_no_match_count == 0
    assert compiler.update_llm_calls == 0
    assert not calls
    restored = MemFolioStore.from_export(_state_with_transient_artifacts(store))
    assert restored.claims["HISTORY"].state_slot is None
    assert "HISTORY" not in restored.claim_slot_embeddings


def test_state_claim_without_slot_still_falls_back_to_predicate():
    store = MemFolioStore("patient")
    claim = Claim("STATE", "Alice", "alice", "preferred_language", "English", evidence=[EvidenceRef("s1", "s1", [1])])
    result = StateCompiler(store, FakeEmbedder(), SimpleNamespace(chat=lambda *args, **kwargs: None)).apply(claim, "s1", [1.0, 0.0])
    assert result.operation == "NEW"
    assert claim.state_slot == "preferred_language"
    assert "STATE" in store.claim_slot_embeddings


def test_same_session_duplicate_and_later_corroboration_share_one_claim():
    store = MemFolioStore("p")
    compiler = StateCompiler(store, FakeEmbedder(), SimpleNamespace(chat=lambda messages: SimpleNamespace(content='{}')))
    first = claim(store, "s1", "500 mg")
    assert compiler.apply(first, "s1", [1.0, 0.0]) == "NEW"
    duplicate = claim(store, "s1", "500 mg", subject="Alice")
    assert compiler.apply(duplicate, "s1", [1.0, 0.0]) == "DUPLICATE"
    later = claim(store, "s2", "500 mg")
    assert compiler.apply(later, "s2", [1.0, 0.0]) == "CORROBORATE"
    assert len(store.claims) == 1
    assert len(store.claims[first.claim_id].evidence) == 2


def test_same_session_corroboration_is_downgraded_to_duplicate():
    store = MemFolioStore("p")
    store.add_episode(Episode("s1", "p", "s1", 0, None, None, ["Alice"], "primary_user", "", "", [TurnEvidence("1", "Alice", "user", "I work remotely.") , TurnEvidence("2", "Alice", "user", "My job is fully remote.")]), [1.0, 0.0])
    old = Claim("OLD", "Alice", "alice", "work_style", "remote", evidence=[EvidenceRef("s1", "s1", ["1"])])
    store.add_claim(old, [1.0, 0.0])
    llm = SimpleNamespace(chat=lambda messages: SimpleNamespace(content='{"matched_claim_id":"OLD","operation":"CORROBORATE","state_value_relation":"equivalent","same_state_dimension":true,"same_episode_relation":"restatement","confidence":1}'))
    result = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1).apply(Claim("NEW", "Alice", "alice", "work_style", "fully remote", evidence=[EvidenceRef("s1", "s1", ["2"])]), "s1", [1.0, 0.0])
    assert result.operation == "DUPLICATE"
    assert old.status == "active" and len(old.evidence) == 2


def test_invalid_classifier_fallback_supplies_default_same_episode_relation():
    store = MemFolioStore("p")
    old = Claim("OLD", "Alice", "alice", "work_style", "office", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0])
    compiler = StateCompiler(store, FakeEmbedder(), SimpleNamespace(chat=lambda messages: SimpleNamespace(content="not json")), min_similarity=0.1)
    result = compiler.apply(Claim("NEW", "Alice", "alice", "work_style", "hybrid", evidence=[EvidenceRef("s2", "s2", [2])]), "s2", [1.0, 0.0])
    assert result.operation == "NEW"
    assert compiler.update_parse_failures == 1


def test_malformed_classifier_output_gets_one_bounded_structured_repair():
    responses = iter([
        "unfinished reasoning without JSON",
        '{"matched_claim_id":"OLD","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9}',
    ])

    class RepairingLLM:
        def __init__(self):
            self.calls = []

        def chat(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return SimpleNamespace(content=next(responses))

    store = MemFolioStore("p")
    old = Claim("OLD", "Alice", "alice", "city", "Boston", state_slot="residence_location", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    llm = RepairingLLM()
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1)
    result = compiler.apply(
        Claim("NEW", "Alice", "alice", "city", "Tokyo", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", [2])]),
        "s2",
        [1.0, 0.0],
        [1.0, 0.0],
    )

    assert result.operation == "SUPERSEDE"
    assert compiler.update_parse_failures == 1
    assert compiler.update_repair_calls == 1
    assert compiler.update_repair_successes == 1
    assert compiler.update_repair_failures == 0
    assert len(llm.calls) == 2
    assert "unfinished reasoning" in llm.calls[1][0][-1]["content"]
    assert "new_claim" not in llm.calls[1][0][-1]["content"]


def test_malformed_classifier_and_repair_fall_back_to_new_without_mutation():
    class BrokenLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return SimpleNamespace(content="not JSON")

    store = MemFolioStore("p")
    old = Claim("OLD", "Alice", "alice", "city", "Boston", state_slot="residence_location", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    llm = BrokenLLM()
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1)
    result = compiler.apply(
        Claim("NEW", "Alice", "alice", "city", "Tokyo", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", [2])]),
        "s2",
        [1.0, 0.0],
        [1.0, 0.0],
    )

    assert result.operation == "NEW"
    assert old.status == "active"
    assert compiler.update_parse_failures == 1
    assert compiler.update_repair_calls == 1
    assert compiler.update_repair_successes == 0
    assert compiler.update_repair_failures == 1
    assert len(compiler.invalid_update_output_previews) == 1
    assert len(compiler.invalid_update_output_sha256) == 1
    assert llm.calls == 2


def test_schema_invalid_repair_does_not_count_as_success():
    class IncompleteLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return SimpleNamespace(content="{}")

    store = MemFolioStore("p")
    old = Claim("OLD", "Alice", "alice", "city", "Boston", state_slot="residence_location", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    compiler = StateCompiler(store, FakeEmbedder(), IncompleteLLM(), min_similarity=0.1)
    result = compiler.apply(
        Claim("NEW", "Alice", "alice", "city", "Tokyo", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", [2])]),
        "s2",
        [1.0, 0.0],
        [1.0, 0.0],
    )
    assert result.operation == "NEW"
    assert old.status == "active"
    assert compiler.update_repair_successes == 0
    assert compiler.update_repair_failures == 1


def test_same_session_transition_requires_explicit_relation_and_later_evidence():
    store = MemFolioStore("p")
    store.add_episode(Episode("s1", "p", "s1", 0, None, None, ["Alice"], "primary_user", "", "", [TurnEvidence("1", "Alice", "user", "I live in Boston."), TurnEvidence("2", "Alice", "user", "I moved to Tokyo.")]), [1.0, 0.0])
    old = Claim("OLD", "Alice", "alice", "lives_in", "Boston", evidence=[EvidenceRef("s1", "s1", ["1"])])
    store.add_claim(old, [1.0, 0.0])
    llm = SimpleNamespace(chat=lambda messages: SimpleNamespace(content='{"matched_claim_id":"OLD","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":1}'))
    result = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1).apply(Claim("NEW", "Alice", "alice", "lives_in", "Tokyo", evidence=[EvidenceRef("s1", "s1", ["2"])]), "s1", [1.0, 0.0])
    assert result.operation == "NEW" and old.status == "active"


def test_classifier_operations_preserve_history_and_conflicts():
    decisions = iter([
        '{"matched_claim_id":"OLD","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9,"rationale":"explicit change"}',
        '{"matched_claim_id":"OLD2","operation":"CONFLICT","state_value_relation":"contradictory","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9,"rationale":"incompatible"}',
    ])
    llm = SimpleNamespace(chat=lambda messages: SimpleNamespace(content=next(decisions)))
    store = MemFolioStore("p")
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1)
    old = Claim("OLD", "Alice", "alice", "dose", "500 mg", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0])
    new = Claim("NEW", "Alice", "alice", "dose", "850 mg", evidence=[EvidenceRef("s2", "s2", [2])])
    assert compiler.apply(new, "s2", [1.0, 0.0]) == "SUPERSEDE"
    assert old.status == "superseded"
    assert any(edge["relation_type"] == "SUPERSEDES" for edge in store.edges)
    old2 = Claim("OLD2", "Alice", "alice", "dose", "100 mg", evidence=[EvidenceRef("s3", "s3", [3])])
    store.add_claim(old2, [1.0, 0.0])
    conflict = Claim("NEW2", "Alice", "alice", "dose", "2000 mg", evidence=[EvidenceRef("s4", "s4", [4])])
    assert compiler.apply(conflict, "s4", [1.0, 0.0]) == "CONFLICT"
    assert old2.status == "contested"


def test_subject_scope_and_non_observation_claims_are_not_merged():
    store = MemFolioStore("p")
    compiler = StateCompiler(store, FakeEmbedder(), SimpleNamespace(chat=lambda messages: SimpleNamespace(content='{}')))
    user = Claim("U", "Alice", "alice", "hypertension", "false", evidence=[EvidenceRef("s1", "s1", [1])])
    father = Claim("F", "Father", "father", "hypertension", "true", evidence=[EvidenceRef("s2", "s2", [2])])
    plan = Claim("P", "Alice", "alice", "dose", "850 mg", modality="planned", evidence=[EvidenceRef("s3", "s3", [3])])
    assert compiler.apply(user, "s1", [1.0, 0.0]) == "NEW"
    assert compiler.apply(father, "s2", [1.0, 0.0]) == "NEW"
    assert compiler.apply(plan, "s3", [1.0, 0.0]) == "EPISODIC"
    assert store.claims["U"].status == "active"
    assert store.claims["F"].status == "active"
    assert store.claims["P"].status == "standalone"


def test_state_reversion_creates_new_version_instead_of_reactivating_history():
    decisions = iter([
        '{"matched_claim_id":"C500","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9}',
        '{"matched_claim_id":"C850","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9}',
    ])
    store = MemFolioStore("p")
    compiler = StateCompiler(store, FakeEmbedder(), SimpleNamespace(chat=lambda messages: SimpleNamespace(content=next(decisions))), min_similarity=0.1)
    c500 = Claim("C500", "Alice", "alice", "dose", "500 mg", evidence=[EvidenceRef("s1", "s1", [1])])
    c850 = Claim("C850", "Alice", "alice", "dose", "850 mg", recorded_at="2024-03-01", evidence=[EvidenceRef("s2", "s2", [2])])
    c500_again = Claim("C500B", "Alice", "alice", "dose", "500 mg", recorded_at="2024-06-01", evidence=[EvidenceRef("s3", "s3", [3])])
    assert compiler.apply(c500, "s1", [1.0, 0.0]) == "NEW"
    assert compiler.apply(c850, "s2", [1.0, 0.0]) == "SUPERSEDE"
    result = compiler.apply(c500_again, "s3", [1.0, 0.0])
    assert result.operation == "SUPERSEDE"
    assert len(store.claims) == 3
    assert store.claims["C500"].status == "superseded"
    assert store.claims["C850"].status == "superseded"
    assert store.claims["C500B"].status == "active"


def test_supersede_only_closes_validity_when_valid_from_is_explicit():
    store = MemFolioStore("p")
    decisions = iter([
        '{"matched_claim_id":"OLD","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9}',
        '{"matched_claim_id":"OLD2","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9}',
    ])
    compiler = StateCompiler(store, FakeEmbedder(), SimpleNamespace(chat=lambda messages: SimpleNamespace(content=next(decisions))), min_similarity=0.1)
    old = Claim("OLD", "Alice", "alice", "city", "Boston", evidence=[EvidenceRef("s1", "s1", [1])])
    old2 = Claim("OLD2", "Alice", "alice", "city", "Seattle", evidence=[EvidenceRef("s2", "s2", [2])])
    store.add_claim(old, [1.0, 0.0]); store.add_claim(old2, [1.0, 0.0])
    explicit = Claim("NEW1", "Alice", "alice", "city", "Toronto", recorded_at="2024-06-20", valid_from="2024-06-17", evidence=[EvidenceRef("s3", "s3", [3])])
    unknown = Claim("NEW2", "Alice", "alice", "city", "Boston", recorded_at="2024-06-20", evidence=[EvidenceRef("s4", "s4", [4])])
    compiler.apply(explicit, "s3", [1.0, 0.0]); compiler.apply(unknown, "s4", [1.0, 0.0])
    assert old.valid_to == "2024-06-17"
    assert old2.valid_to is None


def test_llm_classified_corroboration_and_duplicate_keep_graph_edges():
    store = MemFolioStore("p")
    decisions = iter([
        '{"matched_claim_id":"OLD","operation":"CORROBORATE","state_value_relation":"equivalent","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9}',
        '{"matched_claim_id":"OLD","operation":"DUPLICATE","state_value_relation":"equivalent","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9}',
    ])
    compiler = StateCompiler(store, FakeEmbedder(), SimpleNamespace(chat=lambda messages: SimpleNamespace(content=next(decisions))), min_similarity=0.1)
    old = Claim("OLD", "Alice", "alice", "dose", "500 mg", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0])
    for cid, session, value in (("C2", "s2", "500 milligrams"), ("C3", "s3", "500mg")):
        result = compiler.apply(Claim(cid, "Alice", "alice", "dose", value, evidence=[EvidenceRef(session, session, [2])]), session, [1.0, 0.0])
        assert result.operation in {"CORROBORATE", "DUPLICATE"}
    assert len(store.claims["OLD"].evidence) == 3
    for session in ("s1", "s2", "s3"):
        assert {edge["relation_type"] for edge in store.edges if edge["source_id"] == "OLD" and edge["target_id"] == session} == {"CLAIM_SUPPORTED_BY_EPISODE"}
        assert {edge["relation_type"] for edge in store.edges if edge["source_id"] == session and edge["target_id"] == "OLD"} == {"EPISODE_SUPPORTS_CLAIM"}


def test_low_confidence_classifier_falls_back_to_new_with_reason():
    store = MemFolioStore("p")
    old = Claim("OLD", "Alice", "alice", "dose", "500 mg", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0])
    llm = SimpleNamespace(chat=lambda messages: SimpleNamespace(content='{"matched_claim_id":"OLD","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":0.3}'))
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1, min_confidence=0.55)
    result = compiler.apply(Claim("NEW", "Alice", "alice", "dose", "850 mg", evidence=[EvidenceRef("s2", "s2", [2])]), "s2", [1.0, 0.0])
    assert result.operation == "NEW"
    assert result.fallback_reason == "below_confidence_threshold"
    assert store.claims["OLD"].status == "active"


def test_classifier_cannot_reactivate_historical_claim_via_duplicate():
    store = MemFolioStore("p")
    old = Claim("OLD", "Alice", "alice", "dose", "500 mg", status="superseded", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0])
    llm = SimpleNamespace(chat=lambda messages: SimpleNamespace(content='{"matched_claim_id":"OLD","operation":"CORROBORATE","state_value_relation":"equivalent","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9}'))
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1)
    result = compiler.apply(Claim("NEW", "Alice", "alice", "dose", "500 mg", evidence=[EvidenceRef("s2", "s2", [2])]), "s2", [1.0, 0.0])
    assert result.operation == "NEW"
    assert len(store.claims["OLD"].evidence) == 1


def test_historical_supersede_target_falls_back_to_new_without_mutating_history():
    store = MemFolioStore("p")
    old_boston = Claim("BOSTON_OLD", "Alice", "alice", "city", "Boston", status="superseded", evidence=[EvidenceRef("s1", "s1", [1])])
    tokyo = Claim("TOKYO", "Alice", "alice", "city", "Tokyo", evidence=[EvidenceRef("s2", "s2", [2])])
    store.add_claim(old_boston, [1.0, 0.0])
    store.add_claim(tokyo, [0.0, 1.0])
    llm = SimpleNamespace(chat=lambda messages: SimpleNamespace(content='{"matched_claim_id":"BOSTON_OLD","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9}'))
    compiler = StateCompiler(store, FakeEmbedder(), llm, candidate_top_k=2, current_candidate_top_k=1, min_similarity=0.9)

    result = compiler.apply(Claim("BOSTON_NEW", "Alice", "alice", "city", "Boston", evidence=[EvidenceRef("s3", "s3", [3])]), "s3", [1.0, 0.0])

    assert result.operation == "NEW"
    assert result.matched_claim_id is None
    assert result.fallback_reason == "unknown_matched_claim"
    assert old_boston.status == "superseded"
    assert tokyo.status == "active"
    assert store.claims["BOSTON_NEW"].status == "active"
    assert not any(
        edge["source_id"] == "BOSTON_NEW"
        and edge["relation_type"] in {"SUPERSEDES", "REFINES", "CONFLICTS_WITH"}
        for edge in store.edges
    )
    assert store.operations[-1].matched_claim_id is None


@pytest.mark.parametrize(
    ("operation", "historical_status"),
    [("REFINE", "refined"), ("CONFLICT", "standalone")],
)
def test_historical_transition_targets_are_rejected(operation, historical_status):
    store = MemFolioStore("p")
    old = Claim("OLD", "Alice", "alice", "city", "Boston", status=historical_status, evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0])
    llm = SimpleNamespace(chat=lambda messages: SimpleNamespace(content=f'{{"matched_claim_id":"OLD","operation":"{operation}","same_state_dimension":true,"confidence":0.9}}'))
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1)

    result = compiler.apply(Claim("NEW", "Alice", "alice", "city", "Paris", evidence=[EvidenceRef("s2", "s2", [2])]), "s2", [1.0, 0.0])

    assert result.operation == "NEW"
    assert result.matched_claim_id is None
    assert result.fallback_reason == "no_candidate"
    assert old.status == historical_status
    assert store.claims["NEW"].status == "active"
    assert not any(
        edge["relation_type"] in {"SUPERSEDES", "REFINES", "CONFLICTS_WITH"}
        for edge in store.edges
    )


def test_store_invariant_checker_reports_missing_nodes_and_embeddings():
    store = MemFolioStore("p")
    store.claims["C"] = Claim("C", "Alice", "alice", "dose", "500 mg", evidence=[EvidenceRef("MISSING", "s", [1])])
    store.add_edge("C", "MISSING", "CLAIM_SUPPORTED_BY_EPISODE")
    errors = store.validate_state_invariants()
    assert any("missing node" in error for error in errors)
    assert any("missing claim embedding" in error for error in errors)
    assert any("missing evidence episode" in error for error in errors)


def test_current_state_candidate_is_rejected_below_slot_similarity_threshold():
    captured = []
    class LLM:
        def chat(self, messages, **kwargs):
            captured.append(messages[-1]["content"])
            return SimpleNamespace(content='{"matched_claim_id":"TOKYO","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":0.9}')
    store = MemFolioStore("p")
    store.add_claim(Claim("BOSTON", "Alice", "alice", "city", "Boston", status="superseded", evidence=[EvidenceRef("s1", "s1", [1])]), [1.0, 0.0], [1.0, 0.0])
    store.add_claim(Claim("TOKYO", "Alice", "alice", "city", "Tokyo", status="active", evidence=[EvidenceRef("s2", "s2", [2])]), [0.0, 1.0], [0.0, 1.0])
    compiler = StateCompiler(store, FakeEmbedder(), LLM(), candidate_top_k=2, current_candidate_top_k=1, min_similarity=0.9)
    result = compiler.apply(Claim("NEW", "Alice", "alice", "preferred_language", "English", evidence=[EvidenceRef("s3", "s3", [3])]), "s3", [1.0, 0.0], [1.0, 0.0])
    assert result.operation == "NEW"
    assert not captured


def _slot_claim(cid, slot, value, session, claim_vector=(1.0, 0.0), slot_vector=(1.0, 0.0)):
    return Claim(
        cid, "Alice", "alice", slot, value, state_slot=slot,
        evidence=[EvidenceRef(session, session, [1])],
    ), list(claim_vector), list(slot_vector)


def test_exact_normalized_state_slot_bypasses_similarity_threshold():
    store = MemFolioStore("p")
    old, emb, slot_emb = _slot_claim(
        "OLD", "residence-location", "Boston", "s1", slot_vector=(0.0, 1.0),
    )
    store.add_claim(old, emb, slot_emb)
    compiler = StateCompiler(store, FakeEmbedder(), SimpleNamespace(), min_similarity=0.60)
    new, emb, slot_emb = _slot_claim(
        "NEW", "residence_location", "Tokyo", "s2", slot_vector=(1.0, 0.0),
    )

    candidates = compiler._candidates(new, emb, slot_emb)

    assert len(candidates) == 1
    assert candidates[0][3] is True
    assert compiler.state_candidate_exact_slot_match_count == 1
    assert compiler.state_candidate_semantic_slot_match_count == 0
    assert compiler.state_candidates_rejected_below_threshold == 0


@pytest.mark.parametrize(
    ("similarity", "eligible"),
    [(0.59, False), (0.60, True)],
)
def test_semantic_state_slot_similarity_threshold_boundary(similarity, eligible):
    store = MemFolioStore("p")
    old, emb, _ = _slot_claim("OLD", "medication_dose", "5 mg", "s1")
    store.add_claim(old, emb, [1.0, 0.0])
    compiler = StateCompiler(store, FakeEmbedder(), SimpleNamespace(), min_similarity=0.60)
    perpendicular = (1.0 - similarity * similarity) ** 0.5
    new, emb, slot_emb = _slot_claim(
        "NEW", "medication_amount", "6 mg", "s2",
        slot_vector=(similarity, perpendicular),
    )

    candidates = compiler._candidates(new, emb, slot_emb)

    assert bool(candidates) is eligible
    assert compiler.state_candidate_semantic_slot_match_count == int(eligible)
    assert compiler.state_candidates_rejected_below_threshold == int(not eligible)
    assert compiler.state_candidate_no_match_count == int(not eligible)


def test_below_threshold_candidate_stores_new_without_classifier_call():
    store = MemFolioStore("p")
    old, emb, _ = _slot_claim("OLD", "medication_dose", "5 mg", "s1")
    store.add_claim(old, emb, [1.0, 0.0])
    calls = []
    llm = SimpleNamespace(chat=lambda *args, **kwargs: calls.append((args, kwargs)))
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.60)
    new, emb, slot_emb = _slot_claim(
        "NEW", "medication_amount", "6 mg", "s2", slot_vector=(0.59, (1 - 0.59**2) ** 0.5),
    )

    result = compiler.apply(new, "s2", emb, slot_emb)

    assert result.operation == "NEW"
    assert result.fallback_reason == "no_candidate"
    assert compiler.update_llm_calls == 0
    assert not calls
    assert store.claims["NEW"] is new


def test_eligible_semantic_candidate_invokes_classifier():
    store = MemFolioStore("p")
    old, emb, _ = _slot_claim("OLD", "medication_dose", "5 mg", "s1")
    store.add_claim(old, emb, [1.0, 0.0])
    calls = []

    class Classifier:
        def chat(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return SimpleNamespace(content=(
                '{"matched_claim_id":null,"operation":"NEW",'
                '"same_state_dimension":false,"state_value_relation":"uncertain",'
                '"same_episode_relation":"none","confidence":1,"rationale":"new"}'
            ))

    compiler = StateCompiler(store, FakeEmbedder(), Classifier(), min_similarity=0.60)
    new, emb, slot_emb = _slot_claim(
        "NEW", "medication_amount", "6 mg", "s2", slot_vector=(0.60, 0.80),
    )

    result = compiler.apply(new, "s2", emb, slot_emb)

    assert result.operation == "NEW"
    assert len(calls) == 1
    assert compiler.update_llm_calls == 1


def test_non_new_decision_with_unknown_candidate_is_demoted_to_new():
    store = MemFolioStore("p")
    old, emb, slot_emb = _slot_claim("OLD", "residence_location", "Boston", "s1")
    store.add_claim(old, emb, slot_emb)

    class Classifier:
        def chat(self, messages, **kwargs):
            return SimpleNamespace(content=(
                '{"matched_claim_id":"NOT_A_CANDIDATE","operation":"SUPERSEDE",'
                '"same_state_dimension":true,"state_value_relation":"changed",'
                '"same_episode_relation":"none","confidence":1,"rationale":"changed"}'
            ))

    compiler = StateCompiler(store, FakeEmbedder(), Classifier(), min_similarity=0.60)
    new, emb, slot_emb = _slot_claim("NEW", "residence_location", "Tokyo", "s2")

    result = compiler.apply(new, "s2", emb, slot_emb)

    assert result.operation == "NEW"
    assert result.matched_claim_id is None
    assert result.fallback_reason == "unknown_matched_claim"
    assert old.status == "active"


def test_new_with_candidate_id_is_normalized_without_classifier_repair(monkeypatch):
    store = MemFolioStore("p")
    old, emb, slot_emb = _slot_claim("OLD", "residence_location", "Boston", "s1")
    store.add_claim(old, emb, slot_emb)

    class CacheAwareOpenAIClient:
        def __init__(self):
            self.calls = 0
            self.cacheable = False

        def chat(self, messages, **kwargs):
            self.calls += 1
            content = json.dumps({
                "matched_claim_id": old.code,
                "operation": "NEW",
                "same_state_dimension": False,
                "state_value_relation": "uncertain",
                "same_episode_relation": "none",
                "confidence": 1.0,
                "rationale": "no safe match",
            })
            self.cacheable = kwargs["_local_cache_validator"](content)
            return SimpleNamespace(content=content)

    monkeypatch.setattr(compiler_module, "OpenAIClient", CacheAwareOpenAIClient)
    client = CacheAwareOpenAIClient()
    compiler = StateCompiler(store, FakeEmbedder(), client, min_similarity=0.60)
    new, emb, slot_emb = _slot_claim("NEW", "residence_location", "Tokyo", "s2")

    result = compiler.apply(new, "s2", emb, slot_emb)

    assert result.operation == "NEW"
    assert result.matched_claim_id is None
    assert client.calls == 1
    assert client.cacheable is True
    assert compiler.update_llm_calls == 1
    assert compiler.update_repair_calls == 0


def test_related_employer_and_job_role_cannot_form_destructive_chain():
    store = MemFolioStore("p")
    employer, emb, slot_emb = _slot_claim("EMP", "employer", "Acme", "s1")
    store.add_claim(employer, emb, slot_emb)
    llm = SimpleNamespace(chat=lambda messages, **kwargs: SimpleNamespace(
        content='{"matched_claim_id":"EMP","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":false,"same_episode_relation":"none","confidence":1}'
    ))
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1)
    role, emb, slot_emb = _slot_claim("ROLE", "job_role", "backend engineer", "s2", slot_vector=(1.0, 0.0))
    result = compiler.apply(role, "s2", emb, slot_emb)
    assert result.operation == "NEW"
    assert employer.status == "active"
    assert compiler.different_state_dimension_guard_count == 1
    assert not any(edge["relation_type"] == "SUPERSEDES" for edge in store.edges)


def test_similar_state_slots_allow_predicate_drift_transition():
    store = MemFolioStore("p")
    old = Claim("BOS", "Alice", "alice", "lives_in", "Boston", state_slot="residence_location", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    llm = SimpleNamespace(chat=lambda messages, **kwargs: SimpleNamespace(
        content='{"matched_claim_id":"BOS","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":1}'
    ))
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.9)
    new = Claim("TOK", "Alice", "alice", "current_city", "Tokyo", state_slot="current_residence", evidence=[EvidenceRef("s2", "s2", [1])])
    result = compiler.apply(new, "s2", [0.0, 1.0], [1.0, 0.0])
    assert result.operation == "SUPERSEDE"
    assert old.status == "superseded"
    assert new.status == "active"


def test_exact_slot_value_repeat_corrobates_without_classifier():
    store = MemFolioStore("p")
    old = Claim("BOS", "Alice", "alice", "lives_in", "Boston", state_slot="residence_location", evidence=[EvidenceRef("s1", "s1", [1])])
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    calls = []
    compiler = StateCompiler(store, FakeEmbedder(), SimpleNamespace(chat=lambda *args, **kwargs: calls.append(args)))
    repeated = Claim("BOS2", "Alice", "alice", "current_city", "Boston", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", [1])])
    result = compiler.apply(repeated, "s2", [0.0, 1.0], [1.0, 0.0])
    assert result.operation == "CORROBORATE"
    assert not calls
    assert {ref.source_session_id for ref in old.evidence} == {"s1", "s2"}


def test_cross_session_equivalent_paraphrase_corroborates_and_accumulates_provenance():
    store = MemFolioStore("p")
    old = Claim("BOS", "Alice", "alice", "lives_in", "Boston", state_slot="residence_location", evidence=[EvidenceRef("s1", "s1", ["1"])])
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    llm = SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content='{"matched_claim_id":"BOS","operation":"CORROBORATE","state_value_relation":"equivalent","same_state_dimension":true,"same_episode_relation":"none","confidence":1}'))
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1)
    result = compiler.apply(Claim("BOS2", "Alice", "alice", "current_residence", "still living in Boston", state_slot="residence_location", evidence=[EvidenceRef("s2", "s2", ["2"])]), "s2", [1.0, 0.0], [1.0, 0.0])

    assert result.operation == "CORROBORATE"
    assert len(store.claims) == 1
    assert {ref.source_session_id for ref in old.evidence} == {"s1", "s2"}
    assert compiler.state_value_relation_equivalent_count == 1


def test_cross_session_equivalent_duplicate_is_canonicalized_to_corroboration():
    store = MemFolioStore("p")
    old = Claim("ACME", "Alice", "alice", "employer", "Acme", state_slot="employer", evidence=[EvidenceRef("s1", "s1", ["1"])])
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    llm = SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content='{"matched_claim_id":"ACME","operation":"DUPLICATE","state_value_relation":"equivalent","same_state_dimension":true,"same_episode_relation":"none","confidence":1}'))
    result = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1).apply(Claim("ACME2", "Alice", "alice", "employer", "still employed by Acme", state_slot="employer", evidence=[EvidenceRef("s2", "s2", ["2"])]), "s2", [1.0, 0.0], [1.0, 0.0])

    assert result.operation == "CORROBORATE"
    assert old.evidence[-1].support_type == "corroboration"


@pytest.mark.parametrize(
    ("operation", "relation", "expected", "old_status"),
    [
        ("REFINE", "refinement", "REFINE", "refined"),
        ("SUPERSEDE", "changed", "SUPERSEDE", "superseded"),
        ("CONFLICT", "contradictory", "CONFLICT", "contested"),
        ("NEW", "uncertain", "NEW", "active"),
    ],
)
def test_state_value_relation_controls_non_exact_lifecycle(operation, relation, expected, old_status):
    store = MemFolioStore("p")
    old = Claim("OLD", "Alice", "alice", "preference", "email", state_slot="contact_preference", evidence=[EvidenceRef("s1", "s1", ["1"])])
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    matched_claim_id = "null" if operation == "NEW" else '"OLD"'
    llm = SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content=f'{{"matched_claim_id":{matched_claim_id},"operation":"{operation}","state_value_relation":"{relation}","same_state_dimension":true,"same_episode_relation":"none","confidence":1}}'))
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1)
    result = compiler.apply(Claim("NEW", "Alice", "alice", "contact", "work email rather than personal email", state_slot="contact_preference", evidence=[EvidenceRef("s2", "s2", ["2"])]), "s2", [1.0, 0.0], [1.0, 0.0])

    assert result.operation == expected
    assert old.status == old_status
    assert getattr(compiler, f"state_value_relation_{relation}_count") == 1


@pytest.mark.parametrize(("operation", "relation"), [("SUPERSEDE", "equivalent"), ("CORROBORATE", "changed")])
def test_inconsistent_state_value_relation_falls_back_to_new_without_mutation(operation, relation):
    store = MemFolioStore("p")
    old = Claim("OLD", "Alice", "alice", "employer", "Acme", state_slot="employer", evidence=[EvidenceRef("s1", "s1", ["1"])])
    store.add_claim(old, [1.0, 0.0], [1.0, 0.0])
    llm = SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content=f'{{"matched_claim_id":"OLD","operation":"{operation}","state_value_relation":"{relation}","same_state_dimension":true,"same_episode_relation":"none","confidence":1}}'))
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.1)
    result = compiler.apply(Claim("NEW", "Alice", "alice", "employer", "still employed by Acme", state_slot="employer", evidence=[EvidenceRef("s2", "s2", ["2"])]), "s2", [1.0, 0.0], [1.0, 0.0])

    assert result.operation == "NEW"
    assert result.fallback_reason == "state_value_relation_guard"
    assert old.status == "active" and len(old.evidence) == 1
    assert compiler.state_value_relation_guard_count == 1


def test_unrelated_state_slots_skip_classifier_until_same_slot_is_seen():
    calls = []
    llm = SimpleNamespace(chat=lambda *args, **kwargs: calls.append(args) or SimpleNamespace(
        content='{"matched_claim_id":"S0","operation":"SUPERSEDE","state_value_relation":"changed","same_state_dimension":true,"same_episode_relation":"none","confidence":1}'
    ))
    store = MemFolioStore("p")
    compiler = StateCompiler(store, FakeEmbedder(), llm, min_similarity=0.9)

    for index in range(10):
        slot_vector = [1.0 if position == index else 0.0 for position in range(10)]
        item = Claim(
            f"S{index}", "Alice", "alice", f"attribute_{index}", "value",
            state_slot=f"attribute_{index}",
            evidence=[EvidenceRef(f"s{index}", f"s{index}", [1])],
        )
        assert compiler.apply(item, f"s{index}", [1.0, 0.0], slot_vector).operation == "NEW"
    assert not calls

    same_slot = Claim(
        "S10", "Alice", "alice", "attribute_0", "new value",
        state_slot="attribute_0",
        evidence=[EvidenceRef("s10", "s10", [1])],
    )
    assert compiler.apply(same_slot, "s10", [1.0, 0.0], [1.0] + [0.0] * 9).operation == "SUPERSEDE"
    assert len(calls) == 1


def test_no_information_values_are_rejected_but_explicit_negative_values_remain():
    from methods.memfolio.validation import is_no_information_value
    assert is_no_information_value(" not specified ")
    assert is_no_information_value("N/A")
    assert not is_no_information_value("no")
    assert not is_no_information_value("none")
