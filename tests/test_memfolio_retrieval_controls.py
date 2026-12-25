"""Tests for optional MemFolio retrieval controls."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from methods.memfolio.schemas import Claim, Episode, EvidenceRef, TurnEvidence
from methods.memfolio.store import MemFolioStore
from methods.memfolio_agent import MemFolioAgent
from src.config import DatasetConfig, MethodConfig
from src.evaluator import Evaluator
from utils.templates import get_prompt_manager


class _Embedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def _agent(**kwargs):
    client = SimpleNamespace(chat=lambda *_args, **_kwargs: SimpleNamespace(content="ok"))
    return MemFolioAgent(llm_client=client, memory_llm_client=client, embedding_client=_Embedder(), **kwargs)


def _store():
    store = MemFolioStore("ctx")
    for session, turns in (("one", ("a", "b", "c")), ("two", ("d", "e"))):
        episode = Episode(
            f"E-{session}", "ctx", session, 0 if session == "one" else 1, None, "2025-01-01",
            ["User"], "primary_user", "", session,
            [TurnEvidence(turn, "User", "user", f"{session}-{turn}") for turn in turns],
        )
        store.add_episode(episode, [1.0, 0.0], [[1.0, 0.0] for _ in turns])
    return store


def test_benchmark_contract_omits_memfolio_insufficiency_instruction_and_preserves_adversarial_template():
    agent = _agent()
    benchmark_template = get_prompt_manager("locomo", "embedding_rag").format_query(
        "What hobby?", query_type="single_hop", prompt_protocol="type_aware",
    )
    normal = agent.prepare_batch_query(benchmark_template, query_type="single_hop")
    adversarial = agent.prepare_batch_query(
        "CRITICAL INSTRUCTIONS:\n- If missing, answer exactly: No information available\n\nAnswer:",
        query_type="adversarial",
    )
    assert hashlib.sha256(normal["messages"][0]["content"].encode()).hexdigest() == normal["extra"]["system_prompt_sha256"]
    assert "say when personalized evidence is insufficient" not in normal["messages"][1]["content"]
    # A baseline receives the same evaluator-owned type-aware question contract.
    assert normal["messages"][1]["content"].endswith(benchmark_template)
    assert "No information available" in adversarial["messages"][1]["content"]
    # Non-benchmark calls retain the historical MemFolio answer instruction.
    legacy = agent.prepare_batch_query("What hobby?")
    assert "say when personalized evidence is insufficient" in legacy["messages"][1]["content"]


def test_type_aware_template_does_not_change_memfolio_retrieval_question(monkeypatch):
    embedded = []

    class RecordingEmbedder(_Embedder):
        def embed_query(self, text):
            embedded.append(text)
            return super().embed_query(text)

    ranked_questions = []

    class RecordingRetriever:
        def __init__(self, *_args, **_kwargs):
            pass

        def rank_candidate_pools(self, question, **_kwargs):
            ranked_questions.append(question)
            return [], [], {}

    agent = MemFolioAgent(
        llm_client=SimpleNamespace(chat=lambda *_args, **_kwargs: SimpleNamespace(content="ok")),
        memory_llm_client=SimpleNamespace(chat=lambda *_args, **_kwargs: SimpleNamespace(content="ok")),
        embedding_client=RecordingEmbedder(),
    )
    store = _store()
    agent._store = lambda *_args, **_kwargs: store
    agent._select_evidence_pools = lambda _retriever, _ranked, _turns, extra, _vectors: ([], extra)
    monkeypatch.setattr("methods.memfolio_agent.MemFolioRetriever", RecordingRetriever)
    raw_question = "Which hobby does the user enjoy?"
    formatted = get_prompt_manager("locomo", "memfolio").format_query(
        raw_question, query_type="multi_hop", prompt_protocol="type_aware",
    )

    prepared = agent.prepare_batch_query(
        formatted, raw_question=raw_question, query_type="multi_hop",
    )

    assert embedded == [raw_question]
    assert ranked_questions == [raw_question]
    assert prepared["messages"][-1]["content"].endswith(formatted)


def test_raw_expansion_respects_session_boundaries_order_and_caps():
    agent = _agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=1,
                   raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000)
    store = _store()
    blocks, diagnostics = agent._expanded_raw_evidence_blocks(
        store, [], [], {"E-one": [store.episodes["E-one"].turn_evidence[0]], "E-two": [store.episodes["E-two"].turn_evidence[-1]]},
    )
    rendered = "\n".join(block["text"] for block in blocks)
    assert "one-a" in rendered and "one-b" in rendered and "one-c" not in rendered
    assert "two-d" in rendered and "two-e" in rendered
    assert rendered.index("one-a") < rendered.index("one-b") < rendered.index("two-d")
    assert diagnostics["raw_evidence_unique_turns_before_expansion"] == 2
    assert diagnostics["raw_evidence_represented_session_count"] == 2


def test_raw_expansion_reports_unresolved_anchors_and_per_session_cap():
    agent = _agent(raw_evidence_expansion_enabled=True, raw_evidence_token_budget=1000,
                   raw_evidence_per_session_token_budget=1)
    store = _store()
    blocks, diagnostics = agent._expanded_raw_evidence_blocks(
        store, [], [], {"missing": [TurnEvidence("x", "User", "user", "missing")]},
    )
    assert blocks == []
    assert diagnostics["raw_evidence_unresolved_anchors"]


def test_provenance_dense_raw_renderer_is_lossless_and_does_not_change_packing():
    store = MemFolioStore("ctx")
    episode = Episode(
        "E", "ctx", "8", 0, None, "2025-01-01", ["Melanie"], "primary_user", "", "",
        [
            TurnEvidence("D8:2", "Melanie", "user", "Hello | unicode: \u2603", "2023-07-15T13:51:00"),
            TurnEvidence("D8:6", "Melanie", "assistant", "Paint\nmore", "2023-07-15T13:51:00", "image | caption"),
        ],
    )
    store.add_episode(episode, [1.0, 0.0], [[1.0, 0.0], [1.0, 0.0]])
    anchors = {"E": list(episode.turn_evidence)}
    legacy = _agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
                    raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
                    raw_evidence_render_mode="legacy")
    dense = _agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
                   raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
                   raw_evidence_render_mode="provenance_dense")
    legacy_blocks, legacy_diagnostics = legacy._expanded_raw_evidence_blocks(store, [], [], anchors)
    dense_blocks, dense_diagnostics = dense._expanded_raw_evidence_blocks(store, [], [], anchors)
    assert legacy_blocks[0]["text"] == (
        "[Expanded Immutable Evidence / session 8]\n"
        "  Melanie (2023-07-15T13:51:00): Hello | unicode: \u2603\n"
        "  Melanie (2023-07-15T13:51:00): Paint\nmore [Shared image: image | caption]"
    )
    assert "session 8 @ 2023-07-15T13:51:00" in dense_blocks[0]["text"]
    assert "D8:2 | Melanie/user: Hello | unicode: \u2603" in dense_blocks[0]["text"]
    assert "D8:6 | Melanie/assistant: Paint\nmore [Shared image: image | caption]" in dense_blocks[0]["text"]
    assert legacy_blocks[0]["source_turn_entries"] == dense_blocks[0]["source_turn_entries"]
    assert legacy_diagnostics["raw_evidence_rendered_turn_keys_sha256"] == dense_diagnostics["raw_evidence_rendered_turn_keys_sha256"]
    assert dense_blocks[0]["legacy_token_count"] == legacy.count_tokens(legacy_blocks[0]["text"])
    assert dense_diagnostics["raw_evidence_shared_timestamp_block_count"] == 1


def test_provenance_dense_mixed_and_missing_timestamps_keep_line_timestamps():
    store = _store()
    episode = store.episodes["E-one"]
    episode.turn_evidence[0].turn_id = "x|1"
    episode.turn_evidence[0].timestamp = "2025-01-01T01:00:00"
    episode.turn_evidence[1].timestamp = None
    agent = _agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
                   raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
                   raw_evidence_render_mode="provenance_dense")
    blocks, diagnostics = agent._expanded_raw_evidence_blocks(
        store, [], [], {"E-one": episode.turn_evidence[:2]},
    )
    rendered = blocks[0]["text"]
    assert "@ 2025-01-01T01:00:00" not in rendered
    assert "x|1 | User/user (2025-01-01T01:00:00)" in rendered
    assert "b | User/user (2025-01-01)" in rendered
    assert diagnostics["raw_evidence_mixed_timestamp_block_count"] == 1
    assert diagnostics["raw_evidence_fallback_line_count"] == 2


def test_protected_turn_quotas_fairly_cap_and_return_to_fused_fill():
    agent = _agent(turn_channel_quota_enabled=True, turn_bm25_min_quota=3,
                   turn_dense_min_quota=3)
    store = _store()
    rows = [
        {"id": key, "turn_retrieval_channels": channels}
        for key, channels in zip(store.turn_embeddings, (("bm25", "dense"), ("bm25",), ("dense",)))
    ]
    protected, details = agent._select_protected_turns(store, rows, set(), 3)
    assert details["turn_channel_effective_quotas"] == {"bm25": 2, "dense": 1}
    assert len(protected) == 3
    assert details["turn_channel_deduplicated_overlaps"]


def test_role_coverage_is_deterministic_and_reports_empty_roles():
    from methods.memfolio.retrieval import MemFolioRetriever
    rows = [
        {"id": "a", "compiler_roles": ["target", "support"]},
        {"id": "b", "compiler_roles": ["target"]},
    ]
    ordered, details = MemFolioRetriever.prioritize_role_coverage(rows, ["target", "support", "anchor"], 3, 2)
    assert [row["id"] for row in ordered] == ["a", "b"]
    assert details["query_compiler_unmet_role_quotas"]["anchor"] == "no_candidates"


def test_retrieval_controls_reject_invalid_values():
    with pytest.raises(ValueError):
        _agent(raw_evidence_window_radius=-1)
    with pytest.raises(ValueError):
        _agent(raw_evidence_anchor_types=["unknown"])
    with pytest.raises(ValueError):
        _agent(turn_quota_fill_mode="unknown")
    with pytest.raises(ValueError):
        _agent(raw_evidence_budget_allocation_mode="unknown")
    with pytest.raises(ValueError):
        _agent(raw_evidence_render_mode="unknown")
    with pytest.raises(ValueError):
        _agent(query_compiler_gate_score_ratio=1.1)


def test_raw_expansion_visibility_marks_selected_direct_turn_and_session():
    agent = _agent(
        raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
        raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
        answer_context_layout="evidence_first",
    )
    store = _store()
    turn_id = next(iter(store.turn_embeddings))
    prepared = agent._compile_query_context(
        "What happened?", None, store, [{"id": turn_id, "type": "turn", "score": 1.0}], {}, [[1.0, 0.0]],
    )
    record = prepared["retrieved_memories"][0]
    extra = prepared["extra"]
    assert record["included_in_context"]
    assert extra["final_visible_raw_expansion_turn_keys"]
    assert extra["final_visible_immutable_turn_keys"] == extra["final_visible_raw_expansion_turn_keys"]
    assert extra["final_visible_representation_counts"]["raw_evidence_expansion_turn"] == 1
    assert extra["final_visible_source_session_ids"] == ["one"]
    assert extra["answer_context_block_representations"][0] == "raw_evidence_expansion"
    accounting = extra["source_representation_accounting"]
    assert accounting["comparable_to_original_source_presentation"]
    assert accounting["comparable_source_representation_token_delta"] == (
        extra["raw_evidence_token_count"] + extra["residual_source_tokens_after_expansion"]
        - extra["presentation_source_tokens_before_expansion"]
    )


def test_source_representation_accounting_marks_final_fit_truncation_noncomparable():
    agent = _agent(
        raw_evidence_expansion_enabled=True, raw_evidence_window_radius=1,
        raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
        answer_context_layout="evidence_first", max_tokens=0,
    )
    store = _store()
    envelope = agent._compile_query_context(
        "What happened?", None, store, [], {}, [[1.0, 0.0]],
    )
    agent.max_context_tokens = sum(
        agent.count_tokens(message["content"]) for message in envelope["messages"]
    ) + 8
    turn_id = next(iter(store.turn_embeddings))
    prepared = agent._compile_query_context(
        "What happened?", None, store, [{"id": turn_id, "type": "turn", "score": 1.0}], {}, [[1.0, 0.0]],
    )
    accounting = prepared["extra"]["source_representation_accounting"]
    assert accounting["final_fitting_truncated"]
    assert accounting["comparable_to_original_source_presentation"] is False
    assert accounting["comparable_source_representation_token_delta"] is None


def test_final_visible_turn_ledger_deduplicates_raw_expansion_routes():
    agent = _agent(
        raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
        raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
        answer_context_layout="evidence_first",
    )
    store = _store()
    turn_id = next(iter(store.turn_embeddings))
    prepared = agent._compile_query_context(
        "What happened?", None, store, [{"id": turn_id, "type": "turn", "score": 1.0}], {}, [[1.0, 0.0]],
    )
    ledger = prepared["extra"]["final_visible_turn_ledger"]
    assert len(ledger) == 1
    assert ledger[0]["source_session_id"] == "one"
    assert ledger[0]["complete_rendered_line"] is True
    assert ledger[0]["routes"] == ["direct_turn", "raw_evidence_expansion"]


def test_final_visible_turn_ledger_attributes_rendered_episode_excerpt():
    agent = _agent(
        raw_evidence_expansion_enabled=False,
        max_episode_source_excerpts_total=1,
        answer_context_layout="memory_first",
    )
    store = _store()
    prepared = agent._compile_query_context(
        "What happened?", None, store,
        [{"id": "E-one", "type": "episode", "score": 1.0}], {}, [[1.0, 0.0]],
    )

    ledger = prepared["extra"]["final_visible_turn_ledger"]
    episode_entries = [entry for entry in ledger if entry["episode_id"] == "E-one"]
    assert episode_entries
    assert all(entry["complete_rendered_line"] for entry in episode_entries)
    assert all(entry["routes"] == ["episode_excerpt"] for entry in episode_entries)
    assert len({(entry["episode_id"], entry["turn_id"]) for entry in ledger}) == len(ledger)
    assert prepared["extra"]["final_visible_turn_ledger_route_counts"] == {
        "episode_excerpt": len(episode_entries),
    }


def test_raw_expansion_ledger_unions_anchor_routes_and_keeps_neighbors_expansion_only():
    agent = _agent(
        raw_evidence_expansion_enabled=True, raw_evidence_window_radius=1,
        raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
        answer_context_layout="evidence_first",
    )
    store = _store()
    claim = Claim("C1", "User", "primary_user", "fact", "value", evidence=[
        EvidenceRef("E-one", "one", ["b"]),
    ])
    store.add_claim(claim, [1.0, 0.0])
    direct_id = next(
        key for key, metadata in store.turn_metadata.items()
        if metadata.get("episode_id") == "E-one" and metadata.get("source_turn_id") == "b"
    )
    prepared = agent._compile_query_context(
        "What happened?", None, store,
        [{"id": "C1", "type": "state_claim", "score": 1.0}, {"id": direct_id, "type": "turn", "score": .9}],
        {}, [[1.0, 0.0]],
    )
    routes = {item["turn_id"]: item["routes"] for item in prepared["extra"]["final_visible_turn_ledger"]}
    assert routes["b"] == ["claim_provenance", "direct_turn", "raw_evidence_expansion"]
    assert routes["a"] == ["raw_evidence_expansion"]
    assert routes["c"] == ["raw_evidence_expansion"]
    counts = prepared["extra"]["final_visible_turn_ledger_route_counts"]
    assert counts == {"claim_provenance": 1, "direct_turn": 1, "raw_evidence_expansion": 3}


def test_round_robin_expansion_interleaves_sessions_under_low_budget():
    agent = _agent(
        raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
        raw_evidence_token_budget=50, raw_evidence_per_session_token_budget=1000,
        raw_evidence_anchor_types=["episode_support"],
        raw_evidence_budget_allocation_mode="anchor_first_round_robin",
    )
    store = _store()
    blocks, diagnostics = agent._expanded_raw_evidence_blocks(
        store, [], [], {
            "E-one": [store.episodes["E-one"].turn_evidence[0]],
            "E-two": [store.episodes["E-two"].turn_evidence[0]],
        },
    )
    assert [block["text"].split("session ", 1)[1].split("]", 1)[0] for block in blocks] == ["one", "two"]
    assert diagnostics["raw_evidence_allocation_telemetry"]["anchor_attempt_count"] == 2


def test_anchor_first_packer_keeps_episode_support_before_radius_neighbors():
    store = _store()
    generous = _agent(
        raw_evidence_expansion_enabled=True, raw_evidence_window_radius=1,
        raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
        raw_evidence_anchor_types=["episode_support"],
        raw_evidence_budget_allocation_mode="anchor_first_round_robin",
    )
    support = {"E-one": [
        store.episodes["E-one"].turn_evidence[1],
        store.episodes["E-one"].turn_evidence[2],
    ]}
    _blocks, generous_diagnostics = generous._expanded_raw_evidence_blocks(
        store, [], [], support,
    )
    constrained = _agent(
        raw_evidence_expansion_enabled=True, raw_evidence_window_radius=1,
        raw_evidence_token_budget=generous_diagnostics["raw_evidence_anchor_token_usage"],
        raw_evidence_per_session_token_budget=1000,
        raw_evidence_anchor_types=["episode_support"],
        raw_evidence_budget_allocation_mode="anchor_first_round_robin",
        answer_context_layout="evidence_first",
    )
    blocks, diagnostics = constrained._expanded_raw_evidence_blocks(store, [], [], support)
    rendered = "\n".join(block["text"] for block in blocks)
    assert "one-b" in rendered and "one-c" in rendered and "one-a" not in rendered
    assert diagnostics["raw_evidence_anchor_token_usage"] > 0
    assert diagnostics["raw_evidence_neighbor_token_usage"] == 0
    assert diagnostics["raw_evidence_context_sha256"]
    routes = next(iter(blocks))["source_turn_routes"]
    assert routes[("E-one", "b")] == ["episode_excerpt", "raw_evidence_expansion"]


def _turn_index_key(store, episode_id, turn_id):
    return next(
        key for key, metadata in store.turn_metadata.items()
        if metadata["episode_id"] == episode_id and metadata["source_turn_id"] == turn_id
    )


def test_relevance_packer_propagates_claim_episode_and_direct_turn_sources():
    store = _store()
    claim = Claim("C", "User", "primary_user", "fact", "value", evidence=[
        EvidenceRef("E-one", "one", ["b"]),
    ])
    store.add_claim(claim, [1.0, 0.0])
    direct_key = _turn_index_key(store, "E-two", "d")
    agent = _agent(
        raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
        raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
        raw_evidence_budget_allocation_mode="anchor_first_round_robin",
    )
    _blocks, diagnostics = agent._expanded_raw_evidence_blocks(
        store, [claim], [( {"id": direct_key, "type": "turn", "score": .7},
                           store.episodes["E-two"], store.episodes["E-two"].turn_evidence[0])],
        {"E-two": [store.episodes["E-two"].turn_evidence[1]]},
        selected_items=[
            {"id": "C", "type": "state_claim", "score": .9},
            {"id": "E-two", "type": "episode", "score": .8},
            {"id": direct_key, "type": "turn", "score": .7},
        ],
    )
    assert diagnostics["raw_evidence_kept_relevance_source_counts"] == {
        "claim": 1, "episode": 1, "direct_turn": 1, "fallback": 0,
    }
    assert not diagnostics["raw_evidence_no_relevance_fallback_used"]


def test_relevance_packer_prefers_later_neighbor_of_stronger_selected_object():
    store = MemFolioStore("ctx")
    episode = Episode("E", "ctx", "one", 0, None, "2025-01-01", ["User"],
                      "primary_user", "", "", [
                          TurnEvidence("b", "User", "user", "anchor-high"),
                          TurnEvidence("c", "User", "user", "relevant-neighbor"),
                          TurnEvidence("d", "User", "user", "earlier-irrelevant-neighbor"),
                          TurnEvidence("e", "User", "user", "anchor-low"),
                      ])
    store.add_episode(episode, [1.0, 0.0], [[1.0, 0.0]] * 4)
    high = Claim("high", "User", "primary_user", "fact", "high", evidence=[EvidenceRef("E", "one", ["b"])])
    low = Claim("low", "User", "primary_user", "fact", "low", evidence=[EvidenceRef("E", "one", ["e"])])
    store.add_claim(high, [1.0, 0.0])
    store.add_claim(low, [1.0, 0.0])
    selected = [{"id": "high", "type": "state_claim", "score": .9}, {"id": "low", "type": "state_claim", "score": .1}]
    generous = _agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
                      raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
                      raw_evidence_budget_allocation_mode="anchor_first_round_robin")
    _blocks, anchors = generous._expanded_raw_evidence_blocks(store, [high, low], [], {}, selected_items=selected)
    agent = _agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=1,
                   raw_evidence_token_budget=anchors["raw_evidence_anchor_token_usage"] + generous.count_tokens("  User (2025-01-01): relevant-neighbor"),
                   raw_evidence_per_session_token_budget=1000,
                   raw_evidence_budget_allocation_mode="anchor_first_round_robin")
    blocks, diagnostics = agent._expanded_raw_evidence_blocks(store, [high, low], [], {}, selected_items=selected)
    rendered = "\n".join(block["text"] for block in blocks)
    assert "relevant-neighbor" in rendered
    assert "earlier-irrelevant-neighbor" not in rendered
    assert diagnostics["raw_evidence_estimated_tokens_used"] <= agent._retrieval_config["raw_evidence_token_budget"]


def test_relevance_packer_applies_distance_and_redundancy_before_neighbor_fill():
    store = MemFolioStore("ctx")
    episode = Episode("E", "ctx", "one", 0, None, "2025-01-01", ["User"],
                      "primary_user", "", "", [
                          TurnEvidence("b", "User", "user", "shared facts"),
                          TurnEvidence("c", "User", "user", "shared facts"),
                          TurnEvidence("d", "User", "user", "distinct detail"),
                          TurnEvidence("e", "User", "user", "low anchor"),
                      ])
    store.add_episode(episode, [1.0, 0.0], [[1.0, 0.0]] * 4)
    high = Claim("high", "User", "primary_user", "fact", "high", evidence=[EvidenceRef("E", "one", ["b"])])
    low = Claim("low", "User", "primary_user", "fact", "low", evidence=[EvidenceRef("E", "one", ["e"])])
    store.add_claim(high, [1.0, 0.0])
    store.add_claim(low, [1.0, 0.0])
    selected = [{"id": "high", "type": "state_claim", "score": .9}, {"id": "low", "type": "state_claim", "score": .1}]
    probe = _agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
                   raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
                   raw_evidence_budget_allocation_mode="anchor_first_round_robin")
    _blocks, anchor_diagnostics = probe._expanded_raw_evidence_blocks(store, [high, low], [], {}, selected_items=selected)
    agent = _agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=1,
                   raw_evidence_token_budget=anchor_diagnostics["raw_evidence_anchor_token_usage"] + probe.count_tokens("  User (2025-01-01): distinct detail"),
                   raw_evidence_per_session_token_budget=1000,
                   raw_evidence_budget_allocation_mode="anchor_first_round_robin")
    blocks, _diagnostics = agent._expanded_raw_evidence_blocks(store, [high, low], [], {}, selected_items=selected)
    rendered = "\n".join(block["text"] for block in blocks)
    # The high-relevance duplicate loses its marginal value to the distinct,
    # lower-ranked neighbor once the anchor text is already visible.
    assert "distinct detail" in rendered and rendered.count("shared facts") == 1


def test_relevance_packer_is_stable_and_uses_legacy_fallback_without_selection_metadata():
    store = _store()
    support = {"E-one": [store.episodes["E-one"].turn_evidence[1]]}
    agent = _agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=1,
                   raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
                   raw_evidence_budget_allocation_mode="anchor_first_round_robin")
    first_blocks, first = agent._expanded_raw_evidence_blocks(store, [], [], support)
    second_blocks, second = agent._expanded_raw_evidence_blocks(store, [], [], support)
    assert first["raw_evidence_no_relevance_fallback_used"]
    assert first["raw_evidence_context_sha256"] == second["raw_evidence_context_sha256"]
    assert [block["text"] for block in first_blocks] == [block["text"] for block in second_blocks]


def test_run_metadata_records_effective_config_and_answer_contract_hashes(tmp_path):
    source = {
        "method_name": "memfolio", "method_type": "agentic_memory",
        "model": {"provider": "openai", "name": "test"},
        "retrieval_config": {"evidence_count": 1, "candidate_count": 1},
    }
    method_path = tmp_path / "memfolio.yaml"
    method_path.write_text(yaml.safe_dump(source, sort_keys=False))
    evaluator = Evaluator(
        MethodConfig.from_dict(source),
        DatasetConfig.from_dict({"dataset_name": "locomo", "evaluation": {"prompt_protocol": "type_aware"}}),
        output_dir=tmp_path / "outputs", method_config_path=method_path,
    )
    import json
    metadata = json.loads((evaluator.output_dir / "run_config.json").read_text())
    revision = metadata["source_revision"]
    if (Path(__file__).resolve().parents[1] / ".git").exists():
        assert revision["commit_sha"] is not None
        assert len(revision["commit_sha"]) == 40
    else:
        # Source archives must report missing Git identity honestly.
        assert revision["commit_sha"] is None
        assert revision["branch"] is None
        assert revision["dirty"] is None
        assert revision["git_tracked_diff_sha256"] is None
    assert metadata["config_sources"]["method"] == str(method_path)
    agent = _agent()
    prepared = agent.prepare_batch_query("What happened?", query_type="single_hop")
    assert metadata["reproducibility"]["system_prompt_sha256"] == prepared["extra"]["system_prompt_sha256"]
    assert len(metadata["reproducibility"]["effective_config_sha256"]) == 64
    assert metadata["reproducibility"]["effective_answer_contract_mode"] == "benchmark_type_aware"
    assert len(metadata["reproducibility"]["system_prompt_sha256"]) == 64


@pytest.mark.parametrize("query_type", [
    "single_hop", "multi_hop", "temporal", "open_domain", "adversarial",
])
def test_type_aware_runtime_prompt_hash_matches_manifest_contract(tmp_path, query_type):
    source = {
        "method_name": "memfolio", "method_type": "agentic_memory",
        "model": {"provider": "openai", "name": "test"},
        "retrieval_config": {"evidence_count": 1, "candidate_count": 1},
    }
    method_path = tmp_path / "memfolio.yaml"
    method_path.write_text(yaml.safe_dump(source, sort_keys=False))
    evaluator = Evaluator(
        MethodConfig.from_dict(source),
        DatasetConfig.from_dict({"dataset_name": "locomo", "evaluation": {"prompt_protocol": "type_aware"}}),
        output_dir=tmp_path / "outputs", method_config_path=method_path,
    )
    import json
    manifest = json.loads((evaluator.output_dir / "run_config.json").read_text())
    prepared = _agent().prepare_batch_query("Question", query_type=query_type)
    assert prepared["extra"]["system_prompt_sha256"] == manifest["reproducibility"]["system_prompt_sha256"]
