from copy import deepcopy
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from methods.memfolio import retrieval as retrieval_module
from methods.memfolio.retrieval import engine as retrieval_engine
from methods.memfolio.retrieval import MemFolioRetriever, calibrate_scores
from methods.memfolio.context import (
    episode_turn_embedding_text,
    select_claim_evidence,
    select_global_episode_evidence,
    select_joint_episode_evidence,
    select_joint_episode_support_evidence,
    select_soft_support_global_episode_evidence,
)
from methods.memfolio.schemas import Claim, Episode, EvidenceRef, TurnEvidence
from methods.memfolio.store import MemFolioStore
from methods.memfolio.temporal import parse_temporal_query
from methods.memfolio.prompts import ANSWER_SYSTEM_PROMPT
from methods.memfolio_agent import MemFolioAgent

class Embedder:
    def embed_query(self, text):
        return [1.0, 0.0]

class DeterministicEmbedder:
    def embed_query(self, text):
        values = [float((sum(map(ord, text)) + index * 17) % 31 + 1) for index in range(8)]
        magnitude = sum(value * value for value in values) ** 0.5
        return [value / magnitude for value in values]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

class CountingEmbedder(DeterministicEmbedder):
    def __init__(self):
        self.document_batches = []

    def embed_documents(self, texts):
        self.document_batches.append(list(texts))
        return super().embed_documents(texts)


def _no_op_llm_client():
    """Build an inert client for tests that only inspect agent configuration."""
    return SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content=""))


def test_score_calibration_is_deterministic_for_equal_negative_and_single_values():
    assert calibrate_scores([], "minmax") == []
    assert calibrate_scores([-.2], "minmax") == [1.0]
    assert calibrate_scores([-.2, -.2], "sigmoid_zscore") == [.5, .5]
    assert calibrate_scores([.55, .9], "minmax") == [0.0, 1.0]

def test_yaml_false_and_legacy_null_modes_resolve_to_legacy_defaults():
    agent = MemFolioAgent(
        llm_client=_no_op_llm_client(), memory_llm_client=_no_op_llm_client(),
        embedding_client=Embedder(), local_reranker_mode=False,
        temporal_query_mode=None,
    )
    assert agent._retrieval_config["local_reranker_mode"] == "off"
    assert agent._retrieval_config["temporal_query_mode"] == "legacy"

def test_new_excerpt_and_coherence_options_validate_and_are_query_only():
    agent = MemFolioAgent(
        llm_client=_no_op_llm_client(), memory_llm_client=_no_op_llm_client(),
        embedding_client=Embedder(), episode_excerpt_mode="soft_support_global",
        episode_support_turn_bonus=.03, source_coherence_start_rank=4,
    )
    assert agent._retrieval_config["episode_excerpt_mode"] == "soft_support_global"
    assert agent._retrieval_config["episode_support_turn_bonus"] == .03
    assert agent._retrieval_config["source_coherence_start_rank"] == 4

def test_weighted_score_fusion_retains_dense_magnitude_and_rrf_remains_available():
    store = MemFolioStore("fusion")
    retriever = MemFolioRetriever(store, Embedder(), fusion_mode="weighted_score", score_calibration_mode="minmax")
    rows = retriever._fuse([("A", .9)], [("B", .55)], (), (), (), ())
    assert {row["id"]: row["dense_raw_score"] for row in rows} == {"A": .9, "B": .55}
    assert {row["id"]: row["dense_calibrated_score"] for row in rows} == {"A": 1.0, "B": 0.0}
    legacy = MemFolioRetriever(store, Embedder(), fusion_mode="rrf")._fuse([("A", .9)], [("B", .55)], (), (), (), ())
    assert all("dense_raw_score" not in row for row in legacy)

def _original_select(retriever, candidates, count):
    """The pre-optimization selector, retained only as an equivalence oracle."""
    mode, selected = retriever.config.get("selector_mode", "state_mmr"), []
    remaining = list(candidates)
    if remaining and all(item.get("_planner_merged_final_score") for item in remaining):
        relevance = [float(item["final_score"]) for item in remaining]
    else:
        relevance = retrieval_module.normalize_scores(
            [float(item.get("final_score", item.get("score", 0.0))) for item in remaining]
        )
    relevance_by_id = {item["id"]: value for item, value in zip(remaining, relevance)}
    while remaining and len(selected) < count:
        semantic_remaining = [item for item in remaining if item["type"] != "turn"]
        choices = semantic_remaining if semantic_remaining and not selected else remaining
        if mode == "topk":
            choice, choice_score = max(
                ((item, item.get("final_score", item.get("score", 0.0))) for item in choices),
                key=lambda pair: (pair[1], pair[0]["id"]),
            )
        else:
            weight = float(retriever.config.get("mmr_lambda", 0.7))

            def score(item):
                vector = retriever._vector(item["id"], item["type"])
                redundancy = max(
                    (
                        retrieval_engine.cosine(
                            vector, retriever._vector(other["id"], other["type"])
                        )
                        for other in selected
                    ),
                    default=0.0,
                )
                value = weight * relevance_by_id[item["id"]] - (1 - weight) * redundancy
                if mode == "state_mmr" and selected:
                    if any(
                        edge["source_id"] == item["id"] and edge["target_id"] == other["id"]
                        or edge["target_id"] == item["id"] and edge["source_id"] == other["id"]
                        for edge in retriever.store.edges
                        for other in selected
                    ):
                        value += float(retriever.config.get("state_relation_bonus", 0.05))
                    if item["type"] != selected[-1]["type"]:
                        value += float(retriever.config.get("representation_balance_bonus", 0.02))
                    if retriever._source_ids(item) - set().union(
                        *(retriever._source_ids(other) for other in selected)
                    ):
                        value += float(retriever.config.get("source_diversity_bonus", 0.02))
                return value

            choice = max(choices, key=lambda item: (score(item), item["id"]))
            choice_score = score(choice)
        choice["selection_score"] = choice_score
        selected.append(choice)
        remaining.remove(choice)
    for rank, item in enumerate(selected, 1):
        item["selected_rank"] = rank
    return selected

def _selector_store(item_count=24):
    store = MemFolioStore("ctx")
    embedder = DeterministicEmbedder()
    for index in range(item_count):
        episode_id = f"E{index:02d}"
        turn = TurnEvidence(f"T{index:02d}", "User", "user", f"turn evidence {index}")
        episode = Episode(
            episode_id,
            "ctx",
            f"session-{index}",
            index,
            None,
            f"2025-01-{index % 28 + 1:02d}",
            ["User"],
            "primary_user",
            "",
            f"episode {index}",
            [turn],
        )
        vector = embedder.embed_query(episode_id)
        store.add_episode(episode, vector, [embedder.embed_query(episode_turn_embedding_text(turn))])
        claim = Claim(
            f"C{index:02d}",
            "User",
            "primary_user",
            "preference",
            f"value {index}",
            evidence=[EvidenceRef(episode_id, episode.source_session_id, [])],
        )
        store.add_claim(claim, embedder.embed_query(claim.claim_id))
    for index in range(item_count - 1):
        store.add_edge(f"C{index:02d}", f"C{index + 1:02d}", "REFINES")
    return store

def test_state_mmr_cache_preserves_selection_prompt_and_final_response(monkeypatch):
    store = _selector_store()
    retriever = MemFolioRetriever(
        store,
        DeterministicEmbedder(),
        selector_mode="state_mmr",
        evidence_count=12,
        candidate_count=50,
    )
    candidates = [
        {"id": f"C{index:02d}", "type": "state_claim", "score": 1.0 - index / 100}
        for index in range(24)
    ]

    original_cosine = retrieval_engine.cosine
    calls = {"count": 0}

    def counted_cosine(left, right):
        calls["count"] += 1
        return original_cosine(left, right)

    monkeypatch.setattr(retrieval_engine, "cosine", counted_cosine)
    expected = _original_select(retriever, deepcopy(candidates), 12)
    original_calls = calls["count"]
    calls["count"] = 0
    actual = retriever._select_impl(deepcopy(candidates), 12)

    assert actual == expected
    assert calls["count"] * 3 < original_calls

    agent = MemFolioAgent(
        llm_client=SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content="fixed answer")),
        memory_llm_client=SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content="fixed answer")),
        embedding_client=DeterministicEmbedder(),
        selector_mode="state_mmr",
        evidence_count=12,
        candidate_count=50,
        max_context_tokens=120000,
    )
    agent.set_context_id("ctx")
    agent._stores["ctx"] = store

    with monkeypatch.context() as legacy_patch:
        legacy_patch.setattr(MemFolioRetriever, "_select_impl", _original_select)
        expected_prepared = agent.prepare_batch_query(
            "What preference did the user mention?", system_message="Answer exactly."
        )
    actual_prepared = agent.prepare_batch_query(
        "What preference did the user mention?", system_message="Answer exactly."
    )

    assert actual_prepared == expected_prepared
    assert agent.finalize_batch_query(actual_prepared, "fixed answer").to_dict() == (
        agent.finalize_batch_query(expected_prepared, "fixed answer").to_dict()
    )

def test_persisted_turn_vectors_preserve_evidence_selection_without_reembedding():
    store = _selector_store(2)
    embedder = CountingEmbedder()
    claim = store.claims["C00"]
    query_vector = embedder.embed_query("question")

    expected = select_claim_evidence(
        claim, store.episodes, query_vector, embedder, ref_limit=1,
    )
    expected_global = select_global_episode_evidence(
        [(0, store.episodes["E00"])], query_vector, embedder, limit=1,
    )
    assert embedder.document_batches

    embedder.document_batches.clear()
    cached_vectors = MemFolioAgent._persisted_turn_vector_cache(store)
    actual = select_claim_evidence(
        claim, store.episodes, query_vector, embedder, ref_limit=1,
        turn_vector_cache=cached_vectors,
    )
    actual_global = select_global_episode_evidence(
        [(0, store.episodes["E00"])], query_vector, embedder, limit=1,
        turn_vector_cache=cached_vectors,
    )

    assert actual == expected
    assert actual_global == expected_global
    assert embedder.document_batches == []

def _layout_store():
    store = MemFolioStore("layout")
    episodes = (
        ("E1", "claim-session", [
            TurnEvidence("c1", "User", "user", "claim evidence one"),
            TurnEvidence("c2", "User", "user", "claim evidence two"),
        ]),
        ("E2", "episode-session", [TurnEvidence("e", "User", "user", "episode excerpt")]),
        ("E3", "direct-session", [TurnEvidence("d", "User", "user", "direct evidence")]),
    )
    for index, (episode_id, session_id, turns) in enumerate(episodes):
        store.add_episode(
            Episode(episode_id, "layout", session_id, index, None, "2025-01-01", ["User"], "primary_user", "", episode_id, turns),
            [1.0, 0.0], [[1.0, 0.0] for _ in turns],
        )
    store.add_claim(
        Claim("C1", "User", "primary_user", "fact", "claim", evidence=[EvidenceRef("E1", "claim-session", ["c1", "c2"])]),
        [1.0, 0.0],
    )
    return store

def _prepared_layout(
    layout, *, max_context_tokens=120000, retrieval_diagnostics_level="full",
    retrieval_extra=None,
):
    agent = MemFolioAgent(
        llm_client=SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content="ok")),
        memory_llm_client=SimpleNamespace(chat=lambda *args, **kwargs: SimpleNamespace(content="ok")),
        embedding_client=Embedder(), answer_context_layout=layout,
        retrieval_diagnostics_level=retrieval_diagnostics_level,
        evidence_count=2, candidate_count=3, turn_evidence_count=1,
        max_source_excerpts_per_claim=1, max_episode_source_excerpts_total=1,
        max_context_tokens=max_context_tokens, max_tokens=0,
    )
    store = _layout_store()
    selected = [
        {"id": "C1", "type": "state_claim", "selected_rank": 1},
        {"id": "E2", "type": "episode", "selected_rank": 2},
        {"id": store.episode_turn_keys["E3"][0], "type": "turn", "selected_rank": 3},
    ]
    evidence = select_claim_evidence(store.claims["C1"], store.episodes, [1.0, 0.0], Embedder(), 1)
    extra = {"selected_claim_evidence": {"C1": evidence}}
    extra.update(retrieval_extra or {})
    return agent._compile_query_context(
        "Which evidence?", None, store, selected,
        extra, [[1.0, 0.0]],
    )

def test_answer_context_layouts_only_permute_selected_blocks():
    prepared = {layout: _prepared_layout(layout) for layout in (
        "memory_first", "interleaved_provenance", "evidence_first",
    )}
    block_orders = {
        layout: [item["representation"] for item in value["extra"]["answer_context_block_order"]]
        for layout, value in prepared.items()
    }
    assert block_orders["memory_first"] == ["claim", "episode", "claim_evidence", "episode_excerpt", "direct_turn"]
    assert block_orders["interleaved_provenance"] == ["claim", "claim_evidence", "episode", "episode_excerpt", "direct_turn"]
    assert block_orders["evidence_first"] == ["claim_evidence", "episode_excerpt", "direct_turn", "claim", "episode"]
    contexts = {layout: value["context"].split("\n\n") for layout, value in prepared.items()}
    assert {frozenset(value) for value in contexts.values()} == {frozenset(contexts["memory_first"])}
    assert sum("Retrieved Immutable Evidence" in block for block in contexts["interleaved_provenance"]) == 1
    selected_fields = (
        "selected_ids", "selected_turn_ids_after_dedup", "selected_episode_evidence_excerpt_count",
    )
    for field in selected_fields:
        assert {repr(value["extra"][field]) for value in prepared.values()}.__len__() == 1

def test_final_visible_turn_diagnostics_are_post_context_fit():
    full = _prepared_layout("memory_first")
    assert set(full["extra"]["final_visible_claim_evidence_turn_keys"]) == {"E1:c1", "E1:c2"}
    assert set(full["extra"]["final_visible_episode_excerpt_turn_keys"]) == {"E2:e"}
    assert set(full["extra"]["final_visible_direct_turn_keys"]) == {"E3:d"}

    # Fit the claim block exactly; its source block must contribute no visible turn.
    claim_only = _prepared_layout("memory_first")
    claim_block = claim_only["context"].split("\n\n")[0]
    agent = MemFolioAgent(
        llm_client=_no_op_llm_client(), memory_llm_client=_no_op_llm_client(),
        embedding_client=Embedder(), max_tokens=0,
    )
    # Leave room for the first complete structured block but no following source block.
    base = agent.count_tokens(ANSWER_SYSTEM_PROMPT) + agent.count_tokens(
        "The retrieved memory contains conversational evidence. Ground personalized facts in it; use general domain knowledge only for reasoning, and say when personalized evidence is insufficient.\n\n"
        + claim_block + "\n\nWhich evidence?"
    )
    dropped = _prepared_layout("memory_first", max_context_tokens=base)
    assert dropped["extra"]["final_visible_claim_ids"] == ["C1"]
    assert dropped["extra"]["final_visible_claim_evidence_turn_keys"] == []
    assert dropped["extra"]["final_evidence_blocks_removed_by_context_budget_count"] >= 1

    source_block = full["context"].split("\n\n")[2]
    partial_source = "\n".join(source_block.splitlines()[:2])
    truncated_budget = agent.count_tokens(ANSWER_SYSTEM_PROMPT) + agent.count_tokens(
        "The retrieved memory contains conversational evidence. Ground personalized facts in it; use general domain knowledge only for reasoning, and say when personalized evidence is insufficient.\n\n"
        + "\n\n".join(full["context"].split("\n\n")[:2] + [partial_source])
        + "\n\nWhich evidence?"
    )
    truncated = _prepared_layout("memory_first", max_context_tokens=truncated_budget)
    assert truncated["extra"]["final_visible_claim_evidence_turn_keys"] == ["E1:c1"]
    assert truncated["extra"]["final_context_truncated_source_block_count"] == 1

def _query_local_source_store():
    store = MemFolioStore("sources")
    for index, (source, similarity, turns) in enumerate((
        ("A", .9, ("a1", "a2")), ("B", .5, ("b1",)), ("C", .1, ("c1",)),
    )):
        evidence = [TurnEvidence(turn_id, "User", "user", f"{source} evidence {turn_id}") for turn_id in turns]
        vectors = [[similarity, (1 - similarity * similarity) ** .5] for _turn in evidence]
        store.add_episode(
            Episode(f"E{source}", "sources", source, index, None, None, [], None, "", source, evidence),
            [similarity, (1 - similarity * similarity) ** .5], vectors,
        )
    store.add_claim(Claim("C", "User", "user", "fact", "value", evidence=[
        EvidenceRef("EA", "A", ["a1", "a2"]), EvidenceRef("EA", "A", ["a2"]),
        EvidenceRef("EB", "B", ["b1"]), EvidenceRef("EC", "C", ["c1"]),
    ]), [1.0, 0.0])
    return store

def test_query_local_claim_sources_bound_sessions_and_preserve_full_provenance():
    store = _query_local_source_store()
    candidate = {"id": "C", "type": "state_claim", "final_score": 1.0}
    all_sources = MemFolioRetriever(
        store, Embedder(), source_coherence_claim_source_mode="all_provenance",
    )._query_support_info([candidate], [1.0, 0.0])["support_sources"][id(candidate)]
    one_source = MemFolioRetriever(
        store, Embedder(), source_coherence_claim_source_mode="query_relevant",
        source_coherence_claim_max_sources=1,
    )._query_support_info([candidate], [1.0, 0.0])["support_sources"][id(candidate)]
    two_sources = MemFolioRetriever(
        store, Embedder(), source_coherence_claim_source_mode="query_relevant",
        source_coherence_claim_max_sources=2,
    )._query_support_info([candidate], [1.0, 0.0])["support_sources"][id(candidate)]

    assert MemFolioRetriever(store, Embedder())._source_ids(candidate) == {"A", "B", "C"}
    assert all_sources == {"A", "B", "C"}
    assert one_source == {"A"}
    assert two_sources == {"A", "B"}

def test_query_local_claim_source_fallback_and_deterministic_ties():
    store = _query_local_source_store()
    candidate = {"id": "C", "type": "state_claim", "final_score": 1.0}
    for key in store.episode_turn_keys["EA"]:
        store.turn_embeddings.pop(key)
    retriever = MemFolioRetriever(store, Embedder(), source_coherence_claim_max_sources=2)
    sources = retriever._query_support_info([candidate], [1.0, 0.0])["support_sources"][id(candidate)]
    assert sources == {"B", "C"}

    for key in store.episode_turn_keys["EB"] + store.episode_turn_keys["EC"]:
        store.turn_embeddings[key] = [1.0, 0.0]
    tied = retriever._query_support_info([candidate], [1.0, 0.0])["support_sources"][id(candidate)]
    assert tied == {"B", "C"}

    store.turn_embeddings.clear()
    fallback = retriever._query_support_info([candidate], [1.0, 0.0])
    missing = fallback["support_sources"][id(candidate)]
    assert missing == {"A"}  # Deterministic origin-reference fallback.
    assert fallback["full_provenance_fallback_count"] == 0
    assert fallback["reference_fallback_count"] == 1

def test_final_source_coherence_diagnostics_reuse_query_local_attribution():
    store = _query_local_source_store()
    candidate = {"id": "C", "type": "state_claim", "final_score": 1.0}
    retriever = MemFolioRetriever(
        store, Embedder(), selector_mode="source_coherent_mmr", evidence_count=1,
        source_coherence_claim_max_sources=1,
    )
    agent = MemFolioAgent(
        llm_client=_no_op_llm_client(), memory_llm_client=_no_op_llm_client(),
        embedding_client=Embedder(), selector_mode="source_coherent_mmr",
        evidence_count=1, candidate_count=1, inject_source_evidence=False,
        source_coherence_claim_max_sources=1,
    )
    selected, diagnostics = agent._select_evidence_pools(
        retriever, [candidate], [], {}, [[1.0, 0.0]],
    )
    assert [item["id"] for item in selected] == ["C"]
    assert diagnostics["prebudget_query_local_claim_count"] == 1
    assert diagnostics["final_selected_query_local_claim_count"] == 1
    assert diagnostics["prebudget_full_provenance_fallback_count"] == 0
    assert diagnostics["final_selected_full_provenance_fallback_count"] == 0
    assert diagnostics["prebudget_selected_query_support_source_ids"] == ["A"]
    assert diagnostics["final_selected_selected_query_support_source_ids"] == ["A"]
    assert diagnostics["final_selected_source_coherence_selection_gate"]

def test_local_cross_encoder_reranker_is_bounded_stable_and_auditable():
    class FakeCrossEncoder:
        def __init__(self):
            self.calls = []

        def predict(self, pairs, batch_size):
            self.calls.append((pairs, batch_size))
            return [0.0, 1.0]

    store = MemFolioStore("rerank")
    for claim_id in ("a", "b", "c"):
        store.add_claim(Claim(claim_id, "User", "user", "fact", claim_id), [1.0, 0.0])
    fake = FakeCrossEncoder()
    retriever = MemFolioRetriever(
        store, Embedder(), local_reranker_mode="cross_encoder",
        local_reranker_model="fake", local_reranker=fake,
        local_reranker_available_memory_mb=4096,
        local_reranker_top_k=2, local_reranker_batch_size=2,
        local_reranker_weight=1.0,
    )
    candidates = [
        {"id": "a", "type": "state_claim", "score": .9},
        {"id": "b", "type": "state_claim", "score": .8},
        {"id": "c", "type": "state_claim", "score": .7},
    ]
    reranked = retriever._rerank_local("literal raw question", deepcopy(candidates))
    ordered = [item["id"] for item in reranked]
    assert ordered == ["b", "a", "c"]
    assert len(fake.calls) == 1
    assert [pair[0] for pair in fake.calls[0][0]] == ["literal raw question", "literal raw question"]
    assert retriever._reranker_telemetry["local_reranker_candidate_count"] == 2
    assert retriever._reranker_telemetry["local_reranker_ran"] is True
    assert retriever._reranker_telemetry["local_reranker_pre_ordering_sha256"] != retriever._reranker_telemetry["local_reranker_post_ordering_sha256"]
    again = retriever._rerank_local("literal raw question", deepcopy(candidates))
    assert [item["id"] for item in again] == ordered

def test_local_reranker_keeps_tail_below_pool_and_batches_logical_pools():
    class FakeCrossEncoder:
        def __init__(self):
            self.calls = []

        def predict(self, pairs, batch_size):
            self.calls.append((pairs, batch_size))
            # Values deliberately require independent per-pool calibration.
            return [0.0, 1.0, 100.0, 101.0]

    store = MemFolioStore("rerank-pools")
    for claim_id in ("a", "b", "c", "d", "e"):
        store.add_claim(Claim(claim_id, "User", "user", "fact", claim_id), [1.0, 0.0])
    fake = FakeCrossEncoder()
    retriever = MemFolioRetriever(
        store, Embedder(), local_reranker_mode="cross_encoder",
        local_reranker_model="fake-pools", local_reranker=fake,
        local_reranker_available_memory_mb=4096, local_reranker_top_k=2,
        local_reranker_weight=1.0,
    )
    structured, turns = retriever._rerank_local_pools("literal raw question", [
        [{"id": "a", "type": "state_claim", "score": .9}, {"id": "b", "type": "state_claim", "score": .8}, {"id": "c", "type": "state_claim", "score": .79}],
        [{"id": "d", "type": "state_claim", "score": .7}, {"id": "e", "type": "state_claim", "score": .6}],
    ])
    assert len(fake.calls) == 1
    assert [item["id"] for item in structured] == ["b", "a", "c"]
    assert [item["id"] for item in turns] == ["e", "d"]
    assert structured[0]["reranker_calibrated_score"] == 1.0
    assert turns[0]["reranker_calibrated_score"] == 1.0
    assert retriever._reranker_telemetry["local_reranker_logical_pool_count"] == 2
    assert retriever._reranker_telemetry["local_reranker_predict_call_count"] == 1
    assert retriever._reranker_telemetry["local_reranker_completed"] is True

def test_local_reranker_serializes_shared_model_inference_across_workers():
    class SharedCrossEncoder:
        def __init__(self):
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def predict(self, pairs, batch_size):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(.03)
            with self.lock:
                self.active -= 1
            return list(range(len(pairs)))

    store = MemFolioStore("rerank-lock")
    for claim_id in ("a", "b"):
        store.add_claim(Claim(claim_id, "User", "user", "fact", claim_id), [1.0, 0.0])
    shared = SharedCrossEncoder()
    config = {
        "local_reranker_mode": "cross_encoder", "local_reranker_model": "shared-test-model",
        "local_reranker": shared, "local_reranker_available_memory_mb": 4096,
        "local_reranker_top_k": 2, "local_reranker_weight": 1.0,
    }
    retrievers = [MemFolioRetriever(store, Embedder(), **config) for _ in range(2)]
    candidates = [{"id": "a", "type": "state_claim", "score": .9}, {"id": "b", "type": "state_claim", "score": .8}]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda retriever: retriever._rerank_local("literal raw question", deepcopy(candidates)), retrievers))
    assert shared.max_active == 1
    assert all(result[0]["id"] == "b" for result in results)

def test_local_reranker_hashes_and_off_mode_are_deterministic():
    store = MemFolioStore("rerank-order")
    for claim_id in ("a", "b", "c"):
        store.add_claim(Claim(claim_id, "User", "user", "fact", claim_id), [1.0, 0.0])
    candidates = [
        {"id": "b", "type": "state_claim", "score": .8},
        {"id": "a", "type": "state_claim", "score": .9},
        {"id": "c", "type": "state_claim", "score": .7},
    ]
    off = MemFolioRetriever(store, Embedder(), local_reranker_mode="off")
    assert off._rerank_local("q", deepcopy(candidates)) == candidates
    assert off._reranker_telemetry["local_reranker_pre_ordering_sha256"] == off._reranker_telemetry["local_reranker_post_ordering_sha256"]

    class BaselineOrderCrossEncoder:
        def predict(self, pairs, batch_size):
            return list(range(len(pairs), 0, -1))

    on = MemFolioRetriever(
        store, Embedder(), local_reranker_mode="cross_encoder",
        local_reranker_model="baseline-order", local_reranker=BaselineOrderCrossEncoder(),
        local_reranker_available_memory_mb=4096, local_reranker_top_k=2,
    )
    assert [item["id"] for item in on._rerank_local("q", deepcopy(candidates))] == ["a", "b", "c"]
    assert on._reranker_telemetry["local_reranker_pre_ordering_sha256"] == on._reranker_telemetry["local_reranker_post_ordering_sha256"]

def test_local_reranker_preflight_fails_explicitly_without_a_loadable_model(monkeypatch):
    monkeypatch.setattr(
        MemFolioRetriever,
        "_load_local_reranker",
        staticmethod(lambda _config: (_ for _ in ()).throw(RuntimeError("unavailable"))),
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        MemFolioRetriever.preflight_local_reranker({
            "local_reranker_mode": "cross_encoder",
            "local_reranker_model": "missing",
            "local_reranker_available_memory_mb": 4096,
            "local_reranker_auto_disable_on_low_memory": False,
        })

def test_source_coherent_mmr_uses_query_local_claim_sources_and_retains_competitive_sessions():
    store = _query_local_source_store()
    store.add_claim(Claim("C2", "User", "user", "other", "value", evidence=[EvidenceRef("EA", "A", ["a1"])]), [0.0, 1.0])
    candidates = [
        {"id": "C", "type": "state_claim", "final_score": .99},
        {"id": "C2", "type": "state_claim", "final_score": .95},
        {"id": "EB", "type": "episode", "final_score": .45},
    ]
    retriever = MemFolioRetriever(
        store, Embedder(), selector_mode="source_coherent_mmr", evidence_count=2,
        source_coherence_claim_max_sources=1, source_coherence_max_sources=1,
        source_coherence_bonus=.2, source_coherence_penalty=.1,
    )
    selected, diagnostics = retriever.select_candidates(candidates, query_vector=[1.0, 0.0])
    assert [item["id"] for item in selected] == ["C", "C2"]
    assert diagnostics["preferred_query_support_source_ids"] == ["A"]
    assert diagnostics["prebudget_query_support_source_ids"] == ["A"]
    assert diagnostics["prebudget_source_coherence_filter_count"] == 0

    competitive = MemFolioRetriever(
        store, Embedder(), selector_mode="source_coherent_mmr", evidence_count=2,
        source_coherence_max_sources=2, source_coherence_score_ratio=.7,
    )
    both = competitive._preferred_sources({"A": 1.0, "B": .8})
    assert both == {"A", "B"}

def test_source_coherence_start_rank_delays_only_the_coherence_preference():
    store = MemFolioStore("coherence-gate")
    for episode_id, source, vector in (("EA", "A", [1.0, 0.0]), ("EB", "B", [0.0, 1.0])):
        turn = TurnEvidence("t", "User", "user", source)
        store.add_episode(
            Episode(episode_id, "ctx", source, 0, None, None, [], None, "", source, [turn]),
            vector,
            [vector],
        )
    for claim_id, episode_id, vector in (("C1", "EA", [1.0, 0.0]), ("C2", "EB", [0.0, 1.0]), ("C3", "EA", [1.0, 0.0])):
        store.add_claim(Claim(claim_id, "User", "user", "fact", claim_id, evidence=[EvidenceRef(episode_id, store.episodes[episode_id].source_session_id, ["t"])]), vector)
    candidates = [
        {"id": "C1", "type": "state_claim", "final_score": 1.0},
        {"id": "C2", "type": "state_claim", "final_score": .6},
        {"id": "C3", "type": "state_claim", "final_score": .5},
    ]
    base = MemFolioRetriever(
        store, Embedder(), selector_mode="source_coherent_mmr", mmr_lambda=1.0,
        source_coherence_max_sources=1, source_coherence_bonus=.5, source_coherence_penalty=.5,
    )
    explicit_zero = MemFolioRetriever(
        store, Embedder(), selector_mode="source_coherent_mmr", mmr_lambda=1.0,
        source_coherence_max_sources=1, source_coherence_bonus=.5, source_coherence_penalty=.5,
        source_coherence_start_rank=0,
    )
    expected, _ = base.select_candidates(deepcopy(candidates), count=3, query_vector=[1.0, 0.0])
    actual, _ = explicit_zero.select_candidates(deepcopy(candidates), count=3, query_vector=[1.0, 0.0])
    assert actual == expected  # start rank zero preserves historical selection.

    delayed_retriever = MemFolioRetriever(
        store, Embedder(), selector_mode="source_coherent_mmr", mmr_lambda=1.0,
        source_coherence_max_sources=1, source_coherence_bonus=.5, source_coherence_penalty=.5,
        source_coherence_start_rank=2,
    )
    delayed, diagnostics = delayed_retriever.select_candidates(deepcopy(candidates), count=3, query_vector=[1.0, 0.0])
    assert [item["id"] for item in expected] == ["C1", "C3", "C2"]
    assert [item["id"] for item in delayed] == ["C1", "C2", "C3"]
    assert diagnostics["prebudget_source_coherence_selection_gate"] == [
        {"id": "C1", "selected_rank": 1, "coherence_active": False},
        {"id": "C2", "selected_rank": 2, "coherence_active": False},
        {"id": "C3", "selected_rank": 3, "coherence_active": True},
    ]
    assert diagnostics["prebudget_source_coherence_selections_before_active"] == 2
    assert diagnostics["prebudget_source_coherence_selections_with_active"] == 1
    assert base._query_support_info(candidates, [1.0, 0.0]) == delayed_retriever._query_support_info(candidates, [1.0, 0.0])

    agent = MemFolioAgent(
        llm_client=_no_op_llm_client(), memory_llm_client=_no_op_llm_client(),
        embedding_client=Embedder(), selector_mode="source_coherent_mmr",
        mmr_lambda=1.0, source_coherence_max_sources=1,
        source_coherence_bonus=.5, source_coherence_penalty=.5,
        source_coherence_start_rank=2, evidence_count=2, candidate_count=3,
        inject_source_evidence=False,
    )
    selected, staged = agent._select_evidence_pools(
        delayed_retriever, deepcopy(candidates), [], {}, [[1.0, 0.0]],
    )
    assert len(selected) == 2
    assert staged["prebudget_source_coherence_selections_before_active"] == 2
    assert staged["prebudget_source_coherence_selections_with_active"] == 1
    assert staged["final_selected_source_coherence_selections_before_active"] == 2
    assert staged["final_selected_source_coherence_selections_with_active"] == 0
    assert len(staged["prebudget_source_coherence_selection_gate"]) == 3
    assert len(staged["final_selected_source_coherence_selection_gate"]) == 2

def test_soft_support_global_excerpt_selection_is_global_deduplicated_and_optional():
    episodes = []
    vectors = {}
    for rank, (episode_id, turn_id, similarity) in enumerate((
        ("E1", "a", .99), ("E2", "support", .96), ("E3", "weak", .1), ("E4", "other", .8),
    )):
        turn = TurnEvidence(turn_id, "User", "user", turn_id)
        episode = Episode(episode_id, "ctx", episode_id, rank, None, None, [], None, "", episode_id, [turn])
        episodes.append((rank, episode))
        vectors[(episode_id, turn_id)] = [similarity, (1 - similarity * similarity) ** .5]

    global_selected = select_global_episode_evidence(episodes, [1.0, 0.0], Embedder(), 2, turn_vector_cache=dict(vectors))
    zero_selected, zero_details = select_soft_support_global_episode_evidence(
        episodes, [1.0, 0.0], Embedder(), 2, {("E2", "support")}, 0.0,
        turn_vector_cache=dict(vectors),
    )
    assert zero_selected == global_selected[0]
    assert [item["episode_id"] for item in zero_details["selected"]] == ["E1", "E2"]

    promoted, details = select_soft_support_global_episode_evidence(
        episodes, [1.0, 0.0], Embedder(), 1, {("E2", "support")}, .05,
        turn_vector_cache=dict(vectors),
    )
    assert list(promoted) == ["E2"]
    assert round(details["selected"][0]["base_relevance"], 6) == .96
    assert round(details["selected"][0]["soft_score"], 6) == 1.01

    weak, weak_details = select_soft_support_global_episode_evidence(
        episodes, [1.0, 0.0], Embedder(), 1, {("E3", "weak")}, .05,
        turn_vector_cache=dict(vectors),
    )
    assert list(weak) == ["E1"]
    assert weak_details["support_candidate_count"] == 1

    deduplicated, dedup_details = select_soft_support_global_episode_evidence(
        episodes, [1.0, 0.0], Embedder(), 4, {("E2", "support")}, .05,
        excluded_turns={("E2", "support"), ("E4", "other")}, turn_vector_cache=dict(vectors),
    )
    assert "E2" not in deduplicated and "E4" not in deduplicated
    assert dedup_details["deduplicated_count"] == 2
    assert dedup_details["support_candidate_count"] == 0

    # A late episode wins on relevance even though selected-memory order differs.
    reordered, _ = select_soft_support_global_episode_evidence(
        list(reversed(episodes)), [1.0, 0.0], Embedder(), 1, set(), 0.0,
        turn_vector_cache=dict(vectors),
    )
    assert list(reordered) == ["E1"]

def test_joint_episode_support_reservation_is_global_and_deduplicated():
    episodes = []
    for identifier, score in (("E1", .91), ("E2", .40), ("E3", .88), ("E4", .35), ("E5", .80)):
        turn = TurnEvidence(f"{identifier}-turn", "User", "user", identifier)
        episode = Episode(identifier, "ctx", identifier, 0, None, None, [], None, "", identifier, [turn])
        episodes.append((0, episode, turn, score))
    selected, candidate_count, deduplicated, keys = select_joint_episode_support_evidence(episodes, 3)
    assert candidate_count == 5
    assert deduplicated == 0
    assert list(selected) == ["E1", "E3", "E5"]
    assert keys == [("E1", "E1-turn"), ("E3", "E3-turn"), ("E5", "E5-turn")]

    duplicate, count, deduplicated, keys = select_joint_episode_support_evidence(
        episodes[:2], 3, {("E1", "E1-turn")},
    )
    assert count == 1
    assert deduplicated == 1
    assert list(duplicate) == ["E2"]
    assert keys == [("E2", "E2-turn")]

    # A smaller support pool leaves capacity for the ordinary global fill.
    filled, details = select_joint_episode_evidence(
        [(index, episode, ) for index, (_rank, episode, _turn, _score) in enumerate(episodes[:3])],
        episodes[:1], [1.0, 0.0], Embedder(), 3,
    )
    assert details["support_reserved_count"] == 1
    assert details["global_fill_count"] == 2
    assert sum(len(turns) for turns in filled.values()) == 3

    tied_rows = [
        (rank, episode, turn, 1.0)
        for rank, (_old_rank, episode, turn, _score) in enumerate(reversed(episodes[:3]))
    ]
    _selected, _count, _dedup, tied_keys = select_joint_episode_support_evidence(tied_rows, 3)
    assert tied_keys == [("E1", "E1-turn"), ("E2", "E2-turn"), ("E3", "E3-turn")]

def _episode(identifier, recorded_at, vector):
    return Episode(identifier, "ctx", identifier, 0, None, recorded_at, ["User"], "primary_user", "", identifier, []), vector

def test_temporal_parser_is_conservative_and_supports_bounded_iso_forms():
    assert parse_temporal_query("What did we discuss in the record dated 2025-03-15?").kind == "exact_record_time"
    assert parse_temporal_query("Where was I living as of 2025/03/15?").kind == "as_of"
    interval = parse_temporal_query("What happened between 2025-01-05 and 2025-01-15?")
    assert interval.start_date.isoformat() == "2025-01-05"
    assert parse_temporal_query("What happened around the 5th?") is None

def test_temporal_episode_channel_adds_exact_record_date_candidate():
    store = MemFolioStore("ctx")
    for episode, vector in (_episode("A", "2025-01-01", [0.0, 1.0]), _episode("B", "2025-03-15", [0.0, 1.0]), _episode("C", "2025-06-01", [1.0, 0.0])):
        store.add_episode(episode, vector)
    retriever = MemFolioRetriever(store, Embedder(), retrieve_claims=False, episode_top_k=1, candidate_count=1, evidence_count=1)
    selected, extra = retriever.retrieve("What did we discuss in the record dated 2025-03-15?")
    assert extra["temporal_constraint_detected"] is True
    assert extra["temporal_episode_candidate_count"] == 1
    assert selected[0]["id"] == "B"
    assert selected[0]["temporal_match_type"] == "exact_record_time"

def test_as_of_retrieval_exposes_historical_state_but_hides_current_version():
    store = MemFolioStore("ctx")
    store.add_episode(Episode("E1", "ctx", "s1", 0, None, "2025-01-01", ["User"], "primary_user", "", "", []), [1.0, 0.0])
    store.add_episode(Episode("E2", "ctx", "s2", 1, None, "2025-03-15", ["User"], "primary_user", "", "", []), [1.0, 0.0])
    old = Claim("A", "User", "primary_user", "lives_in", "Boston", state_slot="residence_location", recorded_at="2025-01-01", valid_from="2025-01-01", valid_to="2025-03-01", status="superseded", evidence=[EvidenceRef("E1", "s1", [])])
    current = Claim("B", "User", "primary_user", "lives_in", "Tokyo", state_slot="residence_location", recorded_at="2025-03-15", valid_from="2025-03-01", status="active", evidence=[EvidenceRef("E2", "s2", [])])
    store.add_claim(old, [1.0, 0.0])
    store.add_claim(current, [1.0, 0.0])
    retriever = MemFolioRetriever(store, Embedder(), retrieve_episodes=False, claim_top_k=10, candidate_count=10, evidence_count=2)
    selected, extra = retriever.retrieve("Where was the user living as of 2025-02-15?")
    assert [item["id"] for item in selected] == ["A"]
    assert extra["temporal_historical_state_candidate_count"] == 1
    assert extra["temporal_future_state_filtered_count"] == 1
    assert old.status == "superseded" and current.status == "active"

def test_non_temporal_retrieval_does_not_activate_temporal_channel():
    store = MemFolioStore("ctx")
    for episode, vector in (_episode("A", "2025-01-01", [1.0, 0.0]), _episode("B", "2025-03-15", [0.0, 1.0])):
        store.add_episode(episode, vector)
    config = dict(retrieve_claims=False, episode_top_k=2, candidate_count=2, evidence_count=2)
    selected_a, extra_a = MemFolioRetriever(store, Embedder(), **config, temporal_retrieval_enabled=False).retrieve("Where does the user live?")
    selected_b, extra_b = MemFolioRetriever(store, Embedder(), **config, temporal_retrieval_enabled=True).retrieve("Where does the user live?")
    assert [item["id"] for item in selected_a] == [item["id"] for item in selected_b]
    assert [(item["fusion_score"], item["final_score"]) for item in selected_a] == [(item["fusion_score"], item["final_score"]) for item in selected_b]
    assert extra_b["temporal_constraint_detected"] is False

def test_planner_merge_recomputes_final_score_and_clears_stale_selection_metadata():
    store = MemFolioStore("ctx")
    retriever = MemFolioRetriever(
        store,
        Embedder(),
        planner_merge_mode="coverage_interleave",
        candidate_count=3,
        evidence_count=1,
        selector_mode="topk",
    )
    merged = retriever.merge_rank_channels([
        [{"id": "A", "type": "episode", "final_score": 0.99, "selection_score": 0.99, "selected_rank": 7}],
        [{"id": "C", "type": "episode", "final_score": 0.01, "selection_score": -3.0, "selected_rank": 8}],
        [{"id": "B", "type": "episode", "final_score": 0.5}],
    ])
    by_id = {item["id"]: item for item in merged}
    assert by_id["A"]["final_score"] == 0.99
    assert by_id["C"]["final_score"] == 0.01
    assert "selection_score" not in by_id["A"] and "selected_rank" not in by_id["A"]
    selected, _ = retriever.select_candidates(merged)
    assert selected[0]["id"] == "A"

def test_ppr_is_bounded_and_conserves_personalized_mass():
    store = MemFolioStore("ctx")
    store.episodes = {
        "E1": Episode("E1", "ctx", 1, 0, None, None, ["User"], "primary_user", "", "one"),
        "E2": Episode("E2", "ctx", 2, 1, None, None, ["User"], "primary_user", "", "two"),
        "E3": Episode("E3", "ctx", 3, 2, None, None, ["User"], "primary_user", "", "three"),
    }
    store.episode_embeddings = {key: [1.0, 0.0] for key in store.episodes}
    store.add_edge("E1", "E2", "EPISODE_SUPPORTS_CLAIM")
    store.add_edge("E2", "E3", "EPISODE_SUPPORTS_CLAIM")
    retriever = MemFolioRetriever(store, Embedder(), ppr_expand_hops=1, ppr_max_iterations=100, ppr_tolerance=1e-12)
    candidates = [
        {"id": "E1", "type": "episode", "score": 0.5},
        {"id": "E2", "type": "episode", "score": 0.25},
    ]
    result = retriever._ppr_impl(candidates)
    assert {item["id"] for item in result} == {"E1", "E2", "E3"}
    assert abs(sum(item["ppr_score"] for item in result) - 1.0) < 1e-9

def test_ppr_expansion_does_not_escape_hop_bound():
    store = MemFolioStore("ctx")
    store.claims = {key: SimpleNamespace() for key in ("C1", "C2", "C3")}
    store.claim_embeddings = {key: [1.0, 0.0] for key in store.claims}
    store.add_edge("C1", "C2", "REFINES")
    store.add_edge("C2", "C3", "REFINES")
    retriever = MemFolioRetriever(store, Embedder(), ppr_expand_hops=1)
    result = retriever._ppr_impl([{"id": "C1", "type": "state_claim", "score": 1.0}])
    assert {item["id"] for item in result} == {"C1", "C2"}

def test_ppr_follows_claim_episode_claim_and_excludes_disconnected_component():
    store = MemFolioStore("ctx")
    store.claims = {key: SimpleNamespace() for key in ("C1", "C2", "C99")}
    store.episodes = {key: SimpleNamespace(source_session_id=key) for key in ("E1", "E99")}
    store.claim_embeddings = {key: [1.0, 0.0] for key in store.claims}
    store.episode_embeddings = {key: [1.0, 0.0] for key in store.episodes}
    store.add_edge("C1", "E1", "CLAIM_SUPPORTED_BY_EPISODE")
    store.add_edge("E1", "C2", "EPISODE_SUPPORTS_CLAIM")
    store.add_edge("C99", "E99", "CLAIM_SUPPORTED_BY_EPISODE")
    retriever = MemFolioRetriever(store, Embedder(), ppr_expand_hops=2)
    result = retriever._ppr_impl([{"id": "C1", "type": "state_claim", "score": 1.0}])
    assert {item["id"] for item in result} == {"C1", "E1", "C2"}

def test_retrieval_hides_superseded_state_versions_but_keeps_history_and_reports_statuses():
    store = MemFolioStore("ctx")
    store.claims = {
        "OLD": Claim("OLD", "Alice", "alice", "lives_in", "Boston", persistence="state", status="superseded", evidence=[EvidenceRef("E1", "s1", ["1"])]),
        "CURRENT": Claim("CURRENT", "Alice", "alice", "lives_in", "Tokyo", persistence="state", status="active", evidence=[EvidenceRef("E2", "s2", ["1"])]),
        "HISTORY": Claim("HISTORY", "Alice", "alice", "worked_at", "Acme", persistence="history", status="standalone", evidence=[EvidenceRef("E3", "s3", ["1"])]),
    }
    store.claim_embeddings = {key: [1.0, 0.0] for key in store.claims}
    store.add_edge("CURRENT", "OLD", "SUPERSEDES")
    retriever = MemFolioRetriever(store, Embedder(), claim_top_k=10, episode_top_k=0, candidate_count=10, evidence_count=10, retrieve_episodes=False)
    selected, extra = retriever.retrieve("where does Alice live")
    ids = {item["id"] for item in selected}
    assert "CURRENT" in ids and "HISTORY" in ids and "OLD" not in ids
    assert extra["hidden_prior_state_candidate_count"] == 1
    assert extra["claim_candidate_status_counts"]["active"] == 1
