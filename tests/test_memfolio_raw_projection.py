"""Behavioral regression coverage for immutable raw-evidence projection."""

from types import SimpleNamespace

from methods.memfolio.schemas import Claim, Episode, EvidenceRef, TurnEvidence
from methods.memfolio.store import MemFolioStore
from methods.memfolio_agent import MemFolioAgent


class Embedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def agent(**kwargs):
    client = SimpleNamespace(chat=lambda *_args, **_kwargs: SimpleNamespace(content="ok"))
    return MemFolioAgent(llm_client=client, memory_llm_client=client, embedding_client=Embedder(), **kwargs)


def store(turns=("a", "b", "c", "d", "e")):
    result = MemFolioStore("ctx")
    episode = Episode("E", "ctx", "session", 0, None, "2025-01-01", ["User"],
                      "primary_user", "", "episode", [
                          TurnEvidence(turn, "User", "user", f"text-{turn}") for turn in turns
                      ])
    result.add_episode(episode, [1.0, 0.0], [[1.0, 0.0] for _ in turns])
    return result


def rendered_keys(blocks):
    return {
        (episode_id, turn_id)
        for block in blocks for episode_id, turn_id, _line in block["source_turn_entries"]
    }


def test_true_distance_shells_and_literal_question_independence():
    memory = store()
    support = {"E": [memory.episodes["E"].turn_evidence[2]]}
    one = agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=1,
                raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
                raw_evidence_budget_allocation_mode="anchor_first_round_robin")
    blocks, diagnostics = one._expanded_raw_evidence_blocks(memory, [], [], support, literal_question="ascii words")
    assert diagnostics["raw_evidence_neighbor_turns_retained_by_distance"] == {"1": 2}
    assert rendered_keys(blocks) == {("E", "b"), ("E", "c"), ("E", "d")}
    two = agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=2,
                raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
                raw_evidence_budget_allocation_mode="anchor_first_round_robin")
    blocks_a, diagnostics_a = two._expanded_raw_evidence_blocks(memory, [], [], support, literal_question="English stop words")
    blocks_b, diagnostics_b = two._expanded_raw_evidence_blocks(memory, [], [], support, literal_question="完全不同的问题")
    assert set(map(int, diagnostics_a["raw_evidence_neighbor_turns_retained_by_distance"])) <= {1, 2}
    assert rendered_keys(blocks_a) == rendered_keys(blocks_b)
    assert diagnostics_a["raw_evidence_context_sha256"] == diagnostics_b["raw_evidence_context_sha256"]


def test_overlapping_anchor_windows_keep_unique_turns_at_true_distances():
    memory = store(("a", "b", "c", "d", "e", "f", "g"))
    high = Claim("high", "User", "primary_user", "fact", "high", evidence=[EvidenceRef("E", "session", ["b"])])
    low = Claim("low", "User", "primary_user", "fact", "low", evidence=[EvidenceRef("E", "session", ["d"])])
    memory.add_claim(high, [1.0, 0.0])
    memory.add_claim(low, [1.0, 0.0])
    projection = agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=2,
                       raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
                       raw_evidence_budget_allocation_mode="anchor_first_round_robin")
    blocks, diagnostics = projection._expanded_raw_evidence_blocks(
        memory, [high, low], [], {}, selected_items=[
            {"id": "high", "type": "state_claim", "selection_rank": 1, "final_score": 1.0},
            {"id": "low", "type": "state_claim", "selection_rank": 9, "final_score": .1},
        ])
    assert rendered_keys(blocks) == {("E", turn) for turn in ("a", "b", "c", "d", "e", "f")}
    assert diagnostics["raw_evidence_neighbor_turns_retained_by_distance"] == {"1": 3, "2": 1}
    assert diagnostics["raw_evidence_rendered_turn_count"] == 6


def test_residual_blocks_remove_only_exact_raw_duplicates_and_keep_rejected_anchor_visible():
    memory = store(("a",))
    direct = next(iter(memory.turn_embeddings))
    projection = agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
                       raw_evidence_token_budget=0, raw_evidence_per_session_token_budget=0,
                       answer_context_layout="memory_first")
    prepared = projection._compile_query_context(
        "question", None, memory, [{"id": direct, "type": "turn", "selection_rank": 1}], {}, [[1.0, 0.0]],
    )
    extra = prepared["extra"]
    assert extra["raw_evidence_anchor_fallback_turn_count"] == 1
    assert extra["answer_visible_anchor_missing_count"] == 0
    assert extra["duplicate_source_turns_omitted_count"] == 0
    assert extra["residual_direct_turn_count"] == 1


def test_cap_rejected_unexcerpted_claim_anchor_gets_a_supplemental_residual_block():
    memory = store(("a", "b"))
    claim = Claim("C", "User", "primary_user", "fact", "value", evidence=[
        EvidenceRef("E", "session", ["a"]), EvidenceRef("E", "session", ["b"]),
    ])
    memory.add_claim(claim, [1.0, 0.0])
    projection = agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
                       raw_evidence_token_budget=0, raw_evidence_per_session_token_budget=0,
                       max_source_excerpts_per_claim=1, answer_context_layout="memory_first")
    prepared = projection._compile_query_context(
        "question", None, memory, [{"id": "C", "type": "state_claim", "selection_rank": 1}], {}, [[1.0, 0.0]],
    )
    extra = prepared["extra"]
    assert extra["answer_visible_anchor_missing_count"] == 0
    assert extra["raw_evidence_anchor_fallback_turn_count"] == 2
    assert extra["residual_claim_evidence_turn_count"] == 2


def test_presentation_reordering_cannot_change_raw_turn_membership():
    memory = store(("a", "b", "c"))
    ids = list(memory.turn_embeddings)
    normal = [
        {"id": ids[0], "type": "turn", "selection_rank": 1, "presentation_rank": 1, "final_score": 1.0},
        {"id": ids[2], "type": "turn", "selection_rank": 2, "presentation_rank": 2, "final_score": .5},
    ]
    reranked = [dict(normal[1], presentation_rank=1), dict(normal[0], presentation_rank=2)]
    first_anchor = (memory.episodes["E"], memory.episodes["E"].turn_evidence[0])
    anchor_only = agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
                        raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000,
                        raw_evidence_budget_allocation_mode="anchor_first_round_robin")
    _, anchor_diagnostics = anchor_only._expanded_raw_evidence_blocks(
        memory, [], [], {}, selected_items=normal[:1], direct_turn_anchors=[first_anchor],
    )
    projection = agent(raw_evidence_expansion_enabled=True, raw_evidence_window_radius=1,
                       raw_evidence_token_budget=anchor_diagnostics["raw_evidence_estimated_tokens_used"],
                       raw_evidence_per_session_token_budget=1000,
                       raw_evidence_budget_allocation_mode="anchor_first_round_robin")
    normal_blocks, _ = projection._expanded_raw_evidence_blocks(
        memory, [], [], {}, selected_items=normal,
        direct_turn_anchors=[(memory.episodes["E"], memory.episodes["E"].turn_evidence[0]),
                             (memory.episodes["E"], memory.episodes["E"].turn_evidence[2])],
    )
    reranked_blocks, _ = projection._expanded_raw_evidence_blocks(
        memory, [], [], {}, selected_items=reranked,
        direct_turn_anchors=[(memory.episodes["E"], memory.episodes["E"].turn_evidence[2]),
                             (memory.episodes["E"], memory.episodes["E"].turn_evidence[0])],
    )
    assert rendered_keys(normal_blocks) == rendered_keys(reranked_blocks) == {("E", "a")}
