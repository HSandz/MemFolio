from types import SimpleNamespace

from benchmarks.locomo.native_unified.backends import AdapterRetrievalBackend
from benchmarks.locomo.native_unified.budget import pack_evidence
from benchmarks.locomo.native_unified.renderer import render_evidence
from benchmarks.locomo.native_unified.types import RetrievedEvidence
from methods.memfolio_agent import MemFolioAgent


def _exported(blocks, records):
    return MemFolioAgent._native_evidence_from_blocks(
        [{"block": block, "text": block["text"], "truncated": False} for block in blocks],
        records,
    )


def test_native_boundary_exports_direct_immutable_turn_text_and_provenance():
    exported = _exported([
        {
            "text": "[Retrieved Immutable Evidence episode / session s1]\n  Alice (2024-01-01): hello",
            "representation": "direct_turn",
            "record_id": "turn-1",
            "source_session_id": "s1",
            "source_turn_entries": [("ep-1", "turn-1", "  Alice (2024-01-01): hello")],
        },
    ], [{"id": "turn-1", "type": "immutable_turn", "selection_rank": 2, "final_score": .8}])
    backend = AdapterRetrievalBackend(SimpleNamespace(set_context_id=lambda _value: None), {})
    result = backend._records_from_prepared({"native_evidence": exported}, "test")
    assert result.evidence[0].text.endswith("Alice (2024-01-01): hello")
    assert result.evidence[0].source_turn_ids == ["turn-1"]
    assert result.evidence[0].source_session_ids == ["s1"]


def test_native_boundary_preserves_claim_and_episode_source_blocks_in_order():
    blocks = [
        {
            "text": "claim summary", "representation": "claim", "record_id": "claim-1",
        },
        {
            "text": "claim source", "representation": "claim_evidence",
            "provenance_record_id": "claim-1", "source_session_id": "s1",
            "source_turn_entries": [("ep-1", "turn-2", "source")],
        },
        {
            "text": "episode source", "representation": "episode_excerpt",
            "record_id": "ep-1", "source_session_id": "s2",
            "source_turn_entries": [("ep-1", "turn-3", "excerpt")],
        },
    ]
    records = [
        {"id": "claim-1", "type": "state_claim", "selection_rank": 1, "final_score": .9},
        {"id": "ep-1", "type": "episode", "selection_rank": 2, "final_score": .7},
    ]
    exported = _exported(blocks, records)
    assert [item["native_type"] for item in exported] == ["claim", "claim_evidence", "episode_excerpt"]
    assert [item["native_rank"] for item in exported] == [1, 2, 3]
    assert exported[1]["source_turn_ids"] == ["turn-2"]
    assert exported[2]["source_session_ids"] == ["s2"]
    assert all("answer" not in item and "category" not in item for item in exported)


def test_packer_preserves_exact_rendered_prefix_and_truncation():
    evidence = [
        RetrievedEvidence("alpha beta", "a", visible_timestamp="2024-01-01", visible_speaker="Alice"),
        RetrievedEvidence("gamma delta epsilon", "b", visible_speaker="Bob"),
    ]

    def count(text):
        return len(text.split())

    def truncate(text, tokens):
        return " ".join(text.split()[:tokens])

    packed, used = pack_evidence(evidence, 15, count, truncate, render_evidence)
    assert [item.native_id for item in packed] == ["a", "b"]
    assert render_evidence(packed).startswith("[Evidence 1]")
    assert used == count(render_evidence(packed))
