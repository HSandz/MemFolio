"""Contracts for compact MemFolio rendering and artifacts."""

import json

from methods.memfolio.context import render_claim, render_claim_legacy, render_episode
from methods.memfolio.schemas import Claim, Episode, EvidenceRef, TurnEvidence
from src.result import resolve_retrieval_records
from utils.vertex_batch import BatchChatRequest, VertexBatchClient


def test_compact_scaffold_is_deterministic_and_retains_nondefault_semantics():
    episode = Episode(
        "episode-internal", "ctx|1", "session:1", 2, "event-1", "2026-01-02",
        ["Ana|Belle", "Zoë"], "third_party", "", "Discussed A|B and a newline\nvalue.",
        [TurnEvidence("t|1", "Ana|Belle", "user", "raw text", timestamp="2026-01-02")],
        recorded_at_raw="January 2, 2026", code="e7",
    )
    old = Claim("old", "Ana|Belle", "speaker:ana", "dose", "4mg", code="c0")
    claim = Claim(
        "current", "Ana|Belle", "speaker:ana", "dose", "5mg|night", polarity="negative",
        modality="uncertain", persistence="history", recorded_at="2026-01-02",
        valid_from="2026-01-01", valid_to="2026-01-03", valid_time_text="yesterday|today",
        status="contested", confidence=0.4, subject_id="speaker:ana", event_time_start="2026-01-01",
        event_time_end="2026-01-02", event_time_precision="approximate", code="c1",
        qualifiers={"route": "oral|with food"}, evidence=[
            EvidenceRef(episode.episode_id, episode.source_session_id, ["t|1"], "origin"),
        ],
    )
    edges = [{"source_id": claim.claim_id, "target_id": old.claim_id, "relation_type": "SUPERSEDES", "weight": 0.7}]
    compact = render_claim(claim, edges, {claim.claim_id: claim, old.claim_id: old}, {episode.episode_id: episode})

    assert compact == render_claim(claim, edges, {claim.claim_id: claim, old.claim_id: old}, {episode.episode_id: episode})
    for marker in ("[State c1]", "Ana/speaker:ana", "p=negative", "m=uncertain", "l=history", "c=0.4", "from:", "to:", "qual=", "SUPERSEDES c0", "ev="):
        assert marker in compact
    rendered_episode = render_episode(episode)
    for marker in ("[Episode e7@ssession:1.2@2026-01-02]", "Ana|Belle", "scope="):
        assert marker in rendered_episode
    # The structured representation carries no raw turn prose; raw blocks are
    # rendered independently and remain byte-for-byte untouched by this path.
    assert "raw text" not in rendered_episode
    assert len(compact.split()) < len(render_claim_legacy(claim, edges, {claim.claim_id: claim, old.claim_id: old}, {episode.episode_id: episode}).split())


def test_compact_artifact_adapters_preserve_order_and_remove_terminal_prompts(tmp_path):
    payload = {
        "version": 5,
        "memories_by_id": {"m": {"id": "m", "type": "state_claim"}},
        "records": [{
            "query_id": "q", "retrieved_memory_ids": ["m", "m"],
            "retrieved_memory_details": [{"selection_score": 0.8}, {"selection_score": 0.3}],
        }],
    }
    restored = resolve_retrieval_records(payload)[0]["retrieved_memories"]
    assert [item["selection_score"] for item in restored] == [0.8, 0.3]

    client = VertexBatchClient(
        model="model", project="project", location="global", credentials=object(),
        gcs_uri="gs://bucket/prefix", manifest_path=tmp_path / "manifest.json", wait=True,
    )
    request = BatchChatRequest(
        request_id="r", messages=[{"role": "user", "content": "prompt body"}],
        temperature=0.0, max_tokens=10, metadata={
            "query_id": "q", "prepared_query": {"messages": [{"content": "duplicate"}]},
        },
    )
    manifest = {
        "version": 3, "model": "model", "gcs_uri": "gs://bucket/prefix", "config_hash": "",
        "jobs": {"query-final": {
            "stage": "query-final", "job_name": "job", "state": "JOB_STATE_SUCCEEDED",
            "request_count": 1, "request_fingerprint": client._request_fingerprint([request]),
            "requests": [request.to_manifest_dict()], "missing_request_ids": [],
            "responses": {"r": {"content": "answer", "status": "", "input_tokens": 1, "output_tokens": 1}},
        }},
    }
    client._save_manifest(manifest)
    assert client.compact_terminal_manifest()
    compact = json.loads((tmp_path / "manifest.json").read_text())
    saved = compact["jobs"]["query-final"]["requests"][0]
    assert "messages" not in saved and "prepared_query" not in saved["metadata"]
    assert client.run_stage("query-final", [request])["r"].content == "answer"
