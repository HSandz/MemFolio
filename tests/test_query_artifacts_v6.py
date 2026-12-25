"""Tracked regression coverage for compact query artifacts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.locomo.native_unified.judge import CommonJudge
from benchmarks.locomo.native_unified.backends import MemFolioRetrievalBackend
from benchmarks.locomo.native_unified.canonical import canonical_conversation
from methods.memfolio.context import render_claim
from methods.memfolio.schemas import Claim, Episode, TurnEvidence
from methods.memfolio.store import MemFolioStore
from methods.memfolio_agent import MemFolioAgent
from metrics import MetricResult
from src.result import (
    EvaluationReport,
    ResultCollector,
    _encode_schema7_records,
    resolve_retrieval_records,
)
from utils.openrouter_batch import OpenRouterBatchClient
from utils.vertex_batch import (
    BatchChatRequest, BatchChatResponse, VertexBatchClient,
    VertexBatchError, snapshot_prepared_query,
)


def test_locomo_judge_rejects_multiple_verdicts():
    with pytest.raises(ValueError, match="content after"):
        CommonJudge.parse('{"is_correct": true}{"is_correct": false}')
    with pytest.raises(ValueError, match="content after"):
        CommonJudge.parse('{"is_correct": true}}}')


def _fake_batch_client(stage_responses):
    """Exercise the shared retry loop without a provider or filesystem writes."""
    client = object.__new__(VertexBatchClient)
    manifest = {"run_id": "test-run", "jobs": {}}
    submissions = []
    client.model = "fake-model"
    client.project = "test"
    client._progress = lambda _message: None
    client._validate_request_correlation = lambda _requests: None
    client._load_manifest = lambda: manifest
    client._save_manifest = lambda _manifest: None
    client._wait_or_raise_pending = lambda _stage, _entry, _manifest: None
    client._manifest_request_fingerprint = lambda _manifest, _requests: "fingerprint"

    def submit(stage, requests, _run_id):
        submissions.append((stage, [request.request_id for request in requests]))
        return {
            "stage": stage, "job_name": stage, "state": "JOB_STATE_SUCCEEDED",
            "project": "test", "input_uri": stage, "output_uri": stage,
            "submitted_at": "now", "request_count": len(requests),
            "requests": [{"request_id": request.request_id} for request in requests],
            "request_fingerprint": "fingerprint", "responses": {},
        }

    def collect(entry):
        responses = stage_responses[entry["stage"]]
        entry["responses"] = {
            request_id: {"content": response.content, "status": response.status}
            for request_id, response in responses.items()
        }
        return responses

    client._submit = submit
    client._collect = collect
    return client, manifest, submissions


def test_shared_batch_retries_all_failed_rows_as_batch():
    client, manifest, submissions = _fake_batch_client({
        "reader": {
            "a": BatchChatResponse("a", status="provider failed"),
            "b": BatchChatResponse("b", status="provider failed"),
        },
        "reader-retry-1": {
            "a": BatchChatResponse("a", content="answer a"),
            "b": BatchChatResponse("b", content="answer b"),
        },
    })
    requests = [BatchChatRequest(key, [{"role": "user", "content": key}], 0.0, 10) for key in ("a", "b")]
    responses = client.run_stage("reader", requests)
    assert submissions == [("reader", ["a", "b"]), ("reader-retry-1", ["a", "b"])]
    assert {key: response.content for key, response in responses.items()} == {"a": "answer a", "b": "answer b"}
    assert manifest["jobs"]["reader"]["retry_exhausted"] is False


def test_shared_batch_retries_only_invalid_output_and_preserves_good_rows():
    client, manifest, submissions = _fake_batch_client({
        "judge": {
            "good": BatchChatResponse("good", content='{"is_correct": true}'),
            "bad": BatchChatResponse("bad", content="not json"),
        },
        "judge-retry-1": {
            "bad": BatchChatResponse("bad", content='{"is_correct": false}'),
        },
    })
    requests = [BatchChatRequest(key, [{"role": "user", "content": key}], 0.0, 10) for key in ("good", "bad")]
    responses = client.run_stage("judge", requests, response_validator=CommonJudge.parse)
    assert submissions == [("judge", ["good", "bad"]), ("judge-retry-1", ["bad"])]
    assert responses["good"].content == '{"is_correct": true}'
    assert CommonJudge.parse(responses["bad"].content)["is_correct"] is False
    assert "bad" in manifest["jobs"]["judge"]["validation_failures"]


def test_shared_batch_retries_malformed_json_without_caller_validator():
    client, manifest, submissions = _fake_batch_client({
        "structured": {
            "good": BatchChatResponse("good", content='{"value": 1}'),
            "bad": BatchChatResponse("bad", content='{"value": 2}{"value": 3}'),
        },
        "structured-retry-1": {
            "bad": BatchChatResponse("bad", content='```json\n{"value": 2}\n```'),
        },
    })
    requests = [
        BatchChatRequest(key, [{"role": "user", "content": key}], 0.0, 10,
                         response_format={"type": "json_object"})
        for key in ("good", "bad")
    ]
    responses = client.run_stage("structured", requests)
    assert submissions == [("structured", ["good", "bad"]), ("structured-retry-1", ["bad"])]
    assert responses["bad"].status == ""
    assert "bad" in manifest["jobs"]["structured"]["validation_failures"]


def test_shared_batch_does_not_parse_plain_text_as_json():
    client, _manifest, submissions = _fake_batch_client({
        "reader": {"a": BatchChatResponse("a", content="A short direct answer")},
    })
    request = BatchChatRequest("a", [{"role": "user", "content": "question"}], 0.0, 10)
    assert client.run_stage("reader", [request])["a"].content == "A short direct answer"
    assert submissions == [("reader", ["a"])]


def test_shared_batch_exhaustion_is_bounded_and_saved():
    failed = lambda: {"a": BatchChatResponse("a", status="provider failed")}
    client, manifest, submissions = _fake_batch_client({
        stage: failed() for stage in ("reader", "reader-retry-1", "reader-retry-2", "reader-retry-3")
    })
    request = BatchChatRequest("a", [{"role": "user", "content": "a"}], 0.0, 10)
    with pytest.raises(VertexBatchError, match="after 3 retries"):
        client.run_stage("reader", [request])
    assert len(submissions) == 4
    assert manifest["jobs"]["reader"]["missing_request_ids"] == ["a"]
    assert manifest["jobs"]["reader"]["retry_exhausted"] is True


def test_shared_batch_resumes_submitted_retry_without_duplicate_job():
    client, manifest, submissions = _fake_batch_client({
        "reader": {"a": BatchChatResponse("a", status="provider failed")},
        "reader-retry-1": {"a": BatchChatResponse("a", content="answer")},
    })
    manifest["jobs"]["reader"] = {
        "stage": "reader", "job_name": "reader", "state": "JOB_STATE_SUCCEEDED",
        "request_count": 1, "request_fingerprint": "fingerprint",
        "requests": [{"request_id": "a"}], "responses": {},
        "retries": [{
            "stage": "reader-retry-1", "job_name": "reader-retry-1",
            "state": "JOB_STATE_SUCCEEDED", "requests": [{"request_id": "a"}],
            "request_ids": ["a"], "responses": {},
        }],
    }
    request = BatchChatRequest("a", [{"role": "user", "content": "a"}], 0.0, 10)
    assert client.run_stage("reader", [request])["a"].content == "answer"
    assert submissions == []


def test_openrouter_failed_batch_job_returns_rows_for_shared_retry_loop():
    client = object.__new__(OpenRouterBatchClient)
    client._get_job = lambda _job_name: {"status": "failed", "error": "temporary outage"}
    client._progress = lambda _message: None
    entry = {"stage": "judge", "job_name": "job", "requests": [{"request_id": "a"}]}
    assert client._collect(entry) == {}
    assert entry["missing_request_ids"] == ["a"]


def test_openrouter_transient_provider_failure_uses_batch_retry():
    client = object.__new__(OpenRouterBatchClient)
    client._get_job = lambda _job_name: {"status": "failed", "error": "provider timeout"}
    client._progress = lambda _message: None
    entry = {"stage": "reader", "job_name": "job", "requests": [{"request_id": "a"}]}
    assert client._collect(entry) == {}
    assert entry["missing_request_ids"] == ["a"]


def test_openrouter_uses_shared_batch_retry_for_failed_rows():
    fake, _manifest, submissions = _fake_batch_client({
        "judge": {"a": BatchChatResponse("a", status="HTTP 503")},
        "judge-retry-1": {"a": BatchChatResponse("a", content="verdict")},
    })
    client = object.__new__(OpenRouterBatchClient)
    client.__dict__.update(fake.__dict__)
    client._check_support = lambda: (True, "")
    request = BatchChatRequest("a", [{"role": "user", "content": "judge"}], 0.0, 10)
    assert client.run_stage("judge", [request])["a"].content == "verdict"
    assert submissions == [("judge", ["a"]), ("judge-retry-1", ["a"])]


def test_schema8_preserves_run_references_and_hydrates_compact_rows(tmp_path):
    collector = ResultCollector()
    detailed = []
    for query_id, rank, included in (("q1", 1, True), ("q2", 2, False)):
        result = MetricResult(
            query_id=query_id,
            query_type="single_hop",
            score=1.0,
            is_correct=True,
            model_output="answer",
            expected_answer="answer",
            retrieved_count=1,
            retrieved_memories=[{
                "id": "shared", "memory": "canonical memory",
                "selected_rank": rank, "included_in_context": included,
            }],
            details={
                "artifact_references": {"answer": {"request_id": query_id}},
                "locomo_retrieval_quality": {
                    "answer_visible_exact_turn": {"recall": 1.0, "hit": True},
                },
                "method_retrieval": {
                    "retrieval_diagnostics_level": "compact",
                        "final_visible_turn_ledger": [{
                            "episode_id": "episode", "turn_id": query_id,
                            "source_session_id": "session",
                            "routes": ["claim_provenance", "direct_turn"],
                            "complete_rendered_line": True,
                        }],
                },
            },
        )
        collector.add_result(result, context_id=query_id)
        detailed.append(result.to_dict())
    report = EvaluationReport(
        "memfolio", "model", "locomo", "start", "end", 1.0,
        {"total": 2}, detailed,
    )
    _result, _, answers_path = collector.save_reports(
        report, tmp_path, [], include_memory_build=False,
    )

    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    assert answers["artifact_references"] == {
        "result": answers_path.name.replace("_query_answer.json", "_result.json"),
    }
    assert "locomo_retrieval_quality" not in answers["queries"][0]["evaluation_details"]
    assert answers["queries"][0]["retrieval_summary"]["visible"] == {
        "recall": 1.0, "hit": True,
    }

    records_path = answers_path.with_name(
        answers_path.name.replace("_query_answer.json", "_retrieval_records.json")
    )
    payload = json.loads(records_path.read_text(encoding="utf-8"))
    assert payload["version"] == 8
    assert payload["route_dictionary"] == ["claim_provenance", "direct_turn"]
    assert payload["records"][0]["retrieved_memory_ids"] == ["shared"]
    assert "selected_ids" not in payload["records"][0]["method_retrieval"]
    assert "included_ids" not in payload["records"][0]["method_retrieval"]
    assert payload["retrieval_defaults"]["complete_rendered_line"] is True
    assert len(payload["records"][0]["method_retrieval"]["final_visible_turn_ledger"][0]) == 4
    restored = resolve_retrieval_records(payload)
    assert [item["retrieved_memories"][0]["selected_rank"] for item in restored] == [1, 2]
    assert restored[1]["retrieved_memories"][0]["included_in_context"] is False
    assert restored[0]["method_retrieval"]["final_visible_turn_ledger"] == [{
        "episode_id": "episode", "turn_id": "q1", "source_session_id": "session",
        "routes": ["claim_provenance", "direct_turn"], "complete_rendered_line": True,
    }]


def test_start_only_event_time_does_not_invent_an_end_boundary():
    def render(**times):
        claim = Claim("claim", "User", "primary_user", "did", "thing", **times)
        return render_claim(claim, [], {claim.claim_id: claim}, {})

    assert "evt=2026-01-01" in render(event_time_start="2026-01-01")
    assert "event_to:" not in render(event_time_start="2026-01-01")
    assert "event_to:2026-01-02" in render(event_time_end="2026-01-02")
    assert "event_to:" not in render(
        event_time_start="2026-01-03", event_time_end="2026-01-03"
    )
    assert "event_to:2026-01-05" in render(
        event_time_start="2026-01-04", event_time_end="2026-01-05"
    )
    assert "evt=" not in render()


def test_openrouter_terminal_manifest_never_rechecks_or_resubmits(tmp_path):
    client = object.__new__(OpenRouterBatchClient)
    client.model = "model"
    client.config_hash = ""
    client.manifest_path = Path(tmp_path / "batch.json")
    request = BatchChatRequest(
        request_id="request", messages=[{"role": "user", "content": "prompt"}],
        temperature=0.0, max_tokens=16,
    )
    manifest = {
        "version": 3, "provider": "openrouter", "model": "model", "config_hash": "",
        "jobs": {"query-final": {
            "stage": "query-final", "job_name": "job", "state": "completed",
            "request_count": 1,
            "request_fingerprint": client._request_fingerprint([request]),
            "requests": [request.to_manifest_dict()], "missing_request_ids": [],
            "responses": {"request": {
                "content": "answer", "status": "", "input_tokens": 1, "output_tokens": 1,
            }},
        }},
    }
    client._save_manifest(manifest)
    assert client.compact_terminal_manifest()
    saved = json.loads(client.manifest_path.read_text(encoding="utf-8"))
    assert "messages" not in saved["jobs"]["query-final"]["requests"][0]
    assert client.run_stage("query-final", [request])["request"].content == "answer"


def test_schema7_keeps_per_query_ids_and_hydrates_legacy_ledger_rows():
    records = [
        {"query_id": "a", "retrieved_memory_ids": ["a1"], "method_retrieval": {
            "selected_ids": ["a1"], "included_ids": ["a1"],
            "final_visible_turn_ledger": [{"episode_id": "e", "turn_id": "1", "routes": ["direct_turn"], "source_session_id": "s"}],
        }},
        {"query_id": "b", "retrieved_memory_ids": ["b1"], "method_retrieval": {
            "selected_ids": ["b1"], "included_ids": ["different"],
            "final_visible_turn_ledger": [],
        }},
        {"query_id": "c", "retrieved_memory_ids": ["c1"], "method_retrieval": {
            "selected_ids": ["different"], "included_ids": ["c1"],
            "final_visible_turn_ledger": [],
        }},
    ]
    encoded = _encode_schema7_records(records)
    assert "selected_memory_ids" not in encoded
    assert encoded["records"][0]["retrieved_memory_ids"] == ["a1"]
    assert encoded["records"][0]["method_retrieval"]["final_visible_turn_ledger"] == [
        ["e", "1", 1, "s"]
    ]
    assert "selected_ids" not in encoded["records"][0]["method_retrieval"]
    assert encoded["records"][1]["method_retrieval"]["included_ids"] == ["different"]
    assert encoded["records"][2]["method_retrieval"]["selected_ids"] == ["different"]
    payload = {"version": 7, "records": encoded["records"], "route_dictionary": encoded["route_dictionary"]}
    restored = resolve_retrieval_records(payload)
    assert restored[0]["method_retrieval"]["selected_ids"] == ["a1"]
    assert restored[0]["method_retrieval"]["included_ids"] == ["a1"]
    assert restored[0]["method_retrieval"]["final_visible_turn_ledger"][0]["routes"] == ["direct_turn"]

    schema6 = {"version": 6, "route_dictionary": ["direct_turn"], "records": [{
        "retrieved_memory_ids": ["x"], "method_retrieval": {"final_visible_turn_ledger": [["e", "t", 1, "s", True]]},
    }]}
    legacy = resolve_retrieval_records(schema6)[0]["method_retrieval"]
    assert legacy["final_visible_turn_ledger"][0]["complete_rendered_line"] is True
    legacy_values = resolve_retrieval_records({"version": 7, "route_dictionary": ["direct_turn"], "records": [{
        "method_retrieval": {"final_visible_turn_ledger": [["e", "false", 1, "s", False], ["e", "null", 1, "s", None]]},
    }]})[0]["method_retrieval"]
    assert [row["complete_rendered_line"] for row in legacy_values["final_visible_turn_ledger"]] == [False, None]


def test_schema8_four_slot_default_and_explicit_legacy_ledger_values_round_trip():
    records = [{
        "query_id": "q",
        "retrieved_memory_ids": ["m"],
        "method_retrieval": {
            "structured_scaffold_mode": "compact",
            "answer_grounding_instruction": None,
            "selected_ids": ["m"], "included_ids": ["other"],
            "final_visible_turn_ledger": [
                {"episode_id": "e", "turn_id": "complete", "routes": ["direct_turn"], "source_session_id": "s", "complete_rendered_line": True},
                {"episode_id": "e", "turn_id": "false", "routes": ["direct_turn"], "source_session_id": "s", "complete_rendered_line": False},
                {"episode_id": "e", "turn_id": "null", "routes": ["direct_turn"], "source_session_id": "s", "complete_rendered_line": None},
            ],
        },
    }]
    encoded = _encode_schema7_records(records)
    rows = encoded["records"][0]["method_retrieval"]["final_visible_turn_ledger"]
    assert [len(row) for row in rows] == [4, 5, 5]
    payload = {"version": 8, "records": encoded["records"], "route_dictionary": encoded["route_dictionary"], "retrieval_defaults": encoded["retrieval_defaults"]}
    resolved = resolve_retrieval_records(payload)[0]["method_retrieval"]
    assert [row["complete_rendered_line"] for row in resolved["final_visible_turn_ledger"]] == [True, False, None]
    assert resolved["included_ids"] == ["other"]


def test_provenance_dense_renderer_keeps_legacy_packing_and_turn_identity():
    class Embedder:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    store = MemFolioStore("ctx")
    turns = [
        TurnEvidence("D8:2", "Melanie", "user", "Hello | snowman \u2603", "2023-07-15T13:51:00"),
        TurnEvidence("D8:6", "Melanie", "assistant", "Paint\nmore", "2023-07-15T13:51:00", "image | caption"),
    ]
    episode = Episode("episode", "ctx", "8", 0, None, "2023-07-15T13:51:00", ["Melanie"], "primary_user", "", "", turns)
    store.add_episode(episode, [1.0, 0.0], [[1.0, 0.0], [1.0, 0.0]])
    client = SimpleNamespace(chat=lambda *_args, **_kwargs: SimpleNamespace(content="ok"))
    common = dict(llm_client=client, memory_llm_client=client, embedding_client=Embedder(),
                  raw_evidence_expansion_enabled=True, raw_evidence_window_radius=0,
                  raw_evidence_token_budget=1000, raw_evidence_per_session_token_budget=1000)
    legacy = MemFolioAgent(**common)
    dense = MemFolioAgent(**common, raw_evidence_render_mode="provenance_dense")
    legacy_blocks, legacy_diag = legacy._expanded_raw_evidence_blocks(store, [], [], {"episode": turns})
    dense_blocks, dense_diag = dense._expanded_raw_evidence_blocks(store, [], [], {"episode": turns})
    assert legacy_blocks[0]["source_turn_entries"] == dense_blocks[0]["source_turn_entries"]
    assert legacy_diag["raw_evidence_rendered_turn_keys_sha256"] == dense_diag["raw_evidence_rendered_turn_keys_sha256"]
    assert "session 8 @ 2023-07-15T13:51:00" in dense_blocks[0]["text"]
    assert "D8:2 | Melanie/user: Hello | snowman \u2603" in dense_blocks[0]["text"]
    assert "D8:6 | Melanie/assistant: Paint\nmore [Shared image: image | caption]" in dense_blocks[0]["text"]
    assert dense_blocks[0]["legacy_token_count"] == legacy.count_tokens(legacy_blocks[0]["text"])


def test_manifest_projection_stores_prompt_once_and_hydrates_prepared_query():
    prompt = "evidence " * 4000
    prepared = {"messages": [{"role": "user", "content": prompt}], "retrieved_count": 1,
                "retrieved_memories": [], "extra": {"retrieval_record_schema_version": 8,
                "final_visible_turn_ledger": [], "claim_candidates": [{"large": "x" * 10000}]}}
    snapshot = snapshot_prepared_query(prepared)
    request = BatchChatRequest("r", snapshot["messages"], 0.0, 32,
                               metadata={"prepared_query": snapshot})
    old = len(json.dumps(BatchChatRequest("r", prepared["messages"], 0.0, 32,
                                          metadata={"prepared_query": prepared}).to_manifest_dict()).encode())
    projected = request.to_manifest_projection()
    assert len(json.dumps(projected).encode()) * 2 < old
    restored = BatchChatRequest.from_manifest_dict(projected)
    assert restored.metadata["prepared_query"]["messages"] == restored.messages


def test_memfolio_native_blocks_keep_existing_claim_and_episode_turns():
    records = [
        {"id": "claim", "type": "state_claim", "final_score": 0.8,
         "all_provenance_evidence": [
             {"evidence": {"source_turn_ids": ["D1:1"]}},
             {"evidence": {"source_turn_ids": ["D2:3"]}},
         ]},
        {"id": "episode", "type": "episode", "final_score": 0.4,
         "episode_archive_turn_ids": ["D3:1", "D3:2"]},
    ]
    blocks = [
        {"block": {"record_id": "claim", "representation": "claim"},
         "text": "[State] known fact", "truncated": False},
        {"block": {"record_id": "episode", "representation": "episode"},
         "text": "[Episode] summary", "truncated": False},
        {"block": {"record_id": None, "representation": "direct_turn",
                   "source_turn_entries": [("episode", "D3:2", "source text")]},
         "text": "source text", "truncated": False},
    ]

    evidence = MemFolioAgent._native_evidence_from_blocks(blocks, records)

    assert [item["source_turn_ids"] for item in evidence] == [
        ["D1:1", "D2:3"], ["D3:1", "D3:2"], ["D3:2"],
    ]
    assert [item["metadata"]["provenance_basis"] for item in evidence] == [
        "claim_evidence_refs", "episode_archive", "rendered_source_turns",
    ]


def test_memfolio_extraction_does_not_invent_claims_after_failed_repair():
    class Embedder:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    class Client:
        def __init__(self):
            self.outputs = iter([
                "not json", "still not json", "still not json",
            ])
            self.prompts = []

        def chat(self, messages, **kwargs):
            self.prompts.append(messages)
            return SimpleNamespace(content=next(self.outputs))

    client = Client()
    agent = MemFolioAgent(
        llm_client=client, memory_llm_client=client, embedding_client=Embedder(),
        enable_state_compilation=False,
    )
    backend = MemFolioRetrievalBackend(agent, provenance={})
    conversation = canonical_conversation("ctx", [SimpleNamespace(
        session_id="s1", date_time="2023-01-01", dialogues=[
            {"speaker": "User", "text": "I use vim.", "dia_id": "t1"},
        ],
    )], "User", "Friend")
    backend.build(conversation)
    assert len(agent._store("ctx").claims) == 0
    assert len(agent._store("ctx").episodes) == 1
    assert len(client.prompts) == 3
    retrieved = backend.retrieve("What editor does User use?")
    assert retrieved.evidence
    assert all(item.source_turn_ids == ["t1"] for item in retrieved.evidence)
