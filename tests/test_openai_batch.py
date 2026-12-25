"""Mocked OpenAI and Bifrost Batch transport regression tests."""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator
from benchmarks.medmemorybench import rejudge
from methods.memfolio_agent import MemFolioAgent
from src.config import APIConfig, DatasetConfig, MethodConfig, resolve_judge_model_config
from src.evaluator import Evaluator
from utils.batch_client import create_batch_client
from utils.llm_client import (
    GeminiVertexClient,
    LLMResponse,
    OpenAIClient,
    OpenRouterClient,
    get_usage_tracker,
    is_batch_provider,
)
from utils.llm_cache import LLMResponseCache
from utils.openai_batch import (
    OpenAICompatibleBatchError,
    OpenAICompatibleBatchClient,
    OpenAICompatibleBatchPending,
    OpenAICompatibleBatchUnsupported,
)
from utils.openrouter_batch import OpenRouterBatchClient
from utils.vertex_batch import (
    MANIFEST_VERSION, BatchChatRequest, BatchChatResponse, VertexBatchClient,
)


def _row(request_id, answer, *, usage=None, service_tier=None):
    return {
        "custom_id": request_id,
        "response": {
            "status_code": 200,
            "body": {
                "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                "usage": usage or {"prompt_tokens": 5, "completion_tokens": 2},
                "service_tier": service_tier,
            },
        },
        "error": None,
    }


class _Files:
    def __init__(self):
        self.uploads = []
        self.downloads = []
        self.contents = {}
        self.create_error = None
        self.list_error = None
        self.list_calls = []

    def list(self, **kwargs):
        self.list_calls.append(kwargs)
        if self.list_error:
            raise self.list_error
        return SimpleNamespace(data=[])

    def create(self, **kwargs):
        self.uploads.append(kwargs)
        if self.create_error:
            raise self.create_error
        return SimpleNamespace(model_dump=lambda: {"id": "file-input"})

    def content(self, file_id, **kwargs):
        self.downloads.append((file_id, kwargs))
        rows = self.contents[file_id]
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        return SimpleNamespace(content=data)


class _Batches:
    def __init__(self):
        self.creates = []
        self.retrieves = []
        self.state = "completed"
        self.create_error = None
        self.output_file_id = "file-output"
        self.error_file_id = None
        self.list_error = None
        self.list_calls = []

    def list(self, **kwargs):
        self.list_calls.append(kwargs)
        if self.list_error:
            raise self.list_error
        return SimpleNamespace(data=[])

    def create(self, **kwargs):
        self.creates.append(kwargs)
        if self.create_error:
            raise self.create_error
        return SimpleNamespace(model_dump=lambda: {"id": "batch-1", "status": "validating"})

    def retrieve(self, batch_id, **kwargs):
        self.retrieves.append((batch_id, kwargs))
        return SimpleNamespace(model_dump=lambda: {
            "id": batch_id,
            "status": self.state,
            "output_file_id": self.output_file_id,
            "error_file_id": self.error_file_id,
        })


def _direct(base_url="https://api.openai.com/v1", *, model="gpt-5.1"):
    client = object.__new__(OpenAIClient)
    client.model = model
    client.temperature = 0.0
    client.max_tokens = 2000
    client.reasoning_effort = "low"
    client.service_tier = "priority"
    client.think = None
    client.nim_thinking_enabled = None
    client.nim_reasoning_budget = None
    files, batches = _Files(), _Batches()
    client.client = SimpleNamespace(base_url=base_url, files=files, batches=batches)
    calls = []

    def chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return LLMResponse(content="realtime", input_tokens=3, output_tokens=1)

    client.chat = chat
    return client, calls


def _request(request_id, text):
    return BatchChatRequest(
        request_id=request_id,
        messages=[{"role": "system", "content": "Answer briefly."},
                  {"role": "user", "content": text}],
        temperature=0.0,
        max_tokens=2000,
        reasoning_effort="medium",
        response_format={"type": "json_object"},
        operation="query.answer",
    )


def _batch(direct, tmp_path, *, wait=True):
    return create_batch_client(
        direct, gcs_uri=None, manifest_path=tmp_path / "batch.json",
        wait=wait, config_hash="config", poll_interval=0,
    )


def _enable_cache(monkeypatch, tmp_path, mode="read_write"):
    path = tmp_path / "local-cache.sqlite"
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", mode)
    monkeypatch.setenv("LLM_LOCAL_CACHE_PATH", str(path))
    monkeypatch.setenv("LLM_LOCAL_CACHE_NAMESPACE", "batch-tests")
    return path


def _seed_batch_cache(batch, request, *, content="cached", input_tokens=5, output_tokens=2, latency=1.25):
    params = batch._local_cache_params(request)
    cache, key, request_json, provider, endpoint = batch._direct_client._cache_request(params)
    normalized = {
        "content": content, "model": batch.model, "finish_reason": "stop",
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "visible_output_tokens": output_tokens, "thinking_tokens": 0,
        "provider_cached_input_tokens": 3, "provider_cache_write_tokens": 1,
        "provider_service_tier": "priority", "latency": latency,
    }
    raw = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
    LLMResponseCache("read_write", cache.path, cache.namespace).save(
        key, request_json, provider, batch.model, endpoint, raw, normalized,
        {"original_latency": latency, "accounting": {
            "attempted_calls": 1, "failed_attempts": 0, "retry_count": 0,
            "failure_duration_seconds": 0.0,
            "logical_wall_time_seconds": latency,
        }},
    )
    return key


def test_dispatch_and_capability(tmp_path):
    direct, _ = _direct()
    assert isinstance(_batch(direct, tmp_path), OpenAICompatibleBatchClient)
    router = object.__new__(OpenRouterClient)
    router.model = "openai/gpt-4o"
    router.provider_routing = None
    router.service_tier = None
    router.client = SimpleNamespace(base_url="https://openrouter.ai/api/v1", api_key="fake")
    assert isinstance(_batch(router, tmp_path), OpenRouterBatchClient)
    vertex = object.__new__(GeminiVertexClient)
    vertex.model = "gemini-2.5-flash"
    vertex.project = "project"
    vertex.location = "global"
    vertex.credentials = SimpleNamespace()
    assert isinstance(create_batch_client(
        vertex, gcs_uri="gs://bucket/prefix", manifest_path=tmp_path / "vertex.json",
        wait=True,
    ), VertexBatchClient)
    assert all(is_batch_provider(provider) for provider in ("vertex", "gemini", "openrouter", "openai"))
    assert all(not is_batch_provider(provider) for provider in ("anthropic", "ai_studio", "azure"))


def test_openrouter_saved_request_initializes_manifest_request_index(tmp_path):
    router = object.__new__(OpenRouterClient)
    router.model = "openai/gpt-4o"
    router.provider_routing = None
    router.service_tier = None
    router.client = SimpleNamespace(
        base_url="https://openrouter.ai/api/v1", api_key="fake-test-key",
    )
    request = _request("saved-1", "resume this exact prompt")
    manifest = {
        "version": MANIFEST_VERSION,
        "provider": "openrouter",
        "created_at": "2026-01-01T00:00:00Z",
        "model": router.model,
        "config_hash": "config",
        "run_id": "run-1",
        "jobs": {
            "query-final": {
                "requests": [request.to_manifest_projection()],
            },
        },
    }
    manifest_path = tmp_path / "openrouter-batch.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    client = OpenRouterBatchClient(
        direct_client=router,
        manifest_path=manifest_path,
        wait=True,
        config_hash="config",
        http_client=object(),
    )

    restored = client.get_saved_request("query-final", "saved-1")

    assert restored is not None
    assert restored.request_id == request.request_id
    assert restored.messages == request.messages


@pytest.mark.parametrize("base_url, hint, expected_hint", [
    ("https://api.openai.com/v1", "openrouter", None),
    ("http://bifrost:8080/v1", "openai", "openai"),
])
def test_mocked_two_request_flow_and_provider_routing(tmp_path, monkeypatch, base_url, hint, expected_hint):
    monkeypatch.setenv("OPENAI_BATCH_PROVIDER_HINT", hint)
    get_usage_tracker().reset()
    direct, _ = _direct(base_url)
    files, batches = direct.client.files, direct.client.batches
    usage = {
        "prompt_tokens": 5000,
        "completion_tokens": 500,
        "prompt_tokens_details": {"cached_tokens": 1200},
    }
    files.contents["file-output"] = [
        _row("req-2", "answer-2", usage=usage, service_tier="priority"),
        _row("req-1", "answer-1"),
    ]
    client = _batch(direct, tmp_path)
    responses = client.run_stage("query-final", [_request("req-1", "one"), _request("req-2", "two")])

    assert (responses["req-1"].content, responses["req-2"].content) == ("answer-1", "answer-2")
    assert len(files.uploads) == len(batches.creates) == 1
    assert batches.creates[0]["input_file_id"] == "file-input"
    assert batches.creates[0]["endpoint"] == "/v1/chat/completions"
    assert batches.creates[0]["completion_window"] == "24h"
    assert "model" not in batches.creates[0]
    assert files.uploads[0]["purpose"] == "batch"
    lines = [json.loads(line) for line in files.uploads[0]["file"][1].decode().splitlines()]
    assert [line["custom_id"] for line in lines] == ["req-1", "req-2"]
    assert lines[0]["method"] == "POST"
    assert lines[0]["url"] == "/v1/chat/completions"
    body = lines[0]["body"]
    assert body["model"] == "gpt-5.1"
    assert body["messages"] == _request("req-1", "one").messages
    assert body["temperature"] == 0.0
    assert body["max_completion_tokens"] == 2000
    assert "max_tokens" not in body
    assert body["reasoning_effort"] == "medium"
    assert body["response_format"] == {"type": "json_object"}
    assert body["service_tier"] == "priority"
    assert body["prompt_cache_key"].startswith("mmb:v1:openai:")
    assert "one" not in body["prompt_cache_key"]
    expected_headers = {"extra_headers": {"x-model-provider": expected_hint}} if expected_hint else {}
    assert files.uploads[0].get("extra_headers") == expected_headers.get("extra_headers")
    assert batches.creates[0].get("extra_headers") == expected_headers.get("extra_headers")
    assert batches.retrieves[0][1].get("extra_headers") == expected_headers.get("extra_headers")
    assert files.downloads[0][1].get("extra_headers") == expected_headers.get("extra_headers")
    assert str(direct.client.base_url) == base_url
    stats = get_usage_tracker().get_stats()["total"]
    assert stats["input_tokens"] == 5005
    assert stats["output_tokens"] == 502
    assert stats["provider_cached_input_tokens"] == 1200
    assert stats["provider_cache_hit_count"] == 1
    assert stats["provider_service_tier_counts"] == {"priority": 1}
    manifest = (tmp_path / "batch.json").read_text()
    assert "api_key" not in manifest.lower()
    assert "authorization" not in manifest.lower()
    assert "file-input" in manifest and "batch-1" in manifest
    assert client.compact_terminal_manifest()
    compact = json.loads((tmp_path / "batch.json").read_text())["jobs"]["query-final"]
    assert compact["input_file_id"] == "file-input"
    assert compact["output_file_id"] == "file-output"


def test_openai_batch_partitions_partial_cache_and_writes_valid_response(tmp_path, monkeypatch):
    _enable_cache(monkeypatch, tmp_path)
    get_usage_tracker().reset()
    direct, _ = _direct()
    first, second = _request("cached-1", "one"), _request("miss-2", "two")
    first.response_format = second.response_format = None
    batch = _batch(direct, tmp_path)
    cache_key = _seed_batch_cache(batch, first, input_tokens=5, output_tokens=2)
    direct.client.files.contents["file-output"] = [_row("miss-2", "fresh answer")]

    responses = batch.run_stage("partial", [first, second])

    lines = [json.loads(line) for line in direct.client.files.uploads[0]["file"][1].decode().splitlines()]
    assert [line["custom_id"] for line in lines] == ["miss-2"]
    assert set(responses) == {"cached-1", "miss-2"}
    assert responses["cached-1"].content == "cached"
    assert responses["miss-2"].content == "fresh answer"
    stats = get_usage_tracker().get_stats()["total"]
    assert (stats["call_count"], stats["input_tokens"], stats["output_tokens"], stats["total_tokens"]) == (2, 10, 4, 14)
    assert (stats["local_cache_hit_count"], stats["local_cache_miss_count"]) == (1, 1)
    cache_request = direct._cache_request(batch._local_cache_params(second))
    assert cache_request[0].lookup(cache_request[1])["normalized"]["content"] == "fresh answer"
    assert cache_request[0].lookup(cache_key)["normalized"]["content"] == "cached"


def test_openai_batch_caches_valid_rows_when_other_row_exhausts(tmp_path, monkeypatch):
    _enable_cache(monkeypatch, tmp_path)
    direct, _ = _direct()
    good, bad = _request("good-row", "good"), _request("bad-row", "bad")
    good.response_format = bad.response_format = None
    batch = _batch(direct, tmp_path)

    def failed_stage(stage, requests, **kwargs):
        manifest = batch._load_manifest()
        manifest.setdefault("jobs", {})[stage] = {
            "responses": {
                "good-row": batch._response_projection(BatchChatResponse(
                    "good-row", content='{"accepted": true}', input_tokens=5,
                    output_tokens=2, finish_reason="stop",
                )),
                "bad-row": batch._response_projection(BatchChatResponse(
                    "bad-row", content="", status="failed after retries",
                )),
            },
        }
        batch._save_manifest(manifest)
        raise OpenAICompatibleBatchError("unresolved bad row")

    batch._run_stage_uncached = failed_stage
    with pytest.raises(OpenAICompatibleBatchError, match="unresolved"):
        batch.run_stage(
            "partial-failure", [good, bad], response_validator=json.loads,
        )

    good_cache = direct._cache_request(batch._local_cache_params(good))
    bad_cache = direct._cache_request(batch._local_cache_params(bad))
    assert good_cache[0].lookup(good_cache[1])["normalized"]["content"] == '{"accepted": true}'
    assert bad_cache[0].lookup(bad_cache[1]) is None


def test_openai_realtime_fallback_preserves_finish_reason_and_validator(tmp_path):
    direct, calls = _direct()
    batch = _batch(direct, tmp_path)
    manifest = batch._load_manifest()
    manifest["jobs"]["legacy"] = {"fallback_reason": "previous unsupported route"}
    batch._save_manifest(manifest)
    validator = lambda _content: None

    def chat(_messages, **kwargs):
        calls.append((_messages, kwargs))
        return LLMResponse(content="realtime", finish_reason="stop")

    direct.chat = chat
    request = _request("fallback-row", "hello")
    request.response_format = None
    response = batch.run_stage("legacy", [request], response_validator=validator)["fallback-row"]
    assert response.finish_reason == "stop"
    assert calls[0][1]["_local_cache_validator"] is validator


def test_openai_batch_read_only_and_refresh_modes(tmp_path, monkeypatch):
    cache_path = _enable_cache(monkeypatch, tmp_path, "read_only")
    direct, _ = _direct()
    hit, miss = _request("read-hit", "one"), _request("read-miss", "two")
    hit.response_format = miss.response_format = None
    batch = _batch(direct, tmp_path)
    _seed_batch_cache(batch, hit)
    direct.client.files.contents["file-output"] = [_row("read-miss", "miss answer")]
    response = batch.run_stage("readonly", [hit, miss])
    assert response["read-hit"].content == "cached"
    assert [json.loads(line)["custom_id"] for line in direct.client.files.uploads[0]["file"][1].decode().splitlines()] == ["read-miss"]
    assert sqlite3.connect(cache_path).execute("SELECT count(*) FROM llm_response_cache").fetchone()[0] == 1

    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "refresh")
    direct2, _ = _direct()
    old1, old2 = _request("refresh-1", "one"), _request("refresh-2", "two")
    old1.response_format = old2.response_format = None
    refresh_batch = _batch(direct2, tmp_path / "refresh")
    _seed_batch_cache(refresh_batch, old1, content="old one")
    _seed_batch_cache(refresh_batch, old2, content="old two")
    direct2.client.files.contents["file-output"] = [
        _row("refresh-1", "new one"), _row("refresh-2", "new two"),
    ]
    get_usage_tracker().reset()
    refreshed = refresh_batch.run_stage("refresh", [old1, old2])
    assert len(direct2.client.files.uploads) == 1
    assert {item.content for item in refreshed.values()} == {"new one", "new two"}
    assert get_usage_tracker().get_stats()["total"]["local_cache_miss_count"] == 0
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "read_only")
    for request, expected in ((old1, "new one"), (old2, "new two")):
        cache_request = direct2._cache_request(refresh_batch._local_cache_params(request))
        assert cache_request[0].lookup(cache_request[1])["normalized"]["content"] == expected


def test_openai_batch_pending_resume_keeps_cache_partition_without_sqlite(tmp_path, monkeypatch):
    cache_path = _enable_cache(monkeypatch, tmp_path)
    get_usage_tracker().reset()
    direct, realtime_calls = _direct()
    cached, remote = _request("cached", "one"), _request("remote", "two")
    cached.response_format = remote.response_format = None
    batch = _batch(direct, tmp_path, wait=False)
    direct.client.batches.state = "in_progress"
    _seed_batch_cache(batch, cached)
    direct.client.files.contents["file-output"] = [_row("remote", "remote answer")]
    with pytest.raises(OpenAICompatibleBatchPending):
        batch.run_stage("pending-cache", [cached, remote])
    manifest = json.loads((tmp_path / "batch.json").read_text())
    partition = manifest["local_cache_partitions"]["pending-cache"]
    assert partition["submitted_request_ids"] == ["remote"]
    assert len(direct.client.batches.creates) == 1
    control_call_counts = (
        len(direct.client.files.list_calls), len(direct.client.batches.list_calls),
    )
    assert control_call_counts == (1, 1)

    cache_path.unlink()
    get_usage_tracker().reset()
    direct.client.batches.state = "completed"
    resumed = _batch(direct, tmp_path, wait=True)
    result = resumed.run_stage("pending-cache", [cached, remote])
    assert set(result) == {"cached", "remote"}
    assert result["cached"].content == "cached"
    assert result["remote"].content == "remote answer"
    assert len(direct.client.batches.creates) == 1
    assert (
        len(direct.client.files.list_calls), len(direct.client.batches.list_calls),
    ) == control_call_counts
    assert realtime_calls == []
    stats = get_usage_tracker().get_stats()["total"]
    assert (stats["call_count"], stats["input_tokens"], stats["output_tokens"]) == (2, 10, 4)
    assert (stats["local_cache_hit_count"], stats["local_cache_miss_count"]) == (1, 1)


def test_openai_batch_all_cache_hits_skip_remote_job(tmp_path, monkeypatch):
    _enable_cache(monkeypatch, tmp_path)
    direct, realtime_calls = _direct()
    requests = [_request(f"all-{index}", str(index)) for index in range(2)]
    for request in requests:
        request.response_format = None
    batch = _batch(direct, tmp_path)
    for request in requests:
        _seed_batch_cache(batch, request)
    result = batch.run_stage("all-cached", requests)
    assert set(result) == {request.request_id for request in requests}
    assert direct.client.files.list_calls == []
    assert direct.client.batches.list_calls == []
    assert direct.client.files.uploads == []
    assert direct.client.batches.creates == []
    assert realtime_calls == []


def test_openai_unsupported_deferred_preflight_falls_back_before_acceptance(tmp_path):
    direct, realtime_calls = _direct()

    class UnsupportedFiles(Exception):
        status_code = 404

    direct.client.files.list_error = UnsupportedFiles("Files API unsupported")
    batch = _batch(direct, tmp_path)
    response = batch.run_stage(
        "unsupported-before-submit", [_request("row", "question")],
    )

    assert response["row"].content == "realtime"
    assert len(direct.client.files.list_calls) == 1
    assert direct.client.batches.list_calls == []
    assert direct.client.files.uploads == []
    assert direct.client.batches.creates == []
    assert len(realtime_calls) == 1
    jobs = batch._load_manifest().get("jobs", {})
    assert not jobs.get("unsupported-before-submit", {}).get("job_name")


def test_error_file_rows_keep_failed_custom_ids(tmp_path):
    direct, _ = _direct()
    direct.client.batches.error_file_id = "file-error"
    direct.client.files.contents["file-output"] = [_row("ok", "answer")]
    direct.client.files.contents["file-error"] = [{
        "custom_id": "bad", "response": None,
        "error": {"code": "batch_error", "message": "unsupported model"},
    }]
    client = _batch(direct, tmp_path)
    entry = client._submit("query-final", [_request("ok", "one"), _request("bad", "two")], "run")
    responses = client._collect(entry)
    assert responses["ok"].content == "answer"
    assert "unsupported model" in responses["bad"].status
    assert entry["error_file_id"] == "file-error"
    assert entry["missing_request_ids"] == []


def test_non_200_row_keeps_status_and_error_detail():
    row = {
        "custom_id": "bad",
        "response": {"status_code": 400, "body": {"error": {"message": "invalid request"}}},
        "error": None,
    }
    response = OpenAICompatibleBatchClient._parse_row(row, "bad")
    assert response.status.startswith("HTTP 400:")
    assert "invalid request" in response.status
    assert not response.succeeded


@pytest.mark.parametrize("base_url, override, expected_hint", [
    ("https://api.openai.com/v1", "openai", None),
    ("http://bifrost:8080/v1", "openai", "openai"),
    ("http://localhost:8080/v1", "openai", "openai"),
])
def test_configured_sdk_uses_same_files_and_batch_urls(
    tmp_path, monkeypatch, base_url, override, expected_hint
):
    import httpx
    from openai import OpenAI

    if override is None:
        monkeypatch.delenv("OPENAI_BATCH_PROVIDER_HINT", raising=False)
    else:
        monkeypatch.setenv("OPENAI_BATCH_PROVIDER_HINT", override)
    seen = []

    def handler(request):
        seen.append((request.method, str(request.url), request.headers.get("x-model-provider")))
        path = request.url.path
        if path == "/v1/files" and request.method == "GET":
            return httpx.Response(200, json={"object": "list", "data": []})
        if path == "/v1/batches" and request.method == "GET":
            return httpx.Response(200, json={"object": "list", "data": []})
        if path == "/v1/files" and request.method == "POST":
            return httpx.Response(200, json={
                "id": "file-input", "object": "file", "bytes": 0, "created_at": 0,
                "filename": "batch.jsonl", "purpose": "batch",
            })
        if path == "/v1/batches" and request.method == "POST":
            return httpx.Response(200, json={
                "id": "batch-1", "object": "batch", "status": "validating",
                "endpoint": "/v1/chat/completions", "input_file_id": "file-input",
                "completion_window": "24h", "created_at": 0,
            })
        if path == "/v1/batches/batch-1":
            return httpx.Response(200, json={
                "id": "batch-1", "object": "batch", "status": "completed",
                "endpoint": "/v1/chat/completions", "input_file_id": "file-input",
                "output_file_id": "file-output", "completion_window": "24h", "created_at": 0,
            })
        if path == "/v1/files/file-output/content":
            return httpx.Response(
                200, content=(json.dumps(_row("one", "answer")) + "\n").encode(),
                headers={"content-type": "application/jsonl"},
            )
        raise AssertionError(f"Unexpected SDK request: {request.method} {path}")

    direct, _ = _direct(base_url)
    direct.client = OpenAI(
        api_key="fake-test-key", base_url=base_url,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = _batch(direct, tmp_path).run_stage("query-final", [_request("one", "question")])
    assert result["one"].content == "answer"
    assert seen == [
        ("GET", f"{base_url}/files?limit=1", expected_hint),
        ("GET", f"{base_url}/batches?limit=1", expected_hint),
        ("POST", f"{base_url}/files", expected_hint),
        ("POST", f"{base_url}/batches", expected_hint),
        ("GET", f"{base_url}/batches/batch-1", expected_hint),
        ("GET", f"{base_url}/batches/batch-1", expected_hint),
        ("GET", f"{base_url}/files/file-output/content", expected_hint),
    ]


def test_submit_only_resume_reuses_uploaded_file_and_job(tmp_path):
    direct, _ = _direct()
    direct.client.batches.state = "in_progress"
    client = _batch(direct, tmp_path, wait=False)
    requests = [_request("one", "first")]
    with pytest.raises(OpenAICompatibleBatchPending):
        client.run_stage("query-final", requests)
    assert client.get_saved_requests("query-final")[0].messages == requests[0].messages
    direct.client.batches.state = "completed"
    direct.client.files.contents["file-output"] = [_row("one", "done")]
    resumed = _batch(direct, tmp_path)
    result = resumed.run_stage("query-final", requests)
    assert result["one"].content == "done"
    assert len(direct.client.files.uploads) == 1
    assert len(direct.client.batches.creates) == 1
    assert len(direct.client.batches.retrieves) >= 2


def test_localhost_override_and_unsupported_endpoint_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BATCH_PROVIDER_HINT", "openai")
    direct, calls = _direct("http://localhost:8080/v1")
    client = _batch(direct, tmp_path)
    assert client._control_options == {"extra_headers": {"x-model-provider": "openai"}}

    class UnsupportedEndpoint(Exception):
        status_code = 404

    direct.client.files.create_error = UnsupportedEndpoint("/v1/files is not supported")
    responses = client.run_stage("query-final", [_request("one", "first")])
    assert responses["one"].content == "realtime"
    assert len(calls) == 1
    assert direct.client.batches.creates == []
    assert not (tmp_path / "batch.json").exists()


@pytest.mark.parametrize("base_url", [
    "http://localhost:8080/v1",
    "https://llm-gateway.example/v1",
])
def test_custom_gateway_routing_error_fails_preflight_without_upload(
    tmp_path, monkeypatch, base_url,
):
    monkeypatch.delenv("OPENAI_BATCH_PROVIDER_HINT", raising=False)
    direct, calls = _direct(base_url)
    client = _batch(direct, tmp_path)
    class RoutingRequired(Exception):
        status_code = 400
        body = {"error": {"message": "provider query parameter or x-model-provider header is required"}}

    direct.client.files.list_error = RoutingRequired("provider query parameter or x-model-provider header is required")
    with pytest.raises(OpenAICompatibleBatchError, match="OPENAI_BATCH_PROVIDER_HINT"):
        client.preflight("query")
    assert direct.client.files.uploads == []
    assert direct.client.batches.creates == []
    assert calls == []


@pytest.mark.parametrize("base_url", [
    "http://localhost:8080/v1",
    "https://llm-gateway.example/v1",
])
def test_mocked_http_preflight_detects_provider_routing_requirement(
    tmp_path, monkeypatch, base_url,
):
    import httpx
    from openai import OpenAI

    monkeypatch.delenv("OPENAI_BATCH_PROVIDER_HINT", raising=False)
    seen = []
    def handler(request):
        seen.append((request.method, request.url.path))
        return httpx.Response(400, json={
            "error": {
                "message": "provider query parameter or x-model-provider header is required",
            },
        })

    direct, calls = _direct(base_url)
    direct.client = OpenAI(
        api_key="mock-key",
        base_url=base_url,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(OpenAICompatibleBatchError, match="OPENAI_BATCH_PROVIDER_HINT"):
        _batch(direct, tmp_path).preflight("query")
    assert seen == [("GET", "/v1/files")]
    assert calls == []


def test_direct_openai_preflight_uses_no_provider_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BATCH_PROVIDER_HINT", "openrouter")
    direct, _ = _direct()
    client = _batch(direct, tmp_path)
    assert client._control_options == {}
    client.preflight("query")
    assert direct.client.files.list_calls == [{"limit": 1}]
    assert direct.client.batches.list_calls == [{"limit": 1}]


def test_localhost_openai_hint_is_used_for_both_preflight_controls(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BATCH_PROVIDER_HINT", "openai")
    direct, _ = _direct("http://localhost:8080/v1")
    client = _batch(direct, tmp_path)
    client.preflight("query")
    expected = {"limit": 1, "extra_headers": {"x-model-provider": "openai"}}
    assert direct.client.files.list_calls == [expected]
    assert direct.client.batches.list_calls == [expected]


def test_preflight_classifies_unsupported_auth_and_transient_errors(tmp_path, monkeypatch):
    direct, _ = _direct("http://localhost:8080/v1")
    client = _batch(direct, tmp_path)
    class Failure(Exception):
        def __init__(self, status, message):
            self.status_code = status
            self.body = {"error": {"message": message}}
            super().__init__(message)

    direct.client.files.list_error = Failure(401, "invalid credentials")
    with pytest.raises(OpenAICompatibleBatchError, match="authentication/permission"):
        client.preflight("memorize")
    direct.client.files.list_error = Failure(503, "Batch API not supported while temporarily unavailable")
    with pytest.raises(OpenAICompatibleBatchError, match="transient provider error"):
        client.preflight("memorize")
    direct.client.files.list_error = Failure(501, "not implemented")
    with pytest.raises(OpenAICompatibleBatchUnsupported, match="unsupported"):
        client.preflight("memorize")
    direct.client.files.list_error = None
    direct.client.batches.list_error = Failure(400, "FileList not supported")
    with pytest.raises(OpenAICompatibleBatchUnsupported, match="unsupported"):
        client.preflight("judge")
    assert direct.client.files.uploads == [] and direct.client.batches.creates == []


def test_bifrost_openrouter_batchlist_unsupported_fails_preflight(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BATCH_PROVIDER_HINT", "openrouter")
    direct, calls = _direct("http://localhost:8080/v1")

    class UnsupportedProvider(Exception):
        status_code = 400
        body = {"error": {"message": "BatchList not supported by provider openrouter"}}

    direct.client.batches.list_error = UnsupportedProvider("BatchList not supported")
    with pytest.raises(OpenAICompatibleBatchUnsupported, match="hint 'openrouter'"):
        _batch(direct, tmp_path).preflight("query")
    assert direct.client.files.list_calls
    assert direct.client.batches.list_calls[0]["extra_headers"] == {
        "x-model-provider": "openrouter"
    }
    assert direct.client.files.uploads == []
    assert direct.client.batches.creates == []
    assert calls == []


def test_evaluator_startup_does_not_contact_openai_or_openrouter(tmp_path, monkeypatch):
    import utils.llm_client as llm_client_module
    import utils.batch_client as batch_client_module

    method = MethodConfig.from_dict({
        "method_name": "memfolio", "method_type": "baseline",
        "query_model": {"provider": "openrouter", "name": "openai/model-A", "batch": True},
        "judge_model": {"provider": "openrouter", "name": "openai/model-B", "batch": True},
    })
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.method_config = method
    evaluator.dataset_config = DatasetConfig(
        dataset_name="locomo",
        raw_config={"evaluation": {"locomo_protocol": "official_shared_reader"}},
    )
    evaluator.output_dir = tmp_path
    evaluator.batch_wait = True
    evaluator.batch_gcs_uri = None
    evaluator.batch_api = True
    evaluator.resolved_judge_model = resolve_judge_model_config(method, APIConfig())
    evaluator._log = lambda *_args, **_kwargs: None

    def unexpected_provider_call(*_args, **_kwargs):
        raise AssertionError("OpenAI/OpenRouter capability checks belong after cache partitioning")

    monkeypatch.setattr(llm_client_module, "create_llm_client", unexpected_provider_call)
    monkeypatch.setattr(batch_client_module, "create_batch_client", unexpected_provider_call)
    evaluator._validate_batch_eligibility()


def _locomo_batch_evaluator(
    tmp_path, monkeypatch, *, method_name="memfolio", execution_stage="query",
    retrieval_only=False, query_provider="openrouter", query_batch=True,
    judge_provider="openrouter", judge_batch=True, build_provider="openai",
    build_batch=False, retrieval_config=None, batch_gcs_uri=None,
):
    monkeypatch.delenv("GOOGLE_BATCH_GCS_URI", raising=False)
    method_type = "agentic_memory" if method_name in {"memfolio", "memfolio"} else "baseline"
    method = MethodConfig.from_dict({
        "method_name": method_name,
        "method_type": method_type,
        "query_model": {"provider": query_provider, "name": "query-model", "batch": query_batch},
        "memorize_model": {"provider": build_provider, "name": "build-model", "batch": build_batch},
        "judge_model": {"provider": judge_provider, "name": "judge-model", "batch": judge_batch},
        "retrieval_config": retrieval_config or {},
    })
    dataset = DatasetConfig(
        dataset_name="locomo",
        raw_config={"evaluation": {"locomo_protocol": "official_shared_reader"}},
    )
    return Evaluator(
        method, dataset, output_dir=tmp_path, execution_stage=execution_stage,
        retrieval_only=retrieval_only, batch_api=True,
        batch_gcs_uri=batch_gcs_uri, verbose=False,
    )


def test_locomo_memory_only_ignores_vertex_reader_and_judge_batch(tmp_path, monkeypatch):
    evaluator = _locomo_batch_evaluator(
        tmp_path, monkeypatch, execution_stage="memory", query_provider="vertex",
        judge_provider="vertex",
    )
    assert evaluator.batch_api is False
    with pytest.raises(ValueError, match="all applicable model blocks"):
        evaluator._validate_batch_eligibility()


@pytest.mark.parametrize(
    ("execution_stage", "query_batch", "judge_batch"),
    [("query", True, False), ("query", False, True), ("all", True, True)],
)
def test_scored_locomo_reader_and_judge_batch_roles_remain_independent(
    tmp_path, monkeypatch, execution_stage, query_batch, judge_batch,
):
    evaluator = _locomo_batch_evaluator(
        tmp_path, monkeypatch, execution_stage=execution_stage,
        query_batch=query_batch, judge_batch=judge_batch,
    )
    assert evaluator.batch_api is True
    evaluator._validate_batch_eligibility()


def test_locomo_retrieval_only_disables_reader_and_judge_batch(tmp_path, monkeypatch):
    evaluator = _locomo_batch_evaluator(
        tmp_path, monkeypatch, retrieval_only=True, query_provider="openrouter",
        query_batch=True, judge_provider="vertex", judge_batch=True,
    )
    assert evaluator.batch_api is False
    with pytest.raises(ValueError, match="all applicable model blocks"):
        evaluator._validate_batch_eligibility()


@pytest.mark.parametrize(
    ("method_name", "retrieval_config"),
    [
        ("memfolio", {"planner_mode": "query_compiler"}),
    ],
)
def test_locomo_retrieval_only_keeps_native_query_preparation_batch(
    tmp_path, monkeypatch, method_name, retrieval_config,
):
    evaluator = _locomo_batch_evaluator(
        tmp_path, monkeypatch, method_name=method_name, retrieval_only=True,
        query_provider="openrouter", query_batch=True,
        judge_provider="vertex", judge_batch=True,
        retrieval_config=retrieval_config,
    )
    assert evaluator.batch_api is True
    evaluator._validate_batch_eligibility()


@pytest.mark.parametrize(
    ("method_name", "retrieval_config"),
    [
        ("memfolio", {"planner_mode": "query_compiler"}),
    ],
)
def test_locomo_retrieval_only_vertex_query_preparation_requires_gcs(
    tmp_path, monkeypatch, method_name, retrieval_config,
):
    evaluator = _locomo_batch_evaluator(
        tmp_path, monkeypatch, method_name=method_name, retrieval_only=True,
        query_provider="vertex", query_batch=True,
        judge_provider="vertex", judge_batch=True,
        retrieval_config=retrieval_config,
    )
    assert evaluator.batch_api is True
    with pytest.raises(ValueError, match="requires --batch-gcs-uri"):
        evaluator._validate_batch_eligibility()


@pytest.mark.parametrize("vertex_role", ["reader", "judge"])
def test_scored_locomo_vertex_reader_or_judge_requires_gcs(tmp_path, monkeypatch, vertex_role):
    evaluator = _locomo_batch_evaluator(
        tmp_path, monkeypatch,
        query_provider="vertex" if vertex_role == "reader" else "openrouter",
        judge_provider="vertex" if vertex_role == "judge" else "openrouter",
        query_batch=True, judge_batch=True,
    )
    assert evaluator.batch_api is True
    with pytest.raises(ValueError, match="requires --batch-gcs-uri"):
        evaluator._validate_batch_eligibility()


def test_bifrost_provider_hint_changes_pending_job_identity(tmp_path, monkeypatch):
    direct, _ = _direct("http://bifrost:8080/v1")
    monkeypatch.setenv("OPENAI_BATCH_PROVIDER_HINT", "openai")
    openai_hash = _batch(direct, tmp_path).config_hash
    monkeypatch.setenv("OPENAI_BATCH_PROVIDER_HINT", "openrouter")
    assert _batch(direct, tmp_path).config_hash != openai_hash


@pytest.mark.parametrize("message", [
    "OpenRouter provider does not support Batch",
    "unsupported operation",
])
def test_bifrost_openrouter_unsupported_keeps_realtime_route(tmp_path, monkeypatch, message):
    monkeypatch.setenv("OPENAI_BATCH_PROVIDER_HINT", "openrouter")
    direct, calls = _direct("http://bifrost:8080/v1")

    class UnsupportedProvider(Exception):
        status_code = 400

    direct.client.batches.create_error = UnsupportedProvider(message)
    client = _batch(direct, tmp_path)
    assert client.run_stage("query-final", [_request("one", "first")])["one"].content == "realtime"
    assert direct.client.files.uploads[0]["extra_headers"] == {
        "x-model-provider": "openrouter"
    }
    assert direct.client.batches.creates[0]["extra_headers"] == {
        "x-model-provider": "openrouter"
    }
    assert len(calls) == 1 and "extra_headers" not in calls[0][1]
    assert direct.client.base_url == "http://bifrost:8080/v1"
    assert all(
        call["extra_headers"]["x-model-provider"] == "openrouter"
        for call in direct.client.batches.creates
    )


@pytest.mark.parametrize("base_url, override, expected", [
    ("https://api.openai.com/v1", None, True),
    ("http://bifrost:8080/v1", None, True),
    ("http://custom-gateway:8080/v1", None, False),
    ("http://custom-gateway:8080/v1", "1", True),
    ("https://api.openai.com/v1", "0", False),
    ("http://bifrost:8080/v1", "0", False),
])
def test_prompt_cache_key_matches_realtime_capability(
    tmp_path, monkeypatch, base_url, override, expected
):
    if override is None:
        monkeypatch.delenv("LLM_PROMPT_CACHE_KEY_ENABLED", raising=False)
    else:
        monkeypatch.setenv("LLM_PROMPT_CACHE_KEY_ENABLED", override)
    direct, _ = _direct(base_url)
    body = _batch(direct, tmp_path)._request_body(_request("one", "question"))
    assert ("prompt_cache_key" in body) is expected
    assert direct._supports_prompt_cache_key() is expected


def test_unsupported_batch_creation_resumes_as_realtime(tmp_path):
    direct, calls = _direct("http://custom-gateway:8080/v1")

    class UnsupportedEndpoint(Exception):
        status_code = 404

    direct.client.batches.create_error = UnsupportedEndpoint("/v1/batches not found")
    requests = [_request("one", "first")]
    first = _batch(direct, tmp_path).run_stage("query-final", requests)
    assert first["one"].content == "realtime"
    assert len(direct.client.files.uploads) == 1
    assert len(direct.client.batches.creates) == 1
    manifest = json.loads((tmp_path / "batch.json").read_text())
    assert "unsupported" in manifest["jobs"]["query-final"]["fallback_reason"].lower()

    second = _batch(direct, tmp_path).run_stage("query-final", requests)
    assert second["one"].content == "realtime"
    assert len(calls) == 2
    assert len(direct.client.files.uploads) == 1
    assert len(direct.client.batches.creates) == 1


def test_openrouter_model_without_batch_endpoint_falls_back_and_persists_reason(tmp_path):
    from utils.openrouter_batch import OpenRouterBatchClient

    direct, calls = _direct("https://openrouter.ai/api/v1", model="openai/gpt-4o-mini")
    direct.service_tier = None
    direct.provider_routing = None
    direct.client.api_key = "fake"

    class Response:
        status_code = 400
        text = ""

        @staticmethod
        def json():
            return {"error": {
                "code": 400,
                "message": "Model 'openai/gpt-4o-mini' does not have a :batch endpoint.",
            }}

    class HTTPClient:
        @staticmethod
        def request(*args, **kwargs):
            return Response()

    client = OpenRouterBatchClient(
        direct_client=direct,
        manifest_path=tmp_path / "openrouter-batch.json",
        wait=True,
        config_hash="config",
        http_client=HTTPClient(),
    )
    # Model discovery may claim the route is eligible while the submit endpoint
    # rejects this specific model. Exercise that definitive submit-time response.
    client._check_support = lambda: (True, "eligible upstream")

    result = client.run_stage("judge", [_request("judge-1", "judge this")])

    assert result["judge-1"].content == "realtime"
    assert len(calls) == 1
    manifest = json.loads((tmp_path / "openrouter-batch.json").read_text())
    assert "does not have a :batch endpoint" in manifest["jobs"]["judge"]["fallback_reason"]


def test_auth_error_stays_visible_and_nonstandard_think_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BATCH_PROVIDER_HINT", "openai")
    direct, calls = _direct("http://bifrost:8080/v1")
    client = _batch(direct, tmp_path)

    class Denied(Exception):
        status_code = 403

    direct.client.files.create_error = Denied("not authorized")
    with pytest.raises(Denied):
        client.run_stage("query-final", [_request("one", "first")])
    assert calls == []
    direct.think = False
    direct.client.files.create_error = None
    result = client.run_stage("query-final", [_request("one", "first")])
    assert result["one"].content == "realtime"
    assert len(direct.client.files.uploads) == 1


@pytest.mark.parametrize("field, value", [
    ("think", False),
    ("nim_thinking_enabled", True),
    ("nim_reasoning_budget", 4096),
])
def test_header_dependent_request_options_use_realtime(tmp_path, field, value):
    direct, calls = _direct("http://bifrost:8080/v1")
    setattr(direct, field, value)
    response = _batch(direct, tmp_path).run_stage("query-final", [_request("one", "question")])
    assert response["one"].content == "realtime"
    assert len(calls) == 1
    assert direct.client.files.uploads == []


def test_polling_tracks_validating_running_finalizing_and_completion(tmp_path, monkeypatch):
    import utils.openrouter_batch as openrouter_batch

    monkeypatch.setattr(openrouter_batch.time, "sleep", lambda _: None)
    direct, _ = _direct()
    direct.client.files.contents["file-output"] = [_row("one", "answer")]
    states = iter(["validating", "in_progress", "finalizing", "completed", "completed"])
    original = direct.client.batches.retrieve

    def retrieve(batch_id, **kwargs):
        direct.client.batches.state = next(states)
        return original(batch_id, **kwargs)

    direct.client.batches.retrieve = retrieve
    client = _batch(direct, tmp_path)
    result = client.run_stage("query-final", [_request("one", "question")])
    job = json.loads((tmp_path / "batch.json").read_text())["jobs"]["query-final"]
    assert result["one"].content == "answer"
    assert job["state"] == "completed"
    assert job["running_at"]
    assert job["completed_at"]


def test_openai_judge_and_rejudge_use_shared_dispatch(tmp_path, monkeypatch):
    direct, _ = _direct()
    method = MethodConfig.from_dict({
        "method_name": "memfolio", "method_type": "baseline",
        "query_model": {"provider": "anthropic", "name": "claude"},
        "judge_model": {"provider": "openai", "name": "gpt-5.1"},
    })
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.method_config = method
    evaluator.dataset_config = DatasetConfig(dataset_name="medmemorybench")
    evaluator.batch_gcs_uri = None
    evaluator.resolved_judge_model = resolve_judge_model_config(method, APIConfig())
    evaluator.batch_wait = True
    evaluator._validate_batch_eligibility()

    med = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    med._judge_batch_client = None
    med.batch_gcs_uri = None
    med.batch_wait = True
    med.output_dir = tmp_path
    med._judge_batch_config_hash = lambda: "judge-config"
    med._log = lambda *_args, **_kwargs: None
    assert isinstance(med._get_judge_batch_client(direct), OpenAICompatibleBatchClient)
    # Rejudge imports the same factory; its OpenAI judge follows identical dispatch.
    assert rejudge.create_batch_client is create_batch_client
    assert isinstance(rejudge.create_batch_client(
        direct, gcs_uri=None, manifest_path=tmp_path / "rejudge.json", wait=True,
    ), OpenAICompatibleBatchClient)


def test_memfolio_final_answer_batches_after_one_retrieval(tmp_path):
    direct, calls = _direct()

    class MemoryLLM:
        def chat(self, messages, **kwargs):
            return SimpleNamespace(content=json.dumps({
                "episode_summary": "Patient takes a medicine",
                "claims": [{"subject": "Patient", "predicate": "dose", "value": "500 mg",
                            "source_turn_ids": ["t1"]}],
            }))

    class Embedder:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    agent = MemFolioAgent(
        llm_client=direct, memory_llm_client=MemoryLLM(),
        embedding_client=Embedder(), enable_state_compilation=False,
    )
    agent.set_context_id("patient")
    agent.memorize("conversation", memory_items=[{
        "source_session_id": "session-1", "source_turn_id": "t1",
        "speaker": "Patient", "content": "My dose is 500 mg.",
    }])
    retrievals = []
    original = agent._initial_query_context

    def counted_retrieval(*args, **kwargs):
        retrievals.append(1)
        return original(*args, **kwargs)

    agent._initial_query_context = counted_retrieval
    prepared = agent.prepare_batch_query("What is the dose?")
    direct.client.files.contents["file-output"] = [_row("answer-1", "500 mg")]
    request = BatchChatRequest(
        request_id="answer-1", messages=prepared["messages"],
        temperature=0.0, max_tokens=2000,
    )
    response = _batch(direct, tmp_path).run_stage("query-final", [request])["answer-1"]
    finalized = agent.finalize_batch_query(prepared, response.content)
    uploaded = json.loads(direct.client.files.uploads[0]["file"][1].decode())
    assert retrievals == [1]
    assert uploaded["body"]["messages"] == prepared["messages"]
    assert finalized.output == "500 mg"
    assert finalized.retrieved_memories == prepared["retrieved_memories"]
    assert calls == []  # Memory build and final answer never used the realtime query client.
