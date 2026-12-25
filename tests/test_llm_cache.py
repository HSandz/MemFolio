"""Exact local replay and provider prompt-cache accounting without API calls."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.result import _usage_for_phases
from methods.memfolio_agent import MemFolioAgent
from methods.memfolio.compiler import StateCompiler
from methods.memfolio.schemas import Claim
from utils.json_artifacts import atomic_dump_json
from utils.llm_cache import LLMResponseCache, endpoint_identity, semantic_request
from utils.llm_client import (
    ContentFilterLLMResponseError, EmptyLLMResponseError, LLMResponse,
    OpenAIClient, OpenRouterClient,
    TokenUsage, TruncatedLLMResponseError, diff_usage_stats,
    extract_provider_cache_token_counts, extract_usage_token_counts,
    get_usage_tracker, merge_usage_stats,
)
from utils.openrouter_batch import OpenRouterBatchClient
from utils.vertex_batch import BatchChatRequest, BatchChatResponse
from scripts.reorder_json_artifacts import _usage_for_phases as reordered_usage_for_phases


class FakeProviderResponse:
    def __init__(self, content="answer", finish_reason="stop", model="gpt-5.1"):
        self.content = content
        self.model = model
        self.choices = [SimpleNamespace(
            message=SimpleNamespace(content=content, refusal=None),
            finish_reason=finish_reason,
        )]
        self.usage = SimpleNamespace(
            prompt_tokens=5000, completion_tokens=500,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1200, cache_write_tokens=30),
        )

    def model_dump(self, mode="json"):
        return {
            "model": self.model,
            "choices": [{"message": {"content": self.content}, "finish_reason": self.choices[0].finish_reason}],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 500,
                      "prompt_tokens_details": {"cached_tokens": 1200, "cache_write_tokens": 30}},
        }


class FakeCompletions:
    def __init__(self):
        self.calls = []
        self.next_content = "answer"
        self.next_finish_reason = "stop"

    def create(self, **params):
        self.calls.append(params)
        return FakeProviderResponse(self.next_content, self.next_finish_reason)


def fake_client(*, model="gpt-5.1", base_url="https://api.openai.com/v1", router=False):
    client = object.__new__(OpenRouterClient if router else OpenAIClient)
    client.model, client.temperature, client.max_tokens = model, 0.0, 100
    client.reasoning_effort = client.think = None
    if router:
        client.provider_routing = client.service_tier = None
    completions = FakeCompletions()
    client.client = SimpleNamespace(
        base_url=base_url, api_key="TOP-SECRET-KEY",
        chat=SimpleNamespace(completions=completions),
    )
    return client, completions


@pytest.fixture
def cache_env(monkeypatch, tmp_path):
    path = tmp_path / "private" / "cache.sqlite"
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "read_write")
    monkeypatch.setenv("LLM_LOCAL_CACHE_PATH", str(path))
    monkeypatch.setenv("LLM_LOCAL_CACHE_NAMESPACE", "test")
    monkeypatch.delenv("LLM_PROMPT_CACHE_KEY_ENABLED", raising=False)
    get_usage_tracker().reset()
    return path


def test_local_replay_usage_and_sqlite_record(cache_env):
    client, provider = fake_client()
    messages = [{"role": "system", "content": "Clinical task"}, {"role": "user", "content": "Patient A"}]
    tracker = get_usage_tracker()
    with tracker.phase("memorize"), tracker.capture() as captured, tracker.scope("memfolio.extract"):
        first = client.chat(messages)
        second = client.chat(messages)
    assert first.content == second.content == "answer"
    assert not first.local_cache_hit and second.local_cache_hit
    assert len(provider.calls) == 1
    assert (second.input_tokens, second.output_tokens, second.provider_cached_input_tokens) == (5000, 500, 1200)
    assert second.latency == first.latency
    assert captured.local_cache_hit_count == 1
    assert captured.local_cache_saved_input_tokens == 5000
    usage = tracker.get_stats()
    for stats in (usage["total"], usage["memorize_phase"], usage["operations"]["memorize"]["memfolio.extract"]):
        assert stats["call_count"] == stats["attempted_calls"] == 2
        assert stats["input_tokens"] == 10000 and stats["output_tokens"] == 1000
        assert stats["total_tokens"] == 11000
        assert stats["total_latency"] == pytest.approx(2 * first.latency, abs=0.001)
        assert stats["provider_cached_input_tokens"] == 2400
        assert stats["provider_cache_write_tokens"] == 60
        assert stats["provider_cache_hit_count"] == 2
        assert stats["local_cache_hit_count"] == stats["local_cache_miss_count"] == 1
        assert stats["local_cache_saved_input_tokens"] == 5000
        assert stats["local_cache_saved_output_tokens"] == 500
        assert stats["logical_call_count"] == 2
    with sqlite3.connect(cache_env) as connection:
        row = connection.execute("SELECT cache_key, namespace, created_at, provider, model, endpoint_identity, request_json, response_json, normalized_response_json, metadata_json FROM llm_response_cache").fetchone()
    assert len(row[0]) == 64 and row[1] == "test" and row[2]
    assert row[3:5] == ("openai", "gpt-5.1")
    assert row[5].startswith("https://api.openai.com/")
    request, raw, normalized, metadata = map(json.loads, row[6:])
    assert request["messages"] == messages
    assert "prompt_cache_key" not in request
    assert raw["choices"][0]["message"]["content"] == "answer"
    assert normalized["input_tokens"] == 5000
    assert metadata["operation"] == "memfolio.extract"
    assert metadata["phase"] == "memorize"
    assert "TOP-SECRET-KEY" not in "".join(row)
    assert "authorization" not in "".join(row).lower()


def test_local_admission_validator_bypasses_stale_and_rejected_responses(cache_env):
    client, provider = fake_client()
    messages = [{"role": "user", "content": "validator request"}]
    provider.next_content = "bad"
    client.chat(messages)  # Simulate a record written before operation validation existed.
    provider.next_content = "also bad"
    accepted = lambda content: content == "good"
    with get_usage_tracker().capture() as usage:
        rejected = client.chat(messages, _local_cache_validator=accepted)
    assert rejected.content == "also bad" and not rejected.local_cache_hit
    assert usage.local_cache_hit_count == 0 and usage.local_cache_miss_count == 1
    assert usage.local_cache_saved_input_tokens == usage.local_cache_saved_output_tokens == 0
    provider.next_content = "good"
    fresh = client.chat(messages, _local_cache_validator=accepted)
    replay = client.chat(messages, _local_cache_validator=accepted)
    assert fresh.content == replay.content == "good" and replay.local_cache_hit
    assert len(provider.calls) == 3
    assert all("_local_cache_validator" not in call for call in provider.calls)
    with sqlite3.connect(cache_env) as connection:
        requests = [row[0] for row in connection.execute("SELECT request_json FROM llm_response_cache")]
    assert len(requests) == 1 and all("_local_cache_validator" not in request for request in requests)


@pytest.mark.parametrize(("preference", "env_mode", "effective"), [
    (None, "off", "off"), (None, "read_write", "read_write"),
    (None, "read_only", "read_only"),
    (False, "read_write", "off"), (True, "off", "read_write"),
    (True, "unset", "read_write"),
    (True, "read_only", "read_only"), (True, "refresh", "refresh"),
    ("off", "read_write", "off"), ("read_write", "off", "read_write"),
    ("read_only", "refresh", "read_only"), ("refresh", "read_only", "refresh"),
])
def test_per_client_cache_precedence(cache_env, monkeypatch, preference, env_mode, effective):
    if env_mode == "unset":
        monkeypatch.delenv("LLM_LOCAL_CACHE_MODE")
    else:
        monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", env_mode)
    client, provider = fake_client()
    client.local_cache = preference
    messages = [{"role": "user", "content": "precedence"}]
    first = client.chat(messages)
    second = client.chat(messages)
    assert len(provider.calls) == (1 if effective == "read_write" else 2)
    assert second.local_cache_hit == (effective == "read_write")
    assert first.provider_cached_input_tokens == 1200
    assert all("prompt_cache_key" in call for call in provider.calls)
    if effective == "off":
        assert not cache_env.exists()


def test_explicit_mode_does_not_require_valid_environment_mode(cache_env, monkeypatch):
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "not-a-cache-mode")
    client, provider = fake_client()
    client.local_cache = "read_write"
    messages = [{"role": "user", "content": "explicit wins"}]
    client.chat(messages)
    assert client.chat(messages).local_cache_hit
    assert len(provider.calls) == 1


def test_read_only_and_refresh_cache_behavior(cache_env, monkeypatch):
    messages = [{"role": "user", "content": "mode behavior"}]
    client, provider = fake_client()
    client.local_cache = "read_write"
    client.chat(messages)

    client.local_cache = "read_only"
    assert client.chat(messages).local_cache_hit
    new_messages = [{"role": "user", "content": "read only miss"}]
    client.chat(new_messages)
    client.chat(new_messages)
    assert len(provider.calls) == 3

    client.local_cache = "refresh"
    provider.next_content = "refreshed"
    with get_usage_tracker().capture() as usage:
        assert client.chat(messages).content == "refreshed"
    assert usage.local_cache_miss_count == 0
    client.local_cache = "read_only"
    assert client.chat(messages).content == "refreshed"
    assert not client.chat(new_messages).local_cache_hit
    assert len(provider.calls) == 5


def test_memfolio_extraction_admits_only_accepted_outputs(cache_env, monkeypatch):
    client, provider = fake_client()
    agent = MemFolioAgent(llm_client=client, memory_llm_client=client,
                            embedding_client=SimpleNamespace(embed_documents=lambda texts: [[1.0] for _ in texts],
                                                             embed_query=lambda text: [1.0]),
                            enable_state_compilation=False)
    session = MemFolioAgent._normalize_source_sessions("facts", [
        {"role": "user", "content": "I use vim.", "source_turn_id": "t1"}], {})[0]
    valid = json.dumps({"episode_summary": "facts", "claims": [{
        "subject": "User", "predicate": "uses", "value": "vim", "source_turn_ids": ["t1"]}]})
    provider.next_content = valid
    assert agent._extract(session)["claims"]
    calls = len(provider.calls)
    assert agent._extract(session)["claims"]
    assert len(provider.calls) == calls

    # A different request starts with valid JSON whose claim subset needs repair.
    session["timestamp"] = "later"
    provider.next_content = json.dumps({"episode_summary": "facts", "claims": [
        {"subject": "User", "predicate": "uses", "value": "vim", "source_turn_ids": ["t1"]},
        {"subject": "User", "predicate": "likes", "value": "tea", "source_turn_ids": ["unknown"]}]})
    before = len(provider.calls)
    agent._extract(session)
    assert len(provider.calls) > before + 1  # invalid subset caused a repair request
    with sqlite3.connect(cache_env) as connection:
        stored = [json.loads(row[0])["content"] for row in connection.execute("SELECT normalized_response_json FROM llm_response_cache")]
    assert provider.next_content not in stored

    session["timestamp"] = "missing structure"
    provider.next_content = '{"episode_summary":"facts"}'
    before = len(provider.calls)
    agent._extract(session)
    assert len(provider.calls) > before + 1
    with sqlite3.connect(cache_env) as connection:
        stored = [json.loads(row[0])["content"] for row in connection.execute("SELECT normalized_response_json FROM llm_response_cache")]
    assert provider.next_content not in stored

    # Emulate an old cache row written before MemFolio admission existed.
    session["timestamp"] = "stale row"
    provider.next_content = valid
    agent._extract(session)
    params = provider.calls[-1]
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "refresh")
    provider.next_content = '{"episode_summary":"facts"}'
    client.chat(params["messages"], temperature=0.0, max_tokens=agent.extraction_max_tokens,
                response_format={"type": "json_object"})
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "read_write")
    provider.next_content = valid
    before = len(provider.calls)
    agent._extract(session)
    assert len(provider.calls) == before + 1


def test_memfolio_classifier_repair_admission(cache_env):
    client, provider = fake_client()
    compiler = StateCompiler(SimpleNamespace(episodes={}), None, client)
    claim = Claim("c1", "User", "primary_user", "uses", "vim")
    valid = json.dumps({"matched_claim_id": None, "operation": "NEW",
                        "same_state_dimension": False, "same_episode_relation": "none",
                        "state_value_relation": "uncertain", "confidence": 1.0, "rationale": "new"})
    provider.next_content = valid
    compiler._classify(claim, [])
    calls = len(provider.calls)
    compiler._classify(claim, [])
    assert len(provider.calls) == calls

    provider.next_content = '{"operation":"NEW"}'
    other = Claim("c2", "User", "primary_user", "likes", "tea")
    before = len(provider.calls)
    compiler._classify(other, [])
    assert len(provider.calls) > before + 1
    with sqlite3.connect(cache_env) as connection:
        stored = [json.loads(row[0])["content"] for row in connection.execute("SELECT normalized_response_json FROM llm_response_cache")]
    assert '{"operation":"NEW"}' not in stored

    repaired_claim = Claim("c3", "User", "primary_user", "owns", "bike")
    create = provider.create
    outputs = iter(['{"operation":"NEW"}', valid])
    def repair_then_valid(**params):
        provider.next_content = next(outputs)
        return create(**params)
    provider.create = repair_then_valid
    compiler._classify(repaired_claim, [])
    provider.create = create
    with sqlite3.connect(cache_env) as connection:
        stored = [json.loads(row[0])["content"] for row in connection.execute("SELECT normalized_response_json FROM llm_response_cache")]
    assert valid in stored and '{"operation":"NEW"}' not in stored
    provider.next_content = '{"operation":"NEW"}'
    before = len(provider.calls)
    compiler._classify(repaired_claim, [])
    assert len(provider.calls) == before + 1  # classifier misses; validated repair replays


def test_service_tier_changes_cache_identity_and_records_actual_tier(cache_env):
    client, provider = fake_client()
    original_create = provider.create

    def served(**params):
        response = original_create(**params)
        response.service_tier = "priority"
        return response

    provider.create = served
    messages = [{"role": "user", "content": "same request"}]
    default = client.chat(messages, service_tier="default", prompt_cache_key="one")
    fast = client.chat(messages, service_tier="fast", prompt_cache_key="two")
    replay = client.chat(messages, service_tier="fast", prompt_cache_key="three")
    assert (default.provider_service_tier, fast.provider_service_tier) == ("priority", "priority")
    assert replay.local_cache_hit and replay.provider_service_tier == "priority"
    assert [call["service_tier"] for call in provider.calls] == ["default", "fast"]
    totals = get_usage_tracker().get_stats()["total"]
    assert totals["provider_service_tier_counts"] == {"priority": 3}
    assert totals["call_count"] == 3
    with sqlite3.connect(cache_env) as connection:
        rows = connection.execute("SELECT request_json, normalized_response_json, metadata_json FROM llm_response_cache").fetchall()
    assert len(rows) == 2
    for request, normalized, metadata in rows:
        assert json.loads(request)["service_tier"] in {"default", "fast"}
        assert json.loads(normalized)["provider_service_tier"] == "priority"
        assert json.loads(metadata)["original_provider_service_tier"] == "priority"
    assert TokenUsage.from_dict({}).provider_service_tier_counts == {}


def test_service_tier_usage_merges_and_subtracts():
    first = TokenUsage()
    first.add(1, 1, 0.0, provider_service_tier="flex")
    second = TokenUsage()
    second.add(1, 1, 0.0, provider_service_tier="priority")
    total = TokenUsage.from_dict(first.to_dict())
    total.merge(second)
    assert total.provider_service_tier_counts == {"flex": 1, "priority": 1}
    assert total.subtract(first).provider_service_tier_counts == {"priority": 1}
    before = {"judge_phase": first.to_dict()}
    after = {"judge_phase": total.to_dict()}
    assert diff_usage_stats(after, before)["total"]["provider_service_tier_counts"] == {"priority": 1}
    assert merge_usage_stats(before, {"judge_phase": second.to_dict()})["total"]["provider_service_tier_counts"] == {
        "flex": 1, "priority": 1,
    }


@pytest.mark.parametrize("variant", [
    {"messages": [{"role": "system", "content": "changed"}, {"role": "user", "content": "a"}]},
    {"messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "b"}]},
    {"model": "gpt-5.2"}, {"temperature": 0.5}, {"max_tokens": 101},
    {"response_format": {"type": "json_object"}}, {"reasoning_effort": "high"},
    {"tools": [{"type": "function", "function": {"name": "lookup"}}]},
    {"tool_choice": "none"}, {"extra_body": {"reasoning": {"effort": "high"}}},
])
def test_semantic_changes_miss(cache_env, variant):
    client, provider = fake_client()
    base_messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "a"}]
    client.chat(base_messages)
    messages = variant.get("messages", base_messages)
    if "model" in variant:
        client.model = variant["model"]
    kwargs = {key: value for key, value in variant.items() if key not in {"messages", "model"}}
    client.chat(messages, **kwargs)
    assert len(provider.calls) == 2


def test_canonical_key_preserves_whitespace_and_namespace():
    params = {"model": "m", "messages": [{"role": "user", "content": " A "}],
              "response_format": {"type": "json_schema", "schema": {"b": 2, "a": 1}},
              "prompt_cache_key": "hint-1"}
    key, payload = semantic_request("one", "openai", "https://api.openai.com/v1", params)
    equivalent = {"response_format": {"schema": {"a": 1, "b": 2}, "type": "json_schema"},
                  "messages": params["messages"], "model": "m", "prompt_cache_key": "hint-2"}
    assert semantic_request("one", "openai", "https://api.openai.com/v1", equivalent)[0] == key
    assert " A " in payload
    assert semantic_request("one", "openai", "https://api.openai.com/v1", {**params, "messages": [{"role": "user", "content": "A"}]})[0] != key
    assert semantic_request("two", "openai", "https://api.openai.com/v1", params)[0] != key
    with pytest.raises(TypeError):
        semantic_request("one", "openai", "https://api.openai.com/v1", {**params, "seed": object()})
    with pytest.raises(ValueError):
        semantic_request("one", "openai", "https://api.openai.com/v1", {**params, "extra_headers": {"Authorization": "secret"}})
    url = "https://user:password@gateway.example/private/token/path?api_key=secret"
    endpoint = endpoint_identity(url)
    assert endpoint == endpoint_identity(url)
    assert all(secret not in endpoint for secret in ("user", "password", "token/path", "api_key", "secret"))
    assert endpoint != endpoint_identity("https://gateway.example/other/path")


def test_secret_endpoint_parts_are_not_persisted(cache_env):
    url = "https://user:password@gateway.example/private/token/path?api_key=secret"
    client, provider = fake_client(base_url=url)
    client.chat([{"role": "user", "content": "patient"}])
    assert len(provider.calls) == 1
    with sqlite3.connect(cache_env) as connection:
        endpoint, request_json = connection.execute(
            "SELECT endpoint_identity, request_json FROM llm_response_cache"
        ).fetchone()
    assert endpoint == endpoint_identity(url)
    assert all(secret not in endpoint for secret in (
        "user", "password", "token/path", "api_key", "secret",
    ))
    assert all(secret not in request_json for secret in (
        "password", "token/path", "api_key", "secret",
    ))


def test_modes_and_namespace(cache_env, monkeypatch):
    client, provider = fake_client()
    messages = [{"role": "user", "content": "a"}]
    client.chat(messages)
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "read_only")
    assert client.chat(messages).local_cache_hit
    client.chat([{"role": "user", "content": "new"}])
    client.chat([{"role": "user", "content": "new"}])
    assert len(provider.calls) == 3
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "refresh")
    provider.next_content = "fresh"
    assert client.chat(messages).content == "fresh"
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "read_write")
    assert client.chat(messages).content == "fresh"
    monkeypatch.setenv("LLM_LOCAL_CACHE_NAMESPACE", "new-namespace")
    assert not client.chat(messages).local_cache_hit
    assert len(provider.calls) == 5
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "off")
    before_rows = sqlite3.connect(cache_env).execute("SELECT count(*) FROM llm_response_cache").fetchone()[0]
    client.chat(messages)
    assert len(provider.calls) == 6
    assert sqlite3.connect(cache_env).execute("SELECT count(*) FROM llm_response_cache").fetchone()[0] == before_rows


def test_nonserializable_or_secret_header_bypasses_local_cache(cache_env):
    client, provider = fake_client()
    messages = [{"role": "user", "content": "a"}]
    for _ in range(2):
        client.chat(messages, seed=object())
        client.chat(messages, extra_headers={"Authorization": "Bearer secret"})
    assert len(provider.calls) == 4
    assert not cache_env.exists()
    cache = LLMResponseCache("read_write", cache_env, "test")
    with pytest.raises(ValueError):
        cache.save("key", "{}", "openai", "m", "route", {"Authorization": "secret"}, {"content": "ok"}, {})
    assert not cache_env.exists()


@pytest.mark.parametrize("content,finish_reason,error", [
    ("", "stop", EmptyLLMResponseError),
    ("answer", "length", TruncatedLLMResponseError),
    ("answer", "max_tokens", TruncatedLLMResponseError),
    ("answer", "content_filter", ContentFilterLLMResponseError),
])
def test_failed_responses_not_persisted(cache_env, content, finish_reason, error):
    client, provider = fake_client()
    provider.next_content = content
    provider.next_finish_reason = finish_reason
    try:
        response = OpenAIClient.chat.__wrapped__(client, [{"role": "user", "content": "a"}])
    except error:
        response = None
    if response is not None:
        assert response.content == content
    assert not cache_env.exists()


def test_malformed_structured_output_is_not_replayed(cache_env):
    client, provider = fake_client()
    provider.next_content = "not json"
    messages = [{"role": "user", "content": "a"}]
    first = client.chat(messages, response_format={"type": "json_object"})
    second = client.chat(messages, response_format={"type": "json_object"})
    assert first.content == second.content == "not json"
    assert len(provider.calls) == 2
    assert not cache_env.exists()


def test_truncated_response_uses_consistent_cache_key(cache_env, monkeypatch):
    monkeypatch.setattr("utils.llm_client._sleep_after_failure", lambda delay: None)
    client, provider = fake_client()
    original_create = provider.create

    def create(**params):
        result = original_create(**params)
        if len(provider.calls) == 1:
            result.choices[0].finish_reason = "length"
        return result

    provider.create = create
    messages = [{"role": "user", "content": "a"}]
    response = client.chat(messages)
    assert response.content == "answer"
    assert 1 <= len(provider.calls) <= 2
    assert get_usage_tracker().get_stats()["total"]["attempted_calls"] == len(provider.calls)
    assert sqlite3.connect(cache_env).execute("SELECT count(*) FROM llm_response_cache").fetchone()[0] == 1
    effective_limit = provider.calls[-1]["max_completion_tokens"]
    assert effective_limit in {100, 200}
    assert client.chat(messages, max_tokens=effective_limit).local_cache_hit
    assert len(provider.calls) <= 2


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens"])
def test_nonempty_truncation_retries_with_larger_budget_and_caches_only_final_response(
    cache_env, monkeypatch, finish_reason,
):
    monkeypatch.setattr("utils.llm_client._sleep_after_failure", lambda delay: None)
    monkeypatch.setattr("utils.llm_client.LLM_TRUNCATION_MAX_TOKENS", 51200)
    client, provider = fake_client()
    partial = '{"episode_summary":"partial'
    completed = '{"episode_summary":"ok","claims":[]}'

    def create(**params):
        provider.calls.append(params)
        if len(provider.calls) == 1:
            return FakeProviderResponse(partial, finish_reason)
        return FakeProviderResponse(completed, "stop")

    provider.create = create
    get_usage_tracker().reset()
    response = client.chat(
        [{"role": "user", "content": "truncation retry"}],
        max_tokens=12800,
        response_format={"type": "json_object"},
    )
    assert response.content == completed
    assert [call["max_completion_tokens"] for call in provider.calls] == [12800, 25600]
    stats = get_usage_tracker().get_stats()["total"]
    assert (stats["attempted_calls"], stats["failed_attempts"], stats["retry_count"]) == (2, 1, 1)
    with sqlite3.connect(cache_env) as connection:
        rows = connection.execute(
            "SELECT normalized_response_json, metadata_json FROM llm_response_cache"
        ).fetchall()
    assert len(rows) == 1
    normalized, metadata = map(json.loads, rows[0])
    assert normalized["content"] == completed
    assert normalized["finish_reason"] == "stop"
    assert metadata["accounting"]["attempted_calls"] == 2
    assert metadata["accounting"]["failed_attempts"] == 1
    assert metadata["accounting"]["retry_count"] == 1


def test_truncation_timeout_then_success_caches_only_final_attempt(cache_env, monkeypatch):
    monkeypatch.setattr("utils.llm_client._sleep_after_failure", lambda delay: None)
    client, provider = fake_client()
    completed = '{"ok":true}'

    def create(**params):
        provider.calls.append(params)
        if len(provider.calls) == 1:
            return FakeProviderResponse('{"partial":', "length")
        if len(provider.calls) == 2:
            raise TimeoutError("temporary timeout")
        return FakeProviderResponse(completed, "stop")

    provider.create = create
    get_usage_tracker().reset()
    response = client.chat(
        [{"role": "user", "content": "multiple failed attempts"}],
        max_tokens=64,
        response_format={"type": "json_object"},
    )
    assert response.content == completed
    assert [call["max_completion_tokens"] for call in provider.calls] == [64, 128, 128]
    stats = get_usage_tracker().get_stats()["total"]
    assert (stats["attempted_calls"], stats["failed_attempts"], stats["retry_count"]) == (3, 2, 2)
    with sqlite3.connect(cache_env) as connection:
        rows = connection.execute(
            "SELECT normalized_response_json, metadata_json FROM llm_response_cache"
        ).fetchall()
    assert len(rows) == 1
    normalized, metadata = map(json.loads, rows[0])
    assert normalized["content"] == completed
    assert normalized["finish_reason"] == "stop"
    assert metadata["accounting"]["attempted_calls"] == 3
    assert metadata["accounting"]["failed_attempts"] == 2
    assert metadata["accounting"]["retry_count"] == 2


def test_empty_truncated_response_still_uses_shared_retry(cache_env, monkeypatch):
    monkeypatch.setattr("utils.llm_client._sleep_after_failure", lambda delay: None)
    client, provider = fake_client()

    def create(**params):
        provider.calls.append(params)
        if len(provider.calls) == 1:
            return FakeProviderResponse("", "length")
        return FakeProviderResponse("completed", "stop")

    provider.create = create
    response = client.chat([{"role": "user", "content": "empty truncation"}], max_tokens=80)
    assert response.content == "completed"
    assert [call["max_completion_tokens"] for call in provider.calls] == [80, 160]


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens"])
def test_bad_legacy_cached_truncation_is_a_miss(cache_env, monkeypatch, finish_reason):
    client, provider = fake_client()
    messages = [{"role": "user", "content": f"legacy {finish_reason}"}]
    client.chat(messages)
    with sqlite3.connect(cache_env) as connection:
        connection.execute(
            "UPDATE llm_response_cache SET normalized_response_json = ?, response_json = ?",
            (
                json.dumps({"content": "partial but nonempty", "finish_reason": finish_reason}),
                json.dumps({"choices": [{"message": {"content": "partial but nonempty"}, "finish_reason": finish_reason}]}),
            ),
        )
    provider.next_content = "good provider response"
    with get_usage_tracker().capture() as usage:
        response = client.chat(messages)
    assert response.content == "good provider response"
    assert not response.local_cache_hit
    assert len(provider.calls) == 2
    assert usage.local_cache_hit_count == 0
    assert usage.local_cache_miss_count == 1


def test_low_level_cache_write_rejects_known_bad_finish_reason(cache_env):
    cache = LLMResponseCache("read_write", cache_env, "test")
    cache.save(
        "bad-key", "{}", "openai", "gpt-5.1", "route",
        {"choices": [{"finish_reason": "LENGTH"}]},
        {"content": "partial but nonempty"},
        {},
    )
    assert not cache_env.exists()


def test_prompt_cache_key_route_and_explicit_override(cache_env, monkeypatch):
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "off")
    client, provider = fake_client()
    tracker = get_usage_tracker()
    with tracker.scope("memfolio.extract"):
        client.chat([{"role": "system", "content": "medical secret"}, {"role": "user", "content": "patient one"}])
        client.chat([{"role": "system", "content": "medical secret"}, {"role": "user", "content": "patient two"}])
        client.chat([{"role": "system", "content": "new system"}, {"role": "user", "content": "patient two"}])
        client.model = "gpt-5.2"
        client.chat([{"role": "system", "content": "medical secret"}, {"role": "user", "content": "patient two"}])
        client.chat([{"role": "user", "content": "x"}], prompt_cache_key="caller-key")
    keys = [call["prompt_cache_key"] for call in provider.calls]
    assert keys[0] == keys[1]
    assert keys[0] != keys[2] and keys[0] != keys[3]
    assert keys[4] == "caller-key"
    assert "medical secret" not in keys[0] and "patient" not in keys[0]
    other, other_provider = fake_client(base_url="https://unrelated.example/v1")
    other.chat([{"role": "user", "content": "x"}])
    assert "prompt_cache_key" not in other_provider.calls[0]
    router, router_provider = fake_client(router=True, base_url="https://openrouter.ai/api/v1")
    router.chat([{"role": "user", "content": "x"}])
    assert "prompt_cache_key" in router_provider.calls[0]


@pytest.mark.parametrize("base_url,automatic", [
    ("https://api.openai.com/v1", True),
    ("https://openrouter.ai/api/v1", True),
    ("https://bifrost.example.com/v1", True),
    ("http://localhost:8080/v1", False),
    ("http://10.0.0.5:8080/v1", False),
    ("https://llm-gateway.example.com/v1", False),
])
def test_prompt_cache_key_endpoint_defaults(cache_env, monkeypatch, base_url, automatic):
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "off")
    client, provider = fake_client(base_url=base_url)
    tracker = get_usage_tracker()
    messages = [{"role": "system", "content": "private system text"},
                {"role": "user", "content": "private patient text"}]
    with tracker.scope("memfolio.extract"):
        client.chat(messages)
        first = provider.calls[-1].get("prompt_cache_key")
        client.chat([messages[0], {"role": "user", "content": "another patient"}])
        assert provider.calls[-1].get("prompt_cache_key") == first
    assert (first is not None) is automatic
    if automatic:
        assert "private" not in first and "patient" not in first
        with tracker.scope("other.operation"):
            client.chat(messages)
        assert provider.calls[-1]["prompt_cache_key"] != first
    monkeypatch.setenv("LLM_PROMPT_CACHE_KEY_ENABLED", "1")
    client.chat(messages)
    assert "prompt_cache_key" in provider.calls[-1]
    monkeypatch.setenv("LLM_PROMPT_CACHE_KEY_ENABLED", "0")
    client.chat(messages)
    assert "prompt_cache_key" not in provider.calls[-1]
    client.chat(messages, prompt_cache_key="explicit-key")
    assert provider.calls[-1]["prompt_cache_key"] == "explicit-key"


def test_openrouter_batch_uses_same_prompt_cache_key_as_sync(cache_env, monkeypatch):
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "off")
    direct, provider = fake_client(model="openai/gpt-4o", router=True,
                                   base_url="https://openrouter.ai/api/v1")
    batch = OpenRouterBatchClient(
        direct_client=direct, manifest_path=cache_env.parent / "batch.json",
        wait=False, http_client=SimpleNamespace(),
    )
    messages = [{"role": "system", "content": "stable"},
                {"role": "user", "content": "dynamic"}]
    with get_usage_tracker().scope("memfolio.extract"):
        direct.chat(messages)
    request = BatchChatRequest("one", messages, 0.0, 100, operation="memfolio.extract")
    assert batch._request_body(request)["prompt_cache_key"] == provider.calls[-1]["prompt_cache_key"]
    request.messages = [messages[0], {"role": "user", "content": "different"}]
    assert batch._request_body(request)["prompt_cache_key"] == provider.calls[-1]["prompt_cache_key"]
    monkeypatch.setenv("LLM_PROMPT_CACHE_KEY_ENABLED", "0")
    assert "prompt_cache_key" not in batch._request_body(request)


@pytest.mark.parametrize("usage", [
    {"prompt_tokens": 5000, "completion_tokens": 500,
     "prompt_tokens_details": {"cached_read_tokens": 1200, "cached_write_tokens": 300}},
    SimpleNamespace(prompt_tokens_details=SimpleNamespace(
        cached_read_tokens=1200, cached_write_tokens=300)),
    {"input_tokens_details": {"cached_read_tokens": 1200, "cached_write_tokens": 300}},
])
def test_bifrost_provider_cache_usage_forms(usage):
    assert extract_provider_cache_token_counts(usage) == (1200, 300)


def test_bifrost_read_and_write_accounting_and_serialization():
    read = TokenUsage()
    read.add(5000, 500, 0, provider_cached_input_tokens=1200)
    write = TokenUsage()
    write.add(5000, 500, 0, provider_cache_write_tokens=1200)
    assert read.provider_cache_hit_count == 1
    assert write.provider_cache_hit_count == 0
    assert TokenUsage.from_dict(read.to_dict()).provider_cached_input_tokens == 1200
    assert TokenUsage.from_dict(write.to_dict()).provider_cache_write_tokens == 1200
    combined = TokenUsage.from_dict(read.to_dict())
    combined.merge(write)
    assert combined.provider_cached_input_tokens == combined.provider_cache_write_tokens == 1200
    assert combined.provider_cache_hit_count == 1
    assert combined.subtract(read).to_dict()["provider_cache_hit_count"] == 0
    assert combined.subtract(read).provider_cache_write_tokens == 1200
    merged = merge_usage_stats({"query_phase": read.to_dict()}, {"query_phase": write.to_dict()})
    assert merged["total"]["provider_cache_hit_count"] == 1
    delta = diff_usage_stats(merged, {"query_phase": read.to_dict()})
    assert delta["total"]["provider_cache_write_tokens"] == 1200
    assert delta["total"]["provider_cache_hit_count"] == 0


def test_bifrost_mocked_provider_then_local_replay(cache_env):
    class BifrostResponse(FakeProviderResponse):
        def __init__(self, read_tokens, write_tokens):
            super().__init__()
            self.read_tokens = read_tokens
            self.write_tokens = write_tokens
            self.usage.prompt_tokens_details = SimpleNamespace(
                cached_read_tokens=read_tokens, cached_write_tokens=write_tokens,
            )

        def model_dump(self, mode="json"):
            result = super().model_dump(mode)
            result["usage"]["prompt_tokens_details"] = {
                "cached_read_tokens": self.read_tokens,
                "cached_write_tokens": self.write_tokens,
            }
            return result

    client, provider = fake_client(base_url="https://bifrost.example.com/v1")
    provider.create = lambda **params: (provider.calls.append(params) or BifrostResponse(1200, 300))
    messages = [{"role": "system", "content": "stable"}, {"role": "user", "content": "patient"}]
    with get_usage_tracker().phase("memorize"), get_usage_tracker().scope("memfolio.extract"):
        first = client.chat(messages)
        second = client.chat(messages)
    assert (first.input_tokens, first.output_tokens, first.provider_cached_input_tokens,
            first.provider_cache_write_tokens) == (5000, 500, 1200, 300)
    assert len(provider.calls) == 1 and "prompt_cache_key" in provider.calls[0]
    assert second.local_cache_hit
    assert (second.input_tokens, second.output_tokens, second.provider_cached_input_tokens,
            second.provider_cache_write_tokens) == (5000, 500, 1200, 300)
    stats = get_usage_tracker().get_stats()["memorize_phase"]
    assert (stats["call_count"], stats["attempted_calls"], stats["provider_cache_hit_count"]) == (2, 2, 2)
    assert (stats["provider_cached_input_tokens"], stats["provider_cache_write_tokens"]) == (2400, 600)
    assert (stats["local_cache_hit_count"], stats["local_cache_saved_input_tokens"],
            stats["local_cache_saved_output_tokens"]) == (1, 5000, 500)
    with sqlite3.connect(cache_env) as connection:
        stored = connection.execute(
            "SELECT request_json, response_json, normalized_response_json, metadata_json "
            "FROM llm_response_cache"
        ).fetchone()
    request, raw, normalized, metadata = map(json.loads, stored)
    assert request["messages"] == messages and "prompt_cache_key" not in request
    assert raw["usage"]["prompt_tokens_details"] == {
        "cached_read_tokens": 1200, "cached_write_tokens": 300,
    }
    assert normalized["provider_cached_input_tokens"] == 1200
    assert metadata["original_provider_cache_write_tokens"] == 300
    assert "TOP-SECRET-KEY" not in "".join(stored)


def test_cache_replay_preserves_retry_accounting(cache_env, monkeypatch):
    client, provider = fake_client()
    original_create = provider.create
    attempts = 0

    def fail_once(**params):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("temporary timeout")
        return original_create(**params)

    provider.create = fail_once
    monkeypatch.setattr("utils.llm_client._sleep_after_failure", lambda *_: None)
    messages = [{"role": "user", "content": "retry then replay"}]
    first = client.chat(messages)
    replay = client.chat(messages)
    assert replay.local_cache_hit and replay.content == first.content
    stats = get_usage_tracker().get_stats()["total"]
    assert stats["call_count"] == 2
    assert stats["attempted_calls"] == 4
    assert stats["failed_attempts"] == 2
    assert stats["retry_count"] == 2
    assert stats["failure_duration_seconds"] >= 0


def test_bifrost_write_only_is_not_provider_hit(cache_env):
    client, provider = fake_client(base_url="https://bifrost.example.com/v1")
    class WriteOnlyResponse(FakeProviderResponse):
        def __init__(self):
            super().__init__()
            self.usage.prompt_tokens_details = SimpleNamespace(
                cached_read_tokens=0, cached_write_tokens=1200,
            )

        def model_dump(self, mode="json"):
            result = super().model_dump(mode)
            result["usage"]["prompt_tokens_details"] = {
                "cached_read_tokens": 0, "cached_write_tokens": 1200,
            }
            return result

    provider.create = lambda **params: (provider.calls.append(params) or WriteOnlyResponse())
    response = client.chat([{"role": "user", "content": "patient"}])
    stats = get_usage_tracker().get_stats()["total"]
    assert (response.provider_cached_input_tokens, response.provider_cache_write_tokens) == (0, 1200)
    assert (stats["provider_cached_input_tokens"], stats["provider_cache_write_tokens"],
            stats["provider_cache_hit_count"]) == (0, 1200, 0)


def test_provider_usage_forms_and_cache_only_deltas():
    usage = {"prompt_tokens": 5000, "completion_tokens": 500,
             "prompt_tokens_details": {"cached_tokens": 1200, "cache_write_tokens": 30}}
    assert extract_usage_token_counts(usage) == (5000, 500, 500, 0)
    assert extract_provider_cache_token_counts(usage) == (1200, 30)
    assert extract_provider_cache_token_counts(SimpleNamespace(input_tokens_details=SimpleNamespace(cached_tokens=9, cache_write_tokens=2))) == (9, 2)
    assert extract_provider_cache_token_counts({}) == (0, 0)
    batch = BatchChatResponse(
        request_id="one", content="ok", input_tokens=5000, output_tokens=500,
        provider_cached_input_tokens=1200, provider_cache_write_tokens=30,
    )
    batch_usage = TokenUsage()
    response = batch.to_llm_response("gpt-5.1")
    batch_usage.add(response.input_tokens, response.output_tokens, 0, provider_cached_input_tokens=response.provider_cached_input_tokens, provider_cache_write_tokens=response.provider_cache_write_tokens)
    assert batch_usage.provider_cache_hit_count == 1
    old = TokenUsage.from_dict({"input_tokens": 1, "output_tokens": 2, "call_count": 1})
    assert old.provider_cache_hit_count == old.local_cache_hit_count == 0
    cache_only = TokenUsage()
    cache_only.add_local_hit(5000, 500)
    cache_only.add_local_miss()
    assert TokenUsage.from_dict(cache_only.to_dict()).to_dict() == cache_only.to_dict()
    merged = TokenUsage()
    merged.merge(cache_only)
    assert merged.subtract(TokenUsage()).local_cache_hit_count == 1
    get_usage_tracker().reset()
    tracker = get_usage_tracker()
    with tracker.phase("query"):
        tracker.record_local_hit(5000, 500)
    after = tracker.get_stats()
    delta = diff_usage_stats(after, {"operations": {}, "query_phase": {}})
    assert delta["operations"]["query"]["unscoped"]["local_cache_hit_count"] == 1
    total = merge_usage_stats(after, after)
    assert total["total"]["local_cache_saved_input_tokens"] == 10000
    artifact = _usage_for_phases(after, ("query", "judge"))
    assert artifact["total"]["local_cache_hit_count"] == 1
    assert artifact["total"]["logical_call_count"] == 0


def test_cache_replays_do_not_double_count_logical_calls_in_artifacts():
    usage = {
        "query_phase": {
            "call_count": 100, "successful_calls": 100,
            "local_cache_hit_count": 80, "local_cache_miss_count": 20,
            "provider_cached_input_tokens": 16,
            "provider_cache_write_tokens": 8,
            "provider_cache_hit_count": 100,
            "provider_service_tier_counts": {"priority": 100},
        },
    }
    result = _usage_for_phases(usage, ("query",))
    reordered = reordered_usage_for_phases(usage, ("query",))
    for total in (result["total"], reordered["total"]):
        assert total["call_count"] == total["logical_call_count"] == 100
        assert total["local_cache_hit_count"] == 80
        assert total["provider_cached_input_tokens"] == 16
        assert total["provider_cache_write_tokens"] == 8
        assert total["provider_cache_hit_count"] == 100
        assert total["provider_service_tier_counts"] == {"priority": 100}
        assert total["provider_cache_hit_rate"] == 1
        assert total["local_cache_hit_rate"] == 0.8


def test_read_only_cache_lookup_opens_sqlite_without_write_access(cache_env):
    client, _ = fake_client()
    response = client.chat([{"role": "user", "content": "readonly setup"}])
    params = client._effective_chat_params(
        [{"role": "user", "content": "readonly setup"}], None, None, {},
    )[0]
    cache, key, *_ = client._cache_request(params)
    connection = LLMResponseCache("read_only", cache_env, "test")._connect(create=False)
    assert connection is not None
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connection.execute("CREATE TABLE forbidden (value TEXT)")
    connection.close()
    readonly_cache = LLMResponseCache("read_only", cache_env, "test")
    assert readonly_cache.lookup(key)["normalized"]["content"] == response.content


def test_result_artifact_keeps_cache_fields(cache_env, tmp_path):
    tracker = get_usage_tracker()
    for phase in ("memorize", "query", "judge"):
        with tracker.phase(phase), tracker.scope(f"{phase}.call"):
            tracker.record(LLMResponse(
                content="ok", input_tokens=10, output_tokens=2,
                provider_cached_input_tokens=3, provider_cache_write_tokens=4,
            ))
            tracker.record_local_hit(10, 2)
            tracker.record_local_miss()
    usage = tracker.get_stats()
    path = tmp_path / "result.json"
    atomic_dump_json(path, {"llm_usage": usage})
    saved = json.loads(path.read_text())["llm_usage"]
    for section in ("total", "memorize_phase", "query_phase", "judge_phase"):
        assert saved[section]["provider_cached_input_tokens"] == (9 if section == "total" else 3)
        assert saved[section]["provider_cache_write_tokens"] == (12 if section == "total" else 4)
        assert saved[section]["provider_cache_hit_count"] == (3 if section == "total" else 1)
        assert saved[section]["local_cache_hit_count"] == (3 if section == "total" else 1)
        assert saved[section]["local_cache_miss_count"] == (3 if section == "total" else 1)
        assert saved[section]["local_cache_saved_input_tokens"] == (30 if section == "total" else 10)
        assert saved[section]["local_cache_saved_output_tokens"] == (6 if section == "total" else 2)
    for phase in ("memorize", "query", "judge"):
        operation = saved["operations"][phase][f"{phase}.call"]
        assert {name: operation[name] for name in (
            "provider_cached_input_tokens", "provider_cache_write_tokens", "provider_cache_hit_count",
            "local_cache_hit_count", "local_cache_miss_count", "local_cache_saved_input_tokens",
            "local_cache_saved_output_tokens",
        )} == {
            "provider_cached_input_tokens": 3, "provider_cache_write_tokens": 4,
            "provider_cache_hit_count": 1, "local_cache_hit_count": 1,
            "local_cache_miss_count": 1, "local_cache_saved_input_tokens": 10,
            "local_cache_saved_output_tokens": 2,
        }
    build = _usage_for_phases(saved, ("memorize",), include_total=False)
    query = _usage_for_phases(saved, ("query", "judge"))
    assert build["memorize_phase"]["provider_cache_write_tokens"] == 4
    assert query["total"]["local_cache_saved_output_tokens"] == 4


def test_first_cache_write_waits_for_existing_writer(cache_env, monkeypatch):
    from utils import llm_cache

    cache_env.parent.mkdir(parents=True)
    blocker = sqlite3.connect(cache_env)
    try:
        blocker.execute("CREATE TABLE existing (value TEXT)")
        blocker.execute("INSERT INTO existing VALUES ('held')")
        blocker.commit()
        blocker.execute("INSERT INTO existing VALUES ('pending')")

        waits = []

        def release_writer(delay):
            waits.append(delay)
            blocker.rollback()

        monkeypatch.setattr(llm_cache.time, "sleep", release_writer)
        cache = LLMResponseCache("read_write", cache_env, "test")
        key, request = semantic_request("test", "openai", "endpoint", {"model": "m"})
        cache.save(key, request, "openai", "m", "endpoint", {}, {"content": "answer"}, {})
        assert waits
        assert cache.lookup(key)["normalized"]["content"] == "answer"
        connection = sqlite3.connect(cache_env)
        try:
            assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        finally:
            connection.close()
    finally:
        blocker.close()


def test_concurrent_sqlite_reads_and_writes(cache_env):
    cache = LLMResponseCache("read_write", Path(cache_env), "threads")

    def worker(index):
        key, request = semantic_request("threads", "openai", "https://api.openai.com/v1", {"model": "m", "messages": [{"role": "user", "content": str(index)}]})
        cache.save(key, request, "openai", "m", "https://api.openai.com/v1", {"id": index}, {"content": str(index), "model": "m", "input_tokens": 1, "output_tokens": 1}, {})
        return cache.lookup(key)["normalized"]["content"]

    with ThreadPoolExecutor(max_workers=8) as executor:
        assert list(executor.map(worker, range(24))) == list(map(str, range(24)))
    assert sqlite3.connect(cache_env).execute("SELECT count(*) FROM llm_response_cache").fetchone()[0] == 24
