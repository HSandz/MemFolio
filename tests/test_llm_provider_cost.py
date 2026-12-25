from types import SimpleNamespace

import pytest

from utils.llm_client import (
    LLMResponse,
    OpenAIClient,
    OpenRouterClient,
    TokenUsage,
    extract_provider_cost_usd,
    get_usage_tracker,
)
from utils.openai_batch import OpenAICompatibleBatchClient
from utils.openrouter_batch import OpenRouterBatchClient


@pytest.mark.parametrize("usage", [SimpleNamespace(cost=0.125), {"cost": "0.125"}])
def test_extract_provider_cost_usd(usage):
    assert extract_provider_cost_usd(usage) == 0.125


@pytest.mark.parametrize("usage", [None, {}, SimpleNamespace(), {"cost": "bad"}, {"cost": -1}])
def test_extract_provider_cost_missing_or_invalid(usage):
    assert extract_provider_cost_usd(usage) is None


def test_direct_openai_compatible_response_records_cost(monkeypatch):
    tracker = get_usage_tracker()
    tracker.reset()
    client = object.__new__(OpenRouterClient)
    client.model = "router-model"
    client.temperature = 0
    client.max_tokens = 32
    client.reasoning_effort = client.service_tier = client.think = None
    client.provider_routing = None
    response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content="ok", refusal=None), finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2, cost=0.07),
        service_tier=None,
    )
    client.client = SimpleNamespace(
        base_url="https://openrouter.ai/api/v1",
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response)),
    )
    result = client.chat([{"role": "user", "content": "hello"}], _local_cache_bypass=True)
    assert result.provider_cost_usd == 0.07
    assert tracker.get_stats()["total"]["provider_cost_usd"] == pytest.approx(0.07)
    assert tracker.get_stats()["total"]["provider_cost_observed_calls"] == 1


def test_batch_parsers_propagate_present_cost_and_keep_missing_cost_unknown():
    row = {
        "custom_id": "request-1",
        "response": {"status_code": 200, "body": {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "cost": 0.03},
        }},
    }
    openai = OpenAICompatibleBatchClient._parse_row(row, "request-1")
    router = OpenRouterBatchClient.__new__(OpenRouterBatchClient)
    router._recent_job_payloads = {"job": {
        "status": "completed", "results": [row],
    }}
    collected = router._collect({
        "job_name": "job", "stage": "answer",
        "requests": [{
            "request_id": "request-1", "messages": [], "temperature": 0,
            "max_tokens": 32,
        }],
    })["request-1"]
    assert openai.provider_cost_usd == collected.provider_cost_usd == 0.03

    row["response"]["body"]["usage"].pop("cost")
    no_cost = OpenAICompatibleBatchClient._parse_row(row, "request-1")
    assert no_cost.provider_cost_usd is None
    tracker = get_usage_tracker()
    tracker.reset()
    tracker.record(no_cost.to_llm_response("model"))
    assert tracker.get_stats()["total"]["provider_cost_observed_calls"] == 0


def test_cost_usage_round_trip_merge_subtract_and_local_replay():
    live = TokenUsage(call_count=1, provider_cost_usd=0.25, provider_cost_observed_calls=1)
    cached_response = LLMResponse(content="cached", provider_cost_usd=0.25)
    replay = TokenUsage()
    replay.add_local_replay(cached_response, {})
    assert replay.provider_cost_usd == 0
    assert replay.provider_cost_observed_calls == 0
    assert replay.local_cache_saved_cost_usd == pytest.approx(0.25)

    merged = TokenUsage()
    merged.merge(live)
    merged.merge(replay)
    restored = TokenUsage.from_dict(merged.to_dict())
    assert restored.provider_cost_usd == pytest.approx(0.25)
    assert restored.provider_cost_observed_calls == 1
    assert restored.local_cache_saved_cost_usd == pytest.approx(0.25)
    assert restored.to_dict()["provider_cost_coverage"] == 0.5
    delta = restored.subtract(replay)
    assert delta.provider_cost_usd == pytest.approx(0.25)
    assert delta.provider_cost_observed_calls == 1
    assert delta.local_cache_saved_cost_usd == 0


def test_zero_cost_is_observed():
    usage = TokenUsage()
    usage.add(1, 1, 0, provider_cost_usd=0.0)
    assert usage.provider_cost_usd == 0
    assert usage.provider_cost_observed_calls == 1


def test_local_cache_replay_saves_original_cost_without_recounting_it(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "read_write")
    monkeypatch.setenv("LLM_LOCAL_CACHE_PATH", str(tmp_path / "cache.sqlite"))
    monkeypatch.setenv("LLM_LOCAL_CACHE_NAMESPACE", "cost-test")
    client = object.__new__(OpenAIClient)
    client.model = "cache-model"
    client.temperature = 0
    client.max_tokens = 32
    client.reasoning_effort = client.service_tier = client.think = None
    client.local_cache = "read_write"
    provider_calls = []

    def create(**kwargs):
        provider_calls.append(kwargs)
        result = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="cached answer", refusal=None),
                finish_reason="stop",
            )],
            usage={"prompt_tokens": 4, "completion_tokens": 2, "cost": 0.11},
            service_tier=None,
        )
        result.model_dump = lambda **kwargs: {
            "choices": [{"message": {"content": "cached answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "cost": 0.11},
        }
        return result

    client.client = SimpleNamespace(
        base_url="https://test.example/v1",
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    tracker = get_usage_tracker()
    tracker.reset()
    messages = [{"role": "user", "content": "cache this"}]
    first = client.chat(messages)
    replay = client.chat(messages)
    total = tracker.get_stats()["total"]
    assert not first.local_cache_hit and replay.local_cache_hit
    assert len(provider_calls) == 1
    assert total["provider_cost_usd"] == pytest.approx(0.11)
    assert total["provider_cost_observed_calls"] == 1
    assert total["local_cache_saved_cost_usd"] == pytest.approx(0.11)
