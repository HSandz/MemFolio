"""Regression tests for configurable first-party LLM generation settings."""

import logging
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import yaml

import pytest

from metrics.llm_judge import LLMJudge
from methods.base import AgentResponse
from src.agent import AgentManager
from src.config import (APIConfig, DatasetConfig, MethodConfig, load_env_config,
                        method_config_from_snapshot, parse_model_config,
                        resolve_judge_model_config, judge_configuration_snapshot)
from src.evaluator import Evaluator
from utils.batch_client import create_batch_client
from utils.llm_client import (
    AnthropicClient,
    AzureOpenAIClient,
    EmptyLLMResponseError,
    LLMResponse,
    OpenAIClient,
    OpenRouterClient,
    create_llm_client,
    extract_reasoning_content,
    extract_text_content,
    extract_usage_token_counts,
    TruncatedLLMResponseError,
)
from utils.openrouter_batch import OpenRouterBatchClient


@pytest.mark.parametrize("query,memory,judge", [
    (True, False, False), (False, True, True),
    ("off", "read_write", "read_only"),
    ("refresh", "off", "read_write"),
])
def test_local_cache_model_config_round_trip_and_independent_roles(query, memory, judge, monkeypatch):
    method = MethodConfig.from_dict({
        "method_name": "test", "method_type": "baseline",
        "query_model": {"local_cache": query},
        "memorize_model": {"local_cache": memory},
        "judge_model": {"local_cache": judge},
    })
    assert (method.model.local_cache, method.memorize_model.local_cache,
            method.judge_model.local_cache) == (query, memory, judge)
    assert parse_model_config(asdict(method.model), "query_model").local_cache == query
    restored = method_config_from_snapshot(asdict(method))
    assert (restored.model.local_cache, restored.memorize_model.local_cache,
            restored.judge_model.local_cache) == (query, memory, judge)
    assert judge_configuration_snapshot(resolve_judge_model_config(method, APIConfig()))["local_cache"] == judge
    manager = object.__new__(AgentManager)
    manager._api_config = APIConfig()
    assert manager._resolve_model_runtime(method.model)[2]["local_cache"] == query
    assert manager._resolve_model_runtime(method.memorize_model)[2]["local_cache"] == memory
    captured = {}
    monkeypatch.setattr("utils.llm_client.create_llm_client", lambda **kwargs: captured.update(kwargs) or SimpleNamespace())
    LLMJudge(judge_config=resolve_judge_model_config(method, APIConfig()))._ensure_client()
    assert captured["local_cache"] == judge
    assert parse_model_config({}, "legacy").local_cache is None
    with pytest.raises(ValueError, match="off, read_only, read_write, refresh"):
        parse_model_config({"local_cache": "true"}, "query_model")


def test_checked_in_model_configs_respect_environment_cache_policy():
    root = Path(__file__).resolve().parents[1] / "configs"
    for path in [*(root / "method_config").glob("*.yaml"), *(root / "dataset_config").glob("*.yaml")]:
        data = yaml.safe_load(path.read_text()) or {}
        sections = ("model", "query_model", "memorize_model", "judge_model")
        if path.name == "locomo.yaml" and path.parent.name == "dataset_config":
            assert "reader" not in data and "judge" not in data
        for section in sections:
            if section in data and isinstance(data[section], dict):
                from utils.llm_cache import resolve_local_cache_mode
                role = parse_model_config(data[section], section)
                assert resolve_local_cache_mode(role.local_cache, "off") == "off", (path, section)
                assert resolve_local_cache_mode(role.local_cache, "read_only") == "read_only"



def test_locomo_reader_and_judge_forward_local_cache(monkeypatch):
    from benchmarks.locomo.native_unified.evaluator import NativeUnifiedLoCoMoEvaluator
    from src.config import DatasetConfig, MethodConfig
    monkeypatch.setattr(
        "benchmarks.locomo.native_unified.evaluator.get_tokenizer",
        lambda **_kwargs: SimpleNamespace(encoding_name="test", encode=lambda text: list(text), decode=lambda value: "".join(value)),
    )
    method = MethodConfig.from_dict({
        "method_name": "memfolio", "method_type": "baseline",
        "query_model": {"provider": "openai", "name": "reader", "local_cache": "read_only"},
        "judge_model": {"provider": "openai", "name": "judge", "local_cache": "refresh"},
    })
    evaluator = NativeUnifiedLoCoMoEvaluator(
        method, DatasetConfig(dataset_name="locomo", raw_config={"evaluation": {}}), Path("."),
    )
    assert evaluator.reader_config.local_cache == "read_only"
    assert evaluator.judge_config.local_cache == "refresh"
    assert "reader" not in yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/dataset_config/locomo.yaml").read_text())


def test_local_cache_policy_does_not_change_batch_or_prompt_identity():
    from benchmarks.medmemorybench.checkpoint import compute_build_config_hash, compute_query_config_hash
    from benchmarks.locomo.native_unified.evaluator import _identity_value
    dataset = DatasetConfig(dataset_name="medmemorybench")
    def method(preference):
        return MethodConfig.from_dict({
            "method_name": "memfolio", "method_type": "baseline",
            "query_model": {"provider": "openai", "name": "gpt-5.1", "local_cache": preference},
            "memorize_model": {"provider": "openai", "name": "gpt-5.1", "local_cache": preference},
            "judge_model": {"provider": "openai", "name": "gpt-5.1", "local_cache": preference},
        })
    configs = [method(preference) for preference in (False, True, "off", "read_write", "read_only", "refresh")]
    build_hashes = {compute_build_config_hash(config, dataset) for config in configs}
    query_hashes = {compute_query_config_hash(config, dataset) for config in configs}
    assert len(build_hashes) == len(query_hashes) == 1
    identities = {json.dumps(_identity_value({"model": "gpt-5.1", "local_cache": mode}), sort_keys=True)
                  for mode in (False, True, "off", "read_write", "read_only", "refresh")}
    assert len(identities) == 1


def test_judge_yaml_field_precedence_and_credential_redaction():
    env = APIConfig(
        judge_provider="vertex", judge_model="gemini-old",
        judge_temperature=0.7, judge_reasoning_effort="high",
        judge_max_tokens=650, judge_mcd_max_tokens=2400,
        judge_service_tier="priority",
        judge_api_key="ENV-SECRET", judge_base_url="https://env.example/v1",
    )
    method = MethodConfig.from_dict({
        "method_name": "test", "method_type": "baseline",
        "judge_model": {
            "provider": "openrouter", "name": "openai/gpt-5.1",
            "temperature": 0.0, "reasoning_effort": "low",
            "service_tier": "flex", "api_key": "YAML-SECRET",
            "base_url": "https://yaml.example/v1",
            "openrouter": {"provider": {"only": ["openai"]}},
        },
    })
    judge = resolve_judge_model_config(method, env)
    assert (judge.provider, judge.name, judge.temperature, judge.reasoning_effort) == (
        "openrouter", "openai/gpt-5.1", 0.0, "low")
    assert (judge.max_completion_tokens, judge.mcd_max_completion_tokens) == (650, 2400)
    assert (judge.api_key, judge.base_url) == ("YAML-SECRET", "https://yaml.example/v1")
    assert judge.service_tier == "flex"
    snapshot = str(judge_configuration_snapshot(judge))
    assert "YAML-SECRET" not in snapshot and "ENV-SECRET" not in snapshot
    assert "flex" in snapshot and "openai" in snapshot

    partial = MethodConfig.from_dict({"method_name": "test", "method_type": "baseline",
                                      "judge_model": {"provider": "openai", "name": "gpt-5.1"}})
    resolved = resolve_judge_model_config(partial, env)
    assert (resolved.temperature, resolved.reasoning_effort, resolved.max_completion_tokens) == (0.7, "high", 650)
    assert resolved.service_tier == "priority"
    partial.raw_config["judge_model"]["reasoning_effort"] = None
    partial.raw_config["judge_model"]["service_tier"] = None
    assert resolve_judge_model_config(partial, env).reasoning_effort is None
    assert resolve_judge_model_config(partial, env).service_tier is None
    legacy = resolve_judge_model_config(None, env)
    assert (legacy.provider, legacy.name) == ("vertex", "gemini-old")


def test_model_tier_alias_and_conflict():
    method = MethodConfig.from_dict({"method_name": "test", "method_type": "baseline",
        "query_model": {"provider": "openrouter", "openrouter": {"service_tier": "flex"}},
        "memorize_model": {"provider": "openai", "service_tier": "fast"}})
    assert method.model.service_tier == "flex"
    assert method.memorize_model.service_tier == "fast"
    both = MethodConfig.from_dict({"method_name": "test", "method_type": "baseline",
        "query_model": {"provider": "openrouter", "service_tier": "flex",
                        "openrouter": {"service_tier": "flex"}}})
    assert both.model.service_tier == "flex"
    with pytest.raises(ValueError, match="conflicts"):
        MethodConfig.from_dict({"method_name": "test", "method_type": "baseline",
            "query_model": {"service_tier": "flex", "openrouter": {"service_tier": "priority"}}})


def _method_yaml_paths():
    # Validate every shipped profile, including a source export without Git.
    root = Path(__file__).resolve().parents[1] / "configs/method_config"
    return sorted(path for path in root.iterdir() if path.suffix in {".yaml", ".yml"} and path.is_file())


def test_all_method_yaml_has_complete_model_blocks():
    paths = _method_yaml_paths()
    assert paths
    for path in paths:
        data = yaml.safe_load(path.read_text())
        config = MethodConfig.from_dict(data)
        for section in ("query_model", "memorize_model", "judge_model"):
            raw = data[section]
            assert {"provider", "name", "temperature", "max_completion_tokens"} <= raw.keys()
            assert "api_key" not in raw
            model = getattr(config, section)
            assert model.name == raw["name"]
            assert model.reasoning_effort == raw.get("reasoning_effort")
            assert model.service_tier == raw.get("service_tier")
            assert model.think == raw.get("think")
            if section == "judge_model":
                assert {"mcd_max_completion_tokens", "client_max_completion_tokens"} <= raw.keys()
            else:
                assert model.max_tokens == model.max_completion_tokens == raw["max_completion_tokens"]



def test_all_method_yaml_has_boolean_batch_and_preserves_model_names():
    paths = _method_yaml_paths()
    counts = {"query_model": 0, "memorize_model": 0, "judge_model": 0}
    assert paths
    for path in paths:
        source = path.read_text()
        data = yaml.safe_load(source)
        parsed = MethodConfig.from_dict(data)
        root = yaml.compose(source)
        for key_node, value_node in root.value:
            role = key_node.value
            if role not in counts:
                continue
            fields = {key.value: value for key, value in value_node.value}
            assert "batch" in fields, (path, role)
            assert fields["batch"].tag == "tag:yaml.org,2002:bool", (path, role)
            counts[role] += 1
        for role in counts:
            if role not in data:
                continue
            raw = data[role]
            assert isinstance(raw, dict), (path, role)
            assert type(raw.get("batch")) is bool, (path, role, raw.get("batch"))
            model = parsed.model if role == "query_model" else getattr(parsed, role)
            assert (model.provider, model.name, model.batch) == (
                raw["provider"], raw["name"], raw["batch"]
            ), (path, role)
    print(f"Checked {len(paths)} method YAML files; model blocks: {counts}")


@pytest.mark.parametrize("role", ["query_model", "memorize_model", "judge_model", "model"])
def test_model_batch_defaults_true_and_rejects_non_boolean(role):
    base = {"method_name": "memfolio", "method_type": "baseline"}
    legacy = MethodConfig.from_dict({**base, role: {"provider": "openai", "name": "gpt-5.1"}})
    model = legacy.model if role in {"query_model", "model"} else getattr(legacy, role)
    assert model.batch is True
    for invalid in ("true", 1, "yes-please"):
        with pytest.raises(ValueError, match=r"batch must be a boolean"):
            MethodConfig.from_dict({**base, role: {
                "provider": "openai", "name": "gpt-5.1", "batch": invalid
            }})


@pytest.mark.parametrize(
    ("cli", "query", "memorize", "judge", "expected"), [
        (False, True, None, True, (False, False, False)),
        (True, True, None, True, (True, True, True)),
        (True, False, None, True, (False, False, True)),
        (True, True, None, False, (True, True, False)),
        (True, False, True, False, (False, True, False)),
        (True, True, False, True, (True, False, True)),
    ],
)
def test_batch_permissions_are_independent_by_model_role(
    tmp_path, monkeypatch, cli, query, memorize, judge, expected
):
    monkeypatch.setattr("src.evaluator.get_api_config", lambda: APIConfig())
    method_data = {
        "method_name": "memfolio",
        "method_type": "agentic_memory",
        "query_model": {"provider": "openai", "name": "gpt-5.1", "batch": query},
        "judge_model": {"provider": "openai", "name": "gpt-5.1", "batch": judge},
    }
    if memorize is not None:
        method_data["memorize_model"] = {
            "provider": "openai", "name": "gpt-5.1", "batch": memorize
        }
    evaluator = Evaluator(
        MethodConfig.from_dict(method_data), DatasetConfig(dataset_name="medmemorybench"),
        output_dir=tmp_path, batch_api=cli, verbose=False,
    )
    assert (
        evaluator.query_batch_enabled,
        evaluator.memorize_batch_enabled,
        evaluator.judge_batch_enabled,
    ) == expected
    assert evaluator.batch_api is (expected[0] or expected[2])
    run_config = __import__("json").loads((evaluator.output_dir / "run_config.json").read_text())
    assert run_config["method_config"]["model"]["batch"] is query
    assert run_config["method_config"]["query_model"]["batch"] is query
    assert run_config["method_config"]["judge_model"]["batch"] is judge
    assert run_config["judge_configuration"]["batch"] is judge
    if memorize is not None:
        assert run_config["method_config"]["memorize_model"]["batch"] is memorize


def test_batch_provider_and_vertex_gcs_require_only_enabled_roles(tmp_path, monkeypatch):
    monkeypatch.setattr("src.evaluator.get_api_config", lambda: APIConfig())
    unsupported = MethodConfig.from_dict({
        "method_name": "memfolio", "method_type": "baseline",
        "query_model": {"provider": "anthropic", "batch": True},
        "judge_model": {"provider": "openai", "batch": False},
    })
    evaluator = Evaluator(
        unsupported, DatasetConfig(dataset_name="medmemorybench"),
        output_dir=tmp_path / "unsupported", batch_api=True, verbose=False,
    )
    assert evaluator.batch_api is False
    with pytest.raises(ValueError, match="all applicable model blocks"):
        evaluator._validate_batch_eligibility()

    unsupported.raw_config["judge_model"]["batch"] = True
    judge_only = Evaluator(
        MethodConfig.from_dict(unsupported.raw_config),
        DatasetConfig(dataset_name="medmemorybench"),
        output_dir=tmp_path / "judge_only", batch_api=True, verbose=False,
    )
    assert not judge_only.query_batch_enabled and judge_only.judge_batch_enabled
    judge_only._validate_batch_eligibility()

    supported = MethodConfig.from_dict({
        "method_name": "memfolio", "method_type": "baseline",
        "query_model": {"provider": "vertex", "batch": False},
        "judge_model": {"provider": "openrouter", "batch": True},
    })
    evaluator = Evaluator(
        supported, DatasetConfig(dataset_name="medmemorybench"),
        output_dir=tmp_path / "supported", batch_api=True,
        batch_gcs_uri="gs://ignored", verbose=False,
    )
    assert evaluator.batch_api and evaluator.judge_batch_enabled
    assert not evaluator.query_batch_enabled
    assert evaluator.batch_gcs_uri is None
    assert evaluator._batch_gcs_skipped
    evaluator._validate_batch_eligibility()

    vertex_build = MethodConfig.from_dict({
        "method_name": "memfolio", "method_type": "rag",
        "query_model": {"provider": "openai", "batch": False},
        "memorize_model": {"provider": "vertex", "batch": True},
        "judge_model": {"provider": "openai", "batch": False},
    })
    evaluator = Evaluator(
        vertex_build, DatasetConfig(dataset_name="medmemorybench"),
        output_dir=tmp_path / "vertex_build", batch_api=True,
        batch_gcs_uri="gs://private-build", verbose=False,
    )
    assert not evaluator.batch_api
    assert evaluator.memorize_batch_enabled
    assert evaluator.batch_gcs_uri is None
    with pytest.raises(ValueError, match="all applicable model blocks"):
        evaluator._validate_batch_eligibility()


def test_batch_setting_does_not_change_memory_semantics_but_changes_pending_manifest():
    from benchmarks.medmemorybench.checkpoint import compute_build_config_hash
    from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator

    dataset = DatasetConfig(dataset_name="medmemorybench")
    data = {
        "method_name": "memfolio", "method_type": "rag",
        "query_model": {"provider": "openai", "name": "gpt-5.1"},
        "memorize_model": {"provider": "openai", "name": "gpt-5.1", "batch": True},
    }
    before = MethodConfig.from_dict(data)
    data["memorize_model"]["batch"] = False
    after = MethodConfig.from_dict(data)
    assert compute_build_config_hash(before, dataset) == compute_build_config_hash(after, dataset)

    def manifest_hash(method):
        evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
        evaluator.method_config = method
        evaluator.dataset_config = dataset
        evaluator.execution_stage = "memory"
        evaluator._checkpoint_manager = None
        return evaluator._batch_manifest_config_hash()

    assert manifest_hash(before) != manifest_hash(after)


def test_safe_build_adapter_obeys_memorize_batch_not_query_or_judge():
    dataset = DatasetConfig(dataset_name="medmemorybench")
    data = {
        "method_name": "memfolio", "method_type": "rag",
        "query_model": {"provider": "openai", "name": "gpt-5.1", "batch": True},
        "memorize_model": {"provider": "openai", "name": "gpt-5.1", "batch": False},
        "judge_model": {"provider": "openai", "name": "gpt-5.1", "batch": True},
    }
    method = MethodConfig.from_dict(data)
    _, disabled = AgentManager.resolve_effective_init_params(
        method, dataset, batch_api=True
    )
    assert not disabled.get("vertex_batch_enabled", False)
    data["memorize_model"]["batch"] = True
    method = MethodConfig.from_dict(data)
    _, enabled = AgentManager.resolve_effective_init_params(
        method, dataset, batch_api=True
    )
    assert not enabled.get("vertex_batch_enabled", False)


@pytest.mark.parametrize(("provider", "tier", "base_url"), [
    ("openai", "flex", "https://api.openai.com/v1"),
    ("openai", "flex", "http://bifrost:8080/v1"),
    ("openrouter", "priority", "https://openrouter.ai/api/v1"),
])
def test_openai_compatible_tier_is_top_level_request(provider, tier, base_url):
    captured = {}
    client = object.__new__(OpenRouterClient if provider == "openrouter" else OpenAIClient)
    client.model = "openai/gpt-5.1" if provider == "openrouter" else "gpt-5.1"
    client.temperature, client.max_tokens, client.service_tier = 0.0, 100, tier
    client.reasoning_effort = client.think = None
    if provider == "openrouter":
        client.provider_routing = {"only": ["openai"]}
    client.client = SimpleNamespace(base_url=base_url, chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **params: captured.update(params) or SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        ))))
    client.chat([{"role": "user", "content": "hello"}])
    assert captured["service_tier"] == tier
    if provider == "openrouter":
        assert captured["extra_body"]["provider"] == {"only": ["openai"]}


def test_agent_runtime_forwards_query_and_memorize_tiers():
    config = MethodConfig.from_dict({
        "method_name": "test", "method_type": "baseline",
        "query_model": {"provider": "openai", "service_tier": "flex"},
        "memorize_model": {"provider": "openai", "service_tier": "fast"},
    })
    manager = object.__new__(AgentManager)
    manager._api_config = APIConfig(openai_api_key="test", openai_base_url="http://bifrost:8080/v1")
    assert manager._resolve_model_runtime(config.model)[2]["service_tier"] == "flex"
    assert manager._resolve_model_runtime(config.memorize_model)[2]["service_tier"] == "fast"
    assert manager._resolve_model_runtime(config.model)[1] == "http://bifrost:8080/v1"


@pytest.mark.parametrize(("provider", "tier"), [("openai", "flex"), ("openrouter", "fast")])
def test_judge_client_receives_resolved_tier_and_routing(monkeypatch, provider, tier):
    import utils.llm_client as clients
    captured = {}
    monkeypatch.setattr(clients, "create_llm_client", lambda **kwargs: captured.update(kwargs) or SimpleNamespace())
    method = MethodConfig.from_dict({"method_name": "test", "method_type": "baseline",
        "judge_model": {"provider": provider, "name": "gpt-5.1", "service_tier": tier,
                        "openrouter": {"provider": {"only": ["openai"]}}}})
    config = resolve_judge_model_config(method, APIConfig(judge_provider="vertex"))
    judge = LLMJudge(judge_config=config)
    judge._ensure_client()
    assert captured["provider"] == provider and captured["service_tier"] == tier
    assert captured.get("provider_routing") == ({"only": ["openai"]} if provider == "openrouter" else None)


def test_run_judge_snapshot_uses_resolved_yaml_without_secret():
    method = MethodConfig.from_dict({"method_name": "test", "method_type": "baseline",
        "judge_model": {"provider": "openrouter", "name": "openai/gpt-5.1",
                        "service_tier": "flex", "reasoning_effort": "low",
                        "api_key": "TOP-SECRET", "base_url": "https://openrouter.ai/api/v1",
                        "openrouter": {"provider": {"only": ["openai"]}}}})
    evaluator = object.__new__(Evaluator)
    evaluator.resolved_judge_model = resolve_judge_model_config(method, APIConfig(judge_provider="vertex"))
    snapshot = evaluator._judge_configuration()
    assert snapshot["provider"] == "openrouter"
    assert snapshot["service_tier"] == "flex"
    assert snapshot["reasoning_effort"] == "low"
    assert snapshot["max_completion_tokens"] == 500
    assert snapshot["mcd_max_completion_tokens"] == 2000
    assert snapshot["openrouter"]["provider"] == {"only": ["openai"]}
    assert "TOP-SECRET" not in str(snapshot)


@pytest.mark.parametrize("provider", ["anthropic", "vertex"])
def test_non_openai_client_does_not_receive_service_tier(monkeypatch, provider):
    import utils.llm_client as clients
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(clients, "AnthropicClient" if provider == "anthropic" else "GeminiVertexClient", FakeClient)
    clients.create_llm_client(provider=provider, model="test", service_tier="flex",
                              provider_routing={"only": ["openai"]})
    assert "service_tier" not in captured
    assert "provider_routing" not in captured


def test_judge_batch_hash_changes_with_tier_and_routing():
    from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator

    method = MethodConfig.from_dict({"method_name": "test", "method_type": "baseline",
        "judge_model": {"provider": "openrouter", "name": "openai/gpt-5.1",
                        "service_tier": "default"}})
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._batch_manifest_config_hash = lambda: "query-hash"
    evaluator.resolved_judge_model = resolve_judge_model_config(method, APIConfig())
    original = evaluator._judge_batch_config_hash()
    evaluator.resolved_judge_model.service_tier = "flex"
    changed_tier = evaluator._judge_batch_config_hash()
    evaluator.resolved_judge_model.openrouter_provider = {"only": ["openai"]}
    assert original != changed_tier != evaluator._judge_batch_config_hash()


def test_env_loads_all_judge_generation_settings(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join([
            "JUDGE_TEMPERATURE=0.25",
            "JUDGE_CLIENT_MAX_TOKENS=9000",
            "JUDGE_MAX_TOKENS=650",
            "JUDGE_MCD_MAX_TOKENS=2400",
            "JUDGE_REASONING_EFFORT=low",
            "JUDGE_SERVICE_TIER=flex",
        ]),
        encoding="utf-8",
    )
    for name in (
        "JUDGE_TEMPERATURE",
        "JUDGE_CLIENT_MAX_TOKENS",
        "JUDGE_MAX_TOKENS",
        "JUDGE_MCD_MAX_TOKENS",
        "JUDGE_REASONING_EFFORT",
        "JUDGE_SERVICE_TIER",
    ):
        monkeypatch.delenv(name, raising=False)

    config = load_env_config(env_path)

    assert config.get_judge_temperature() == 0.25
    assert config.get_judge_client_max_tokens() == 9000
    assert config.get_judge_max_tokens() == 650
    assert config.get_judge_max_tokens("multi_hop_clinical_deduction") == 2400
    assert config.get_judge_reasoning_effort() == "low"
    assert config.judge_service_tier == "flex"


def test_reasoning_effort_is_loaded_for_query_and_memorize_models():
    config = MethodConfig.from_dict({
        "method_name": "memfolio",
        "method_type": "agentic_memory",
        "model": {"name": "gpt-5.1", "reasoning_effort": "high"},
        "memorize_model": {"name": "gemini-2.5-flash", "reasoning_effort": 1024},
    })
    assert config.model.reasoning_effort == "high"
    assert config.memorize_model.reasoning_effort == 1024


def test_agent_manager_forwards_reasoning_effort():
    config = MethodConfig.from_dict({
        "method_name": "memfolio",
        "method_type": "baseline",
        "model": {"provider": "openai", "name": "gpt-5.1", "reasoning_effort": "high"},
    })
    manager = object.__new__(AgentManager)
    manager.method_config = config
    manager.dataset_config = DatasetConfig(dataset_name="medmemorybench")
    manager._api_config = APIConfig(openai_api_key="key")
    manager._batch_api = False
    manager._batch_gcs_uri = manager._batch_manifest_dir = None
    manager._batch_wait = False
    manager._batch_config_hash = ""
    manager._batch_progress_callback = None
    assert manager._build_agent_params("memfolio")["llm_client_kwargs"] == {
        "reasoning_effort": "high"
    }


def test_judge_uses_configured_realtime_and_batch_generation_settings():
    calls = []
    client = SimpleNamespace(
        chat=lambda **kwargs: calls.append(kwargs)
        or SimpleNamespace(content='{"is_correct": true}')
    )
    judge = LLMJudge(
        client=client,
        judge_temperature=0.15,
        judge_max_tokens=700,
        judge_mcd_max_tokens=2600,
    )
    judge._initialized = True
    judge._active_judge_provider = "openai"

    judge._call_llm("prompt")
    normal_payload = judge.prepare_batch_prompt(
        "state_update", "question", "output", "answer"
    )
    mcd_payload = judge.prepare_batch_prompt(
        "multi_hop_clinical_deduction", "question", "output", "answer"
    )

    assert calls[0]["temperature"] == 0.15
    assert calls[0]["max_tokens"] == 700
    assert normal_payload["temperature"] == 0.15
    assert normal_payload["max_tokens"] == 700
    assert mcd_payload["temperature"] == 0.15
    assert mcd_payload["max_tokens"] == 2600




def test_agent_manager_forwards_internal_llm_settings_from_yaml():
    method_config = MethodConfig.from_dict({
        "method_name": "memfolio",
        "method_type": "agentic_memory",
        "model": {"name": "gemini-test"},
        "agent_params": {
            "update_prompt_projection": "compact",
            "extraction_temperature": 0.11,
            "update_temperature": 0.12,
            "planner_temperature": 0.13,
            "planner_max_tokens": 1200,
        },
    })
    manager = object.__new__(AgentManager)
    manager.method_config = method_config
    manager.dataset_config = DatasetConfig(dataset_name="medmemorybench")
    manager._api_config = SimpleNamespace(openai_api_key="", openai_base_url="")
    manager._batch_api = False
    manager._batch_gcs_uri = None
    manager._batch_wait = False
    manager._batch_manifest_dir = None
    manager._batch_config_hash = ""
    manager._batch_progress_callback = None

    params = manager._build_agent_params("memfolio")

    assert params["update_prompt_projection"] == "compact"
    assert params["extraction_temperature"] == 0.11
    assert params["update_temperature"] == 0.12
    assert params["planner_temperature"] == 0.13
    assert params["planner_max_tokens"] == 1200


@pytest.mark.parametrize("temperature", [0.0, 0.4])
def test_explicit_temperature_is_not_replaced_by_client_default(temperature):
    from utils.llm_client import BaseGeminiClient

    client = object.__new__(BaseGeminiClient)
    client.temperature = 0.9
    client.max_tokens = 100
    client.model = "gemini-test"
    captured = {}

    class _Models:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                text="ok",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=0, candidates_token_count=0
                ),
            )

    client.client = SimpleNamespace(models=_Models())
    client._chat_once(
        [{"role": "user", "content": "hello"}],
        temperature=temperature,
    )

    assert captured["config"].temperature == temperature


def test_openrouter_environment_configuration(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "OPENROUTER_API_KEY=test-key\n"
        "OPENROUTER_BASE_URL=https://openrouter.example/api/v1\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)

    config = load_env_config(env_path)

    assert config.openrouter_api_key == "test-key"
    assert config.openrouter_base_url == "https://openrouter.example/api/v1"


def test_openrouter_factory_reuses_openai_client_logic(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)

    client = create_llm_client(provider="openrouter", model="openai/gpt-4o-mini")

    assert isinstance(client, OpenRouterClient)
    assert issubclass(OpenRouterClient, OpenAIClient)
    assert client.client.api_key == "test-key"
    assert str(client.client.base_url) == "https://openrouter.ai/api/v1/"


def test_openai_and_openrouter_reasoning_effort_request_mapping():
    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", refusal=None), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

    openai = object.__new__(OpenAIClient)
    openai.model, openai.temperature, openai.max_tokens = "gpt-5.1", 1.0, 10
    openai.reasoning_effort = "high"
    openai.client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    openai.chat([{"role": "user", "content": "hi"}])
    assert calls[-1]["reasoning_effort"] == "high"

    router = object.__new__(OpenRouterClient)
    router.model, router.temperature, router.max_tokens = "openai/gpt-5.1", 1.0, 10
    router.reasoning_effort = "low"
    router.provider_routing = router.service_tier = None
    router.client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    router.chat([{"role": "user", "content": "hi"}])
    assert calls[-1]["extra_body"]["reasoning"] == {"effort": "low"}


def test_nim_thinking_yaml_maps_to_bifrost_passthrough_fields():
    config = MethodConfig.from_dict({
        "method_name": "memfolio",
        "method_type": "agentic_memory",
        "model": {
            "provider": "openai",
            "name": "NIM/nvidia/nemotron-3.5-lightning-30b-a3b",
            "nim": {"enable_thinking": False, "reasoning_budget": 0},
        },
    })
    manager = object.__new__(AgentManager)
    manager.method_config = config
    manager.dataset_config = DatasetConfig(dataset_name="medmemorybench")
    manager._api_config = APIConfig(openai_api_key="key")
    manager._batch_api = False
    manager._batch_gcs_uri = manager._batch_manifest_dir = None
    manager._batch_wait = False
    manager._batch_config_hash = ""
    manager._batch_progress_callback = None

    assert manager._build_agent_params("memfolio")["llm_client_kwargs"] == {
        "nim_thinking_enabled": False,
        "nim_reasoning_budget": 0,
    }

    captured = {}
    client = object.__new__(OpenAIClient)
    client.model, client.temperature, client.max_tokens = config.model.name, 0.0, 100
    client.reasoning_effort = None
    client.nim_thinking_enabled = False
    client.nim_reasoning_budget = 0
    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: captured.update(kwargs) or SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content="9.8", refusal=None),
                        finish_reason="stop",
                    )],
                    usage=SimpleNamespace(prompt_tokens=4, completion_tokens=4),
                )
            )
        )
    )

    OpenAIClient.chat.__wrapped__(client, [{"role": "user", "content": "hello"}])

    assert captured["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_budget": 0,
    }
    assert captured["extra_headers"] == {
        "x-bf-passthrough-extra-params": "true",
    }


@pytest.mark.parametrize(
    ("nim", "message"),
    [
        (True, "model.nim must be a mapping"),
        ({"enable_thinking": "false"}, "model.nim.enable_thinking must be a boolean"),
        ({"reasoning_budget": 1.5}, "model.nim.reasoning_budget must be an integer"),
        ({"reasoning_budget": 32769}, "model.nim.reasoning_budget must be between -1 and 32768"),
    ],
)
def test_nim_yaml_options_validate_types_and_budget(nim, message):
    with pytest.raises(ValueError, match=message):
        MethodConfig.from_dict({
            "method_name": "memfolio",
            "method_type": "baseline",
            "model": {"name": "NIM/nvidia/nemotron-3.5-lightning-30b-a3b", "nim": nim},
        })


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens"])
def test_openai_reports_truncated_reasoning_response(finish_reason, caplog):
    response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content="Here is an unfinished analysis",
                refusal=None,
                reasoning="internal reasoning",
                reasoning_content="provider reasoning",
            ),
            finish_reason=finish_reason,
        )],
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=10),
    )
    client = object.__new__(OpenAIClient)
    client.model = "NIM/nvidia/nemotron-3.5-lightning-30b-a3b"
    client.temperature = 0.0
    client.max_tokens = 100
    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )

    caplog.set_level(logging.DEBUG, logger="utils.llm_client")
    with pytest.raises(TruncatedLLMResponseError) as exc_info:
        OpenAIClient.chat.__wrapped__(client, [{"role": "user", "content": "hello"}])
    assert exc_info.value.max_tokens == 100

    messages = " ".join(record.getMessage() for record in caplog.records)
    assert "finish_reason" in messages
    assert "max_tokens=100" in messages
    assert "visible_content_present=True" in messages
    assert "message.reasoning" in messages
    assert "message.reasoning_content" in messages


def test_anthropic_reasoning_effort_uses_output_config():
    calls = []

    class Messages:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(text="ok")],
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

    client = object.__new__(AnthropicClient)
    client.model, client.temperature, client.max_tokens = "claude-sonnet-4-20250514", 1.0, 10
    client.reasoning_effort = "medium"
    client.client = SimpleNamespace(messages=Messages())
    client.chat([{"role": "user", "content": "hi"}])
    assert calls[0]["output_config"] == {"effort": "medium"}


def test_agent_manager_forwards_openrouter_configuration():
    method_config = MethodConfig.from_dict({
        "method_name": "memfolio",
        "method_type": "baseline",
        "model": {
            "provider": "openrouter",
            "name": "openai/gpt-5.1",
            "openrouter": {
                "provider": {
                    "order": ["openai", "azure"],
                    "allow_fallbacks": False,
                },
                "service_tier": "priority",
            },
        },
    })
    manager = object.__new__(AgentManager)
    manager.method_config = method_config
    manager.dataset_config = DatasetConfig(dataset_name="medmemorybench")
    manager._api_config = APIConfig(
        openrouter_api_key="openrouter-key",
        openrouter_base_url="https://openrouter.example/api/v1",
    )
    manager._batch_api = False
    manager._batch_gcs_uri = None
    manager._batch_wait = False
    manager._batch_manifest_dir = None
    manager._batch_config_hash = ""
    manager._batch_progress_callback = None

    params = manager._build_agent_params("memfolio")

    assert params["provider"] == "openrouter"
    assert params["api_key"] == "openrouter-key"
    assert params["base_url"] == "https://openrouter.example/api/v1"
    assert params["llm_client_kwargs"] == {
        "provider_routing": {
            "order": ["openai", "azure"],
            "allow_fallbacks": False,
        },
        "service_tier": "priority",
    }








def test_batch_factory_selects_openrouter_transport(tmp_path):
    client = object.__new__(OpenRouterClient)
    client.model = "openai/gpt-4o"
    client.provider_routing = None
    client.service_tier = None
    client.client = SimpleNamespace(
        base_url="https://openrouter.ai/api/v1/",
        api_key="test-key",
    )

    batch_client = create_batch_client(
        client,
        gcs_uri="gs://ignored/value",
        manifest_path=tmp_path / "batch.json",
        wait=False,
    )

    assert isinstance(batch_client, OpenRouterBatchClient)


def test_openrouter_batch_ignores_gcs_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.evaluator.get_eval_logger",
        lambda *args, **kwargs: SimpleNamespace(info=lambda message: None),
    )
    monkeypatch.setattr(
        "src.evaluator.get_api_config",
        lambda: APIConfig(judge_provider="openai"),
    )
    evaluator = Evaluator(
        method_config=MethodConfig.from_dict({
            "method_name": "memfolio",
            "method_type": "baseline",
            "model": {"provider": "openrouter", "name": "openai/gpt-4o"},
        }),
        dataset_config=DatasetConfig(dataset_name="locomo"),
        output_dir=tmp_path,
        batch_api=True,
        batch_gcs_uri="gs://ignored/value",
    )

    assert evaluator.batch_api is True
    assert evaluator.batch_gcs_uri is None
    assert evaluator._batch_gcs_skipped is True


def test_openrouter_request_includes_provider_routing_and_service_tier():
    captured = {}
    client = object.__new__(OpenRouterClient)
    client.model = "openai/gpt-5.1"
    client.temperature = 0.2
    client.max_tokens = 500
    client.provider_routing = {
        "only": ["azure"],
        "allow_fallbacks": False,
    }
    client.service_tier = "flex"
    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: captured.update(kwargs) or SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content="ok", refusal=None),
                        finish_reason="stop",
                    )],
                    usage=SimpleNamespace(
                        prompt_tokens=4,
                        completion_tokens=5,
                        completion_tokens_details=SimpleNamespace(reasoning_tokens=3),
                    ),
                )
            )
        )
    )

    response = client.chat([{"role": "user", "content": "hello"}])

    assert response.content == "ok"
    assert captured["model"] == "openai/gpt-5.1"
    assert captured["extra_body"] == {
        "provider": {
            "only": ["azure"],
            "allow_fallbacks": False,
        },
    }
    assert captured["service_tier"] == "flex"
    assert (response.output_tokens, response.visible_output_tokens, response.thinking_tokens) == (5, 2, 3)


@pytest.mark.parametrize(
    ("openrouter", "message"),
    [
        ([], "model.openrouter must be a mapping"),
        ({"provider": "azure"}, "model.openrouter.provider must be a mapping"),
        ({"service_tier": 1}, "model.openrouter.service_tier must be a string"),
    ],
)
def test_openrouter_yaml_settings_validate_types(openrouter, message):
    with pytest.raises(ValueError, match=message):
        MethodConfig.from_dict({
            "method_name": "memfolio",
            "method_type": "baseline",
            "model": {
                "provider": "openrouter",
                "name": "openai/gpt-5.1",
                "openrouter": openrouter,
            },
        })


def test_openrouter_judge_uses_provider_defaults():
    config = APIConfig(
        openai_api_key="must-not-be-used",
        openrouter_api_key="openrouter-key",
        openrouter_base_url="https://openrouter.example/api/v1",
        judge_provider="openrouter",
    )

    assert config.get_judge_api_key() == "openrouter-key"
    assert config.get_judge_base_url() == "https://openrouter.example/api/v1"


def test_usage_breakdown_normalizes_gemini_and_aggregate_provider_schemas():
    assert extract_usage_token_counts({
        "promptTokenCount": 7,
        "candidatesTokenCount": 10,
        "thoughtsTokenCount": 6,
    }) == (7, 10, 4, 6)
    assert extract_usage_token_counts(
        SimpleNamespace(input_tokens=9, output_tokens=3)
    ) == (9, 3, 3, 0)


def test_extract_text_content_primitives():
    assert extract_text_content(None) == ""
    assert extract_text_content("") == ""
    assert extract_text_content("hello world") == "hello world"
    assert extract_text_content(123) == "123"


def test_extract_text_content_lists_and_parts():
    assert extract_text_content(["hello ", "world"]) == "hello world"
    assert extract_text_content([{"type": "text", "text": "hello "}]) == "hello "
    assert extract_text_content([{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]) == "hello world"
    assert extract_text_content([{"text": "just text"}]) == "just text"
    assert extract_text_content([{"content": "content field"}]) == "content field"

    # Ignore thinking/reasoning blocks
    assert extract_text_content([
        {"type": "thinking", "thinking": "Let me think deeply..."},
        {"type": "text", "text": "Here is the answer."},
    ]) == "Here is the answer."

    # Objects with text or content attributes
    part1 = SimpleNamespace(type="text", text="Part 1: ")
    part2 = SimpleNamespace(type="text", text="Part 2")
    part_think = SimpleNamespace(type="thinking", thinking="Ignore me")
    assert extract_text_content([part_think, part1, part2]) == "Part 1: Part 2"

    # Nested lists
    assert extract_text_content([["nested ", "list "], [{"type": "text", "text": "item"}]]) == "nested list item"


def test_extract_reasoning_content():
    msg = SimpleNamespace(reasoning_content="Direct reasoning")
    assert extract_reasoning_content(msg) == "Direct reasoning"

    msg2 = SimpleNamespace(content=[
        {"type": "thinking", "thinking": "Step 1 thinking..."},
        {"type": "text", "text": "Final answer"},
    ])
    assert extract_reasoning_content(msg2) == "Step 1 thinking..."


def test_llm_response_coerces_list_content():
    resp = LLMResponse(content=[{"type": "text", "text": "Answer text"}])  # type: ignore
    assert isinstance(resp.content, str)
    assert resp.content == "Answer text"


def test_agent_response_coerces_list_output():
    resp = AgentResponse(output=[{"type": "text", "text": "Output text"}])  # type: ignore
    assert isinstance(resp.output, str)
    assert resp.output == "Output text"


def test_openai_client_chat_handles_list_content():
    response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=[{"type": "text", "text": "Patient was diagnosed with influenza."}],
                refusal=None,
            ),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=15),
    )
    client = object.__new__(OpenAIClient)
    client.model = "gemini/gemini-3.5-flash-lite"
    client.temperature = 0.0
    client.max_tokens = 1000
    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )

    llm_resp = OpenAIClient.chat.__wrapped__(client, [{"role": "user", "content": "What is the diagnosis?"}])
    assert isinstance(llm_resp.content, str)
    assert llm_resp.content == "Patient was diagnosed with influenza."


def test_openai_client_chat_handles_empty_list_content_raises_retryable():
    response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=[{"type": "text", "text": "   "}],
                refusal=None,
            ),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=0),
    )
    client = object.__new__(OpenAIClient)
    client.model = "gemini/gemini-3.5-flash-lite"
    client.temperature = 0.0
    client.max_tokens = 1000
    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )

    with pytest.raises(EmptyLLMResponseError):
        OpenAIClient.chat.__wrapped__(client, [{"role": "user", "content": "hi"}])


def test_azure_openai_client_chat_handles_list_content():
    response = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=["Line 1\n", "Line 2"],
                refusal=None,
            ),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=15),
    )
    client = object.__new__(AzureOpenAIClient)
    client.model = "gpt-4o"
    client.deployment = "gpt-4o"
    client.temperature = 0.0
    client.max_tokens = 1000
    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )

    llm_resp = AzureOpenAIClient.chat.__wrapped__(client, [{"role": "user", "content": "hi"}])
    assert isinstance(llm_resp.content, str)
    assert llm_resp.content == "Line 1\nLine 2"


def test_anthropic_client_chat_handles_thinking_and_text_blocks():
    response = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="Thinking about query..."),
            SimpleNamespace(type="text", text="The answer is 42."),
        ],
        usage=SimpleNamespace(input_tokens=10, output_tokens=20),
    )
    client = object.__new__(AnthropicClient)
    client.model = "claude-3-7-sonnet-20250219"
    client.temperature = 1.0
    client.max_tokens = 1000
    client.client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **kwargs: response)
    )

    llm_resp = AnthropicClient.chat.__wrapped__(client, [{"role": "user", "content": "hi"}])
    assert isinstance(llm_resp.content, str)
    assert llm_resp.content == "The answer is 42."
