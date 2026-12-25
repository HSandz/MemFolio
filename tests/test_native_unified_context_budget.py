from types import SimpleNamespace

import pytest

from benchmarks.locomo.native_unified.context_budget import resolve_context_budget
from src.config import ConfigLoader


def test_context_budget_defaults_to_8192():
    method = SimpleNamespace(raw_config={})

    assert resolve_context_budget(method) == 8192


def test_method_context_budget_override_is_used():
    method = SimpleNamespace(raw_config={"native_unified": {"context_budget_tokens": 16384}})

    assert resolve_context_budget(method) == 16384


@pytest.mark.parametrize("value", [0, -1, True, "bad"])
def test_context_budget_rejects_invalid_values(value):
    method = SimpleNamespace(raw_config={"native_unified": {"context_budget_tokens": value}})

    with pytest.raises(ValueError, match="positive integer"):
        resolve_context_budget(method)


def test_supported_method_configs_preserve_their_explicit_budgets():
    loader = ConfigLoader()
    for name in loader.list_method_configs():
        config = loader.load_method_config(name)
        assert config.raw_config["native_unified"]["context_budget_tokens"] == 8192
        assert resolve_context_budget(config) == 8192
