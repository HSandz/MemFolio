"""Focused offline regressions for LoCoMo lifecycle and data fidelity."""

from types import SimpleNamespace

from metrics.locomo_metrics import (
    compute_conservative_enhanced_f1,
    compute_official_locomo_f1,
)
from src.agent import AgentManager
from src.config import DatasetConfig, EmbeddingConfig, MethodConfig, ModelConfig
from src.embedding_resolution import resolve_embedding_for_dataset












def test_every_advertised_adapter_has_import_target():
    import importlib.util
    for method, (module, class_name) in AgentManager.SUPPORTED_METHODS.items():
        assert importlib.util.find_spec(module) is not None
        assert class_name
    assert "mem1" not in AgentManager.SUPPORTED_METHODS
    assert "q2q" not in AgentManager.SUPPORTED_METHODS

def test_official_f1_is_not_modified_by_enhanced_diagnostic():
    prediction = "Caroline enjoys pottery very much"
    answer = "pottery"
    official = compute_official_locomo_f1(prediction, answer, category=4)
    enhanced = compute_conservative_enhanced_f1(prediction, answer)
    assert official < 0.5
    assert enhanced >= 0.5
    assert compute_official_locomo_f1(prediction, answer, category=4) == official
