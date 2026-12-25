"""Canonical LoCoMo evaluation entry point."""

from pathlib import Path

from src.evaluator import register_evaluator
from .native_unified.evaluator import NativeUnifiedLoCoMoEvaluator


@register_evaluator("locomo")
def evaluate_locomo(method_config, dataset_config, output_dir: Path, **kwargs):
    """Run every supported method through the benchmark-owned reader and judge."""
    if dataset_config.raw_config.get("evaluation", {}).get("locomo_protocol") != "official_shared_reader":
        raise ValueError("LoCoMo requires the canonical locomo.yaml protocol")
    return NativeUnifiedLoCoMoEvaluator(
        method_config, dataset_config, output_dir, **kwargs,
    ).evaluate()
