"""Regression checks for config ownership and concise benchmark configs."""

import copy

import pytest

from src.config import ConfigLoader, DatasetConfig
from metrics import MetricResult, MetricsAggregator, MetricsCalculator
from benchmarks.medmemorybench.evaluator import _medmemorybench_paper_avg
from utils.json_artifacts import score_summary


@pytest.mark.parametrize("overrides", [
    {},
    {"inject_noise": True},
    {"persona_ids": [1]},
    {"persona_ids": [1], "prompt_protocol": "neutral"},
    {"persona_ids": [1], "inject_noise": True},
    {"persona_ids": [1], "inject_noise": True, "max_sessions_per_persona": 50},
])
def test_dataset_defaults_and_explicit_protocol_choices_load(overrides):
    raw = copy.deepcopy(ConfigLoader().load_dataset_config("medmemorybench").raw_config)
    raw["evaluation"].update(overrides)
    config = DatasetConfig.from_dict(raw)
    assert config.evaluation_mode == "independent"
    assert config.evaluation_interval == 10
    assert config.save_intermediate is True
    assert config.save_retrieved_context is True
    assert config.inject_noise == overrides.get("inject_noise", False)
    assert config.prompt_protocol == overrides.get("prompt_protocol", "type_aware")
    assert config.persona_ids == overrides.get("persona_ids", list(range(1, 21)))
    assert config.max_sessions_per_persona == overrides.get("max_sessions_per_persona")


def test_medmemorybench_configs_use_original_primary_eem_and_mq_metrics():
    config = ConfigLoader().load_dataset_config("medmemorybench")
    metrics = {entry["name"]: entry["metric"] for entry in config.raw_config["query_types"]}
    assert metrics["entity_exact_match"] == "string_contain"
    assert metrics["multiple_choice"] == "option_match"

    calculator = MetricsCalculator(judge_model=None)
    eem = calculator.compute("eem", "entity_exact_match", "Patient takes 5 mg", ["5 mg"])
    assert eem.details["metric"] == "string_contain" and eem.is_correct and eem.score == 1
    assert calculator.prepare_batch("eem", "entity_exact_match", "5 mg", ["5 mg"]) is None
    assert "eem_judge" not in calculator._metric_instances

    correct = [{"content": "B. option", "is_correct": True},
               {"content": "D. option", "is_correct": True}]
    for output, expected in (("B, D", True), ("B", False), ("B, D, E", False)):
        result = calculator.compute(
            "mq", "multiple_choice", output, [], answers_data=correct,
        )
        assert result.details["metric"] == "option_match"
        assert result.is_correct is expected and result.score == float(expected)


def test_medmemorybench_paper_average_is_six_type_macro_only():
    names = (
        "entity_exact_match", "temporal_localization", "state_update",
        "multiple_choice", "inference_generation", "multi_hop_clinical_deduction",
    )
    aggregator = MetricsAggregator()
    for index, name in enumerate(names):
        count = index + 1
        for item in range(count):
            aggregator.add_result(MetricResult(
                query_id=f"{name}-{item}", query_type=name,
                score=1.0 if item == 0 else 0.0, is_correct=item == 0,
                model_output="", expected_answer="",
            ))
    summary = aggregator.get_summary()
    paper_avg = _medmemorybench_paper_avg(summary)
    assert summary["overall_accuracy"] != paper_avg
    assert paper_avg == sum(summary["by_type"][name]["accuracy"] for name in names) / 6
    assert score_summary({**summary, "paper_avg": paper_avg})["paper_avg"] == paper_avg
    del summary["by_type"][names[-1]]
    assert _medmemorybench_paper_avg(summary) is None
