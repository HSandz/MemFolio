"""LoCoMo evaluation correctness regressions."""

import json
from pathlib import Path
from benchmarks.locomo.dataset import normalize_locomo_timestamp
from metrics.locomo_metrics import LoCoMoF1Metric
from methods.memfolio.schemas import Episode
from methods.memfolio.temporal import parse_stored_date, parse_temporal_query
from src.result import EvaluationReport, ResultCollector, _efficiency_with_timing_semantics

def test_official_f1_has_no_substring_or_negation_boost():
    metric = LoCoMoF1Metric()
    numeric = metric.compute("numeric", "single_hop", "It was 2023.", ["2"], category=4)
    negated = metric.compute("negated", "single_hop", "The evidence does not say beach.", ["beach"], category=4)

    assert numeric.score == 0.0
    assert negated.score < 0.5
    assert negated.details["enhanced_f1"] < 0.5

def test_official_multihop_and_open_domain_rules():
    metric = LoCoMoF1Metric()

    assert metric.compute("multi", "multi_hop", "red, blue", ["blue, red"], category=1).score == 1.0
    assert metric.compute("open", "open_domain", "yes", ["yes; explanation"], category=3).score == 1.0

def test_timestamp_normalization_enables_generic_temporal_parsing():
    recorded_at = normalize_locomo_timestamp("1:56 pm on 8 May, 2023")

    assert recorded_at == "2023-05-08T13:56:00"
    assert normalize_locomo_timestamp("12:09 am on 13 September, 2023") == "2023-09-13T00:09:00"
    assert normalize_locomo_timestamp("not a timestamp") is None
    episode = Episode("E", "ctx", 1, 0, None, recorded_at, [], "primary_user", "", "")
    assert parse_stored_date(episode.recorded_at).isoformat() == "2023-05-08"

def test_efficiency_prefers_explicit_end_to_end_stage_time():
    report = EvaluationReport(
        method_name="memfolio", model_name="test", dataset_name="locomo",
        start_time="", end_time="", duration_seconds=0.0, summary={"efficiency": {}},
        metadata={"stage_usage": {
            "retrieval_preparation": {
                "usage": {"wall_time": 30.0},
                "end_to_end_wall_time_seconds": 42.0,
            },
            "answer_generation": {}, "judge": {}, "batch_stages": [{}],
        }},
    )

    assert _efficiency_with_timing_semantics(report)["stage_wall_time_seconds"]["retrieval_preparation"] == 42.0

def test_legacy_locomo_chunk_metrics_remain_serialized(tmp_path):
    report = EvaluationReport(
        method_name="memfolio", model_name="test", dataset_name="locomo",
        start_time="", end_time="", duration_seconds=0.0, summary={}, metadata={},
    )
    logs = [{
        "unit_id": 0,
        "context_id": "conv-26",
        "build_result": {"method": "memfolio", "chunk_count": 4},
    }]

    _, memory_build_path, _ = ResultCollector().save_reports(
        report, tmp_path, logs, include_result=False,
        include_query_answer=False, use_method_subdir=False,
    )
    build_data = json.loads(Path(memory_build_path).read_text(encoding="utf-8"))

    assert build_data["units"][0]["chunk_count"] == 4

def test_month_name_temporal_dates_are_complete_and_generic():
    for question in (
        "What happened on October 13, 2023?",
        "What happened on 13 October 2023?",
        "What happened on Oct 13, 2023?",
    ):
        assert parse_temporal_query(question).target_date.isoformat() == "2023-10-13"
    assert parse_temporal_query("What happened in October?") is None
    assert parse_temporal_query("What happened on October 13?") is None
