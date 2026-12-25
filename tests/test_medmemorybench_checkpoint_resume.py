from pathlib import Path

import pytest

from benchmarks.medmemorybench.checkpoint import (
    MedMemoryBenchCheckpointManager, compute_build_config_hash,
    compute_memory_query_compatibility_hash, compute_query_config_hash,
)
from metrics.base import MetricResult
from src.config import DatasetConfig, MethodConfig


def test_judge_tier_changes_evaluation_identity_but_not_memory_hash():
    method = MethodConfig.from_dict({"method_name": "memfolio", "method_type": "rag",
        "query_model": {"provider": "openai", "name": "gpt-5.1"},
        "judge_model": {"provider": "openrouter", "name": "openai/gpt-5.1",
                        "service_tier": "default"}})
    dataset = DatasetConfig(dataset_name="medmemorybench")
    before = (compute_build_config_hash(method, dataset),
              compute_memory_query_compatibility_hash(method, dataset),
              compute_query_config_hash(method, dataset))
    method.raw_config["judge_model"]["service_tier"] = "flex"
    after = (compute_build_config_hash(method, dataset),
             compute_memory_query_compatibility_hash(method, dataset),
             compute_query_config_hash(method, dataset))
    assert before[:2] == after[:2]
    assert before[2] != after[2]


def test_metric_result_round_trip_preserves_retrieval_and_usage():
    original = MetricResult(
        query_id="q1",
        query_type="exact",
        score=0.75,
        is_correct=True,
        model_output="answer",
        expected_answer="expected",
        question="question",
        details={"execution_usage": {"answer": {"total_tokens": 12}}},
        memory_construction_time=1.25,
        query_time=2.5,
        retrieved_memories=[{"memory_id": "m1", "memory": "evidence"}],
        retrieved_count=1,
    )
    assert MetricResult.from_dict(original.to_dict()).to_dict() == original.to_dict()


def test_completed_query_is_write_through_durable(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    manager.create(total_personas=1, total_queries=1, evaluation_mode="independent")
    manager.mark_query_completed(
        "q1",
        MetricResult(
            "q1", "exact", 1.0, True, "a", "a",
            details={"execution_usage": {"answer": {"total_tokens": 3}}},
        ).to_dict(),
        persona_id=1,
    )

    assert manager.result_journal_path.is_file()
    restored = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    checkpoint = restored.load()
    assert checkpoint is not None
    assert restored.is_query_completed("q1", persona_id=1)


def test_result_journal_newer_than_checkpoint_and_truncated_tail_recover(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    manager.create(total_personas=1, total_queries=3, evaluation_mode="independent")
    manager.mark_query_completed("q1", MetricResult("q1", "exact", 1.0, True, "a", "a").to_dict(), persona_id=1)
    manager.mark_query_completed("q2", MetricResult("q2", "exact", 1.0, True, "b", "b").to_dict(), persona_id=1)
    # The journal is durable even if compact checkpoint metadata is stale.
    manager.checkpoint_path.write_text(manager.checkpoint_path.read_text(encoding="utf-8"), encoding="utf-8")
    with manager.result_journal_path.open("a", encoding="utf-8") as handle:
        handle.write('{"persona_id":"1","result":')
    restored = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    restored.load()
    assert restored.is_query_completed("q1", persona_id=1)
    assert restored.is_query_completed("q2", persona_id=1)
    assert not restored.is_query_completed("q3", persona_id=1)


def test_append_after_truncated_result_tail_keeps_new_records_recoverable(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    manager.create(1, 3, "independent")
    manager.mark_query_completed(
        "q1", MetricResult("q1", "exact", 1.0, True, "a", "a").to_dict(), persona_id=1
    )
    with manager.result_journal_path.open("ab") as handle:
        handle.write(b'{"persona_id":"1","result":')
    manager.mark_query_completed(
        "q2", MetricResult("q2", "exact", 1.0, True, "b", "b").to_dict(), persona_id=1
    )
    restored = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    assert restored.load() is not None
    assert restored.is_query_completed("q1", persona_id=1)
    assert restored.is_query_completed("q2", persona_id=1)
    assert list(manager.result_journal_path.parent.glob("results.jsonl.invalid-tail.*"))


@pytest.mark.parametrize("completed_count", [1, 24, 25, 26])
def test_query_progress_boundaries_recover_all_durable_results(
    tmp_path: Path, completed_count: int
):
    manager = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    manager.create(1, 30, "independent")
    for index in range(completed_count):
        query_id = f"q{index + 1}"
        manager.mark_query_completed(
            query_id,
            MetricResult(query_id, "exact", 1.0, True, "a", "a").to_dict(),
            persona_id=1,
        )
    restored = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    assert restored.load() is not None
    assert restored.get_resume_info()["completed_queries"] == completed_count
    assert all(
        restored.is_query_completed(f"q{index + 1}", persona_id=1)
        for index in range(completed_count)
    )


def test_query_checkpoint_records_hash_kind_and_version(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager(
        "method", "model", tmp_path, config_hash="query-hash", config_hash_kind="query"
    )
    checkpoint = manager.create(1, 0, "independent")
    assert checkpoint.config_hash_kind == "query"
    assert checkpoint.config_hash_version == 2


def test_incompatible_legacy_query_hash_is_preserved_for_manual_migration(tmp_path: Path):
    legacy = MedMemoryBenchCheckpointManager(
        "method", "model", tmp_path, config_hash="old-build-hash", config_hash_kind="build"
    )
    legacy.create(1, 1, "independent")
    path = legacy.checkpoint_path
    current = MedMemoryBenchCheckpointManager(
        "method", "model", tmp_path, config_hash="new-query-hash", config_hash_kind="query"
    )
    assert current.load() is not None
    assert not current.validate_config()
    assert path.is_file()


def test_repeated_load_resume_cycles_remain_idempotent(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    manager.create(1, 2, "independent")
    result = MetricResult("q1", "exact", 1.0, True, "a", "a").to_dict()
    manager.mark_query_completed("q1", result, persona_id=1)
    for _ in range(3):
        manager = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
        assert manager.load() is not None
        manager.mark_query_completed("q1", result, persona_id=1)
    restored = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    assert restored.load() is not None
    assert restored.get_resume_info()["completed_queries"] == 1
    assert len(restored.get_usage_ledger()) == 0
