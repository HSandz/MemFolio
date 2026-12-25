"""Tests for forced session-level MedMemoryBench resume."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.base import EvaluationUnit
from benchmarks.medmemorybench.checkpoint import MedMemoryBenchCheckpointManager
from benchmarks.medmemorybench.dataset import MedSession
from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator
from methods.base import MemoryBuildResult

def _manager(tmp_path: Path, config_hash: str) -> MedMemoryBenchCheckpointManager:
    return MedMemoryBenchCheckpointManager(
        method_name="method",
        model_name="model",
        checkpoint_dir=tmp_path,
        config_hash=config_hash,
    )

def test_start_persona_can_preserve_injected_session_progress(tmp_path: Path):
    manager = _manager(tmp_path, "hash")
    manager.create(total_personas=1, total_queries=2, evaluation_mode="independent")
    manager.start_persona(1)
    manager.mark_session_injected(11)

    manager.start_persona(1, preserve_progress=True)

    assert manager.is_session_injected(11, persona_id=1) is True
    assert manager.get_resume_info()["current_persona_injected_sessions"] == 1

def test_force_resume_accepts_and_adopts_changed_config(tmp_path: Path):
    original = _manager(tmp_path, "old-hash")
    original.create(total_personas=1, total_queries=2, evaluation_mode="independent")
    original.start_persona(1)
    original.mark_session_injected(11)

    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = _manager(tmp_path, "new-hash")
    evaluator.execution_stage = "all"
    evaluator.force_resume = True
    evaluator._force_resume_persona_id = None
    evaluator._load_checkpoint_results = lambda: None
    evaluator._log = lambda *args, **kwargs: None

    assert evaluator._try_resume_from_checkpoint() is True
    assert evaluator._force_resume_persona_id == 1
    assert evaluator._checkpoint_manager.validate_config() is True
    assert evaluator._checkpoint_manager.is_session_injected(11, persona_id=1) is True
    assert evaluator._checkpoint_manager.get_resume_info()["active_session_id"] is None

def test_force_resume_rejects_ambiguous_persistent_backend_session(tmp_path: Path):
    original = _manager(tmp_path, "hash")
    original.create(total_personas=1, total_queries=0, evaluation_mode="independent")
    original.start_persona(1)
    original.mark_session_started(12, unit_id=1)

    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(method_name="method")
    evaluator._checkpoint_manager = _manager(tmp_path, "hash")
    evaluator.force_resume = True
    evaluator._load_checkpoint_results = lambda: None
    evaluator._log = lambda *args, **kwargs: None

    with pytest.raises(RuntimeError, match="may already have committed"):
        evaluator._try_resume_from_checkpoint()

    assert evaluator._checkpoint_manager.get_resume_info()["active_session_id"] == 12


def test_force_resume_skips_recorded_sessions_and_injects_the_rest(tmp_path: Path):
    manager = _manager(tmp_path, "hash")
    manager.create(total_personas=1, total_queries=0, evaluation_mode="independent")
    manager.start_persona(1)
    manager.mark_session_injected(11)

    injected_messages = []
    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.force_resume = True
    evaluator.method_config = SimpleNamespace(method_name="test", model=None)
    evaluator.dry_run = False
    evaluator.batch_api = False
    evaluator._checkpoint_manager = manager
    evaluator._memory_build_logs = []
    evaluator._deferred_judges = []
    evaluator._log = lambda *args, **kwargs: None
    evaluator.prompt_manager = SimpleNamespace(
        format_memorize=lambda context, timestamp: context
    )

    def send_message(**kwargs):
        injected_messages.append(kwargs["message"])
        return MemoryBuildResult(method="test")

    evaluator.agent_manager = SimpleNamespace(send_message=send_message)
    unit = EvaluationUnit(
        unit_id=1,
        context_id=1,
        sessions_to_inject=[
            MedSession(session_id=11, content="session eleven"),
            MedSession(session_id=12, content="session twelve"),
        ],
        queries_to_evaluate=[],
    )

    assert evaluator._evaluate_unit_with_checkpoint(unit) == []
    assert len(injected_messages) == 1
    assert "session twelve" in injected_messages[0]
    assert manager.is_session_injected(12, persona_id=1) is True

def test_corrupted_primary_recovers_previous_good_checkpoint(tmp_path: Path):
    manager = _manager(tmp_path, "hash")
    manager.create(total_personas=1, total_queries=2, evaluation_mode="independent")
    manager.start_persona(1)
    manager.mark_session_injected(11)
    manager.mark_session_started(12, unit_id=1)
    manager.checkpoint_path.write_text("{corrupted", encoding="utf-8")

    recovered = _manager(tmp_path, "hash")
    checkpoint = recovered.load()

    assert checkpoint is not None
    assert recovered.recovered_from_backup is True
    assert recovered.is_session_injected(11, persona_id=1) is True
    assert recovered.is_session_injected(12, persona_id=1) is False
    assert recovered.get_resume_info()["active_session_id"] is None

def test_integrity_mismatch_recovers_previous_good_checkpoint(tmp_path: Path):
    manager = _manager(tmp_path, "hash")
    manager.create(total_personas=1, total_queries=2, evaluation_mode="independent")
    manager.start_persona(1)
    payload = json.loads(manager.checkpoint_path.read_text(encoding="utf-8"))
    payload["completed_query_count"] = 999
    manager.checkpoint_path.write_text(json.dumps(payload), encoding="utf-8")

    recovered = _manager(tmp_path, "hash")
    checkpoint = recovered.load()

    assert checkpoint is not None
    assert recovered.recovered_from_backup is True
    assert recovered.get_resume_info()["completed_queries"] == 0

def test_query_results_flush_in_bounded_batches(tmp_path: Path):
    manager = _manager(tmp_path, "hash")
    manager.create(total_personas=1, total_queries=26, evaluation_mode="independent")
    manager.start_persona(1)

    save_calls = []
    original_save = manager.save

    def count_saves():
        save_calls.append(True)
        original_save()

    manager.save = count_saves
    for index in range(26):
        manager.mark_query_completed(
            f"q-{index}", {"query_id": f"q-{index}"}, persona_id=1,
        )

    assert len(save_calls) == 1
    assert manager.is_query_completed("q-25", persona_id=1) is True
    payload = json.loads(manager.checkpoint_path.read_text(encoding="utf-8"))
    assert len(payload["completed_results"].get("1", [])) == 25
    journal_records = [json.loads(line) for line in manager.result_journal_path.read_text().splitlines()]
    assert len(journal_records) == 26
    assert all(record["digest"] for record in journal_records)

    manager.flush_query_progress(force=True)
    assert len(save_calls) == 2
    resumed = _manager(tmp_path, "hash")
    assert resumed.load() is not None
    assert resumed.get_resume_info()["completed_queries"] == 26
    assert resumed.is_query_completed("q-25", persona_id=1) is True

    with manager.result_journal_path.open("a", encoding="utf-8") as handle:
        handle.write('{"incomplete":')
    recovered = _manager(tmp_path, "hash")
    assert recovered.load() is not None
    assert recovered.get_resume_info()["completed_queries"] == 26

def test_unfinished_session_marker_is_rolled_back_for_retry(tmp_path: Path):
    manager = _manager(tmp_path, "hash")
    manager.create(total_personas=1, total_queries=2, evaluation_mode="independent")
    manager.start_persona(1)
    manager.mark_session_injected(11)
    manager.mark_session_started(12, unit_id=1)

    resumed = _manager(tmp_path, "hash")
    assert resumed.load() is not None
    rollback = resumed.rollback_incomplete_session()

    assert rollback["session_id"] == 12
    assert rollback["unit_id"] == 1
    assert resumed.is_session_injected(11, persona_id=1) is True
    assert resumed.is_session_injected(12, persona_id=1) is False
    assert resumed.get_resume_info()["active_session_id"] is None

def test_interrupt_during_memory_build_leaves_retry_marker(tmp_path: Path):
    manager = _manager(tmp_path, "hash")
    manager.create(total_personas=1, total_queries=0, evaluation_mode="independent")
    manager.start_persona(1)

    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.force_resume = False
    evaluator.dry_run = False
    evaluator.batch_api = False
    evaluator._checkpoint_manager = manager
    evaluator._memory_build_logs = []
    evaluator._deferred_judges = []
    evaluator._log = lambda *args, **kwargs: None
    evaluator.prompt_manager = SimpleNamespace(
        format_memorize=lambda context, timestamp: context
    )
    evaluator.agent_manager = SimpleNamespace(
        send_message=lambda **kwargs: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    unit = EvaluationUnit(
        unit_id=1,
        context_id=1,
        sessions_to_inject=[MedSession(session_id=12, content="session twelve")],
        queries_to_evaluate=[],
    )

    with pytest.raises(KeyboardInterrupt):
        evaluator._evaluate_unit_with_checkpoint(unit)

    assert manager.get_resume_info()["active_session_id"] == 12
    assert manager.get_resume_info()["active_unit_id"] == 1
