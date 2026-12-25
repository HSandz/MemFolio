import json
import hashlib
import copy
import threading
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.medmemorybench.checkpoint import MedMemoryBenchCheckpointManager
from benchmarks.medmemorybench.checkpoint import (
    compute_build_config_hash,
    compute_memory_query_compatibility_hash,
    compute_query_config_hash,
    is_manifest_query_compatible,
)
from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator
from benchmarks.medmemorybench.dataset import MedSession
from benchmarks.base import EvaluationUnit
from metrics.base import MetricResult
from metrics import MetricsAggregator
from methods.base import MemoryBuildResult
from src.evaluator import DATASET_EVALUATOR_REGISTRY, Evaluator
from src.config import MethodConfig, DatasetConfig
from src.result import EvaluationReport, ResultCollector
from utils.llm_client import LLMResponse, get_usage_tracker
from utils.vertex_batch import (
    BatchChatRequest,
    BatchChatResponse,
    VertexBatchClient,
    VertexBatchError,
    VertexBatchPending,
)
from utils.json_artifacts import atomic_dump_json


def _normalize_artifact_value(value):
    """Strip only runtime timestamps and mtimes from persisted artifact JSON."""
    if isinstance(value, dict):
        return {
            key: _normalize_artifact_value(item)
            for key, item in value.items()
            if key not in {"measured_at", "mtime_ns"}
        }
    if isinstance(value, list):
        return [_normalize_artifact_value(item) for item in value]
    return value


def _normalized_artifact(path: Path):
    return _normalize_artifact_value(json.loads(path.read_text(encoding="utf-8")))


def test_usage_ledger_is_exactly_once_and_survives_restart(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    payload = {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5}
    assert manager.record_usage("query:1:0:q1:answer", phase="query", operation="answer", usage=payload)
    assert not manager.record_usage("query:1:0:q1:answer", phase="query", operation="answer", usage=payload)
    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    assert [r["operation_id"] for r in restored.get_usage_ledger()] == ["query:1:0:q1:answer"]


def test_report_usage_does_not_add_tracker_rows_already_committed_to_ledger(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    usage = {
        "query_phase": {
            "input_tokens": 4, "output_tokens": 2, "total_tokens": 6,
            "call_count": 1, "attempted_calls": 1,
        },
        "operations": {"query": {"query.answer_realtime": {
            "input_tokens": 4, "output_tokens": 2, "total_tokens": 6,
            "call_count": 1, "attempted_calls": 1,
        }}},
    }
    manager.record_usage(
        "query:1:0:q1:answer", phase="query", operation="answer", usage=usage,
    )
    tracker = get_usage_tracker()
    tracker.reset()
    with tracker.phase("query"), tracker.scope("query.answer_realtime"):
        tracker.record(LLMResponse("same", input_tokens=4, output_tokens=2))
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    report = evaluator._ledger_usage_report()
    assert report["query_phase"]["input_tokens"] == 4
    assert report["query_phase"]["output_tokens"] == 2


def test_batch_response_usage_counts_one_successful_attempt_with_provider_latency():
    response = SimpleNamespace(
        input_tokens=7, output_tokens=3, visible_output_tokens=2,
        thinking_tokens=1, duration_seconds=1.25,
        per_request_latency_available=True,
        provider_cached_input_tokens=4,
        provider_cache_write_tokens=2,
    )
    usage = MedMemoryBenchEvaluator._batch_response_usage(response, transport="batch")
    assert usage["call_count"] == 1
    assert usage["successful_calls"] == 1
    assert usage["attempted_calls"] == 1
    assert usage["operation_count"] == 1
    assert usage["total_latency"] == 1.25
    assert usage["per_request_latency_available"] is True
    assert usage["provider_cached_input_tokens"] == 4
    assert usage["provider_cache_write_tokens"] == 2


def test_remote_batch_usage_does_not_claim_per_request_latency():
    response = SimpleNamespace(
        input_tokens=7,
        output_tokens=3,
        duration_seconds=99.0,
        per_request_latency_available=False,
    )
    usage = MedMemoryBenchEvaluator._batch_response_usage(
        response, transport="batch"
    )
    assert usage["duration_seconds"] is None
    assert usage["per_request_latency_available"] is False
    assert usage["total_latency"] == 0.0


def test_memfolio_query_compatibility_allows_persona_subset():
    method = SimpleNamespace(
        method_name="memfolio",
        method_type="agentic_memory",
        embedding=None,
        build_config={"memfolio_semantic_version": "2.9"},
    )
    common = {
        "dataset_name": "medmemorybench",
        "language": "en",
        "data_root_dir": "data/MedMemoryBench_EN",
        "data_files": {"sessions": "sessions.json", "queries": "queries.json"},
        "evaluation_mode": "independent",
        "max_personas": None,
        "max_sessions_per_persona": None,
        "evaluation_interval": 10,
        "inject_noise": False,
    }
    all_personas = SimpleNamespace(**common, persona_ids=list(range(1, 11)))
    one_persona = SimpleNamespace(**common, persona_ids=[1])

    assert compute_memory_query_compatibility_hash(
        method, all_personas
    ) == compute_memory_query_compatibility_hash(method, one_persona)


def test_memfolio_query_compatibility_reads_legacy_redacted_budget(
    tmp_path: Path,
):
    from src.config import ConfigLoader

    loader = ConfigLoader()
    method = loader.load_method_config("memfolio_qwen_medical")
    full_dataset = loader.load_dataset_config("medmemorybench")
    persona_raw = copy.deepcopy(full_dataset.raw_config)
    persona_raw["evaluation"]["persona_ids"] = [1]
    persona_dataset = DatasetConfig.from_dict(persona_raw)
    compatibility_hash = compute_memory_query_compatibility_hash(
        method, full_dataset
    )

    method_snapshot = asdict(method)
    method_snapshot["raw_config"] = copy.deepcopy(method.raw_config)
    method_snapshot["raw_config"]["retrieval_config"][
        "raw_evidence_per_session_token_budget"
    ] = "<redacted>"
    dataset_snapshot = asdict(full_dataset)
    memory_dir = tmp_path / "run" / "memory"
    memory_dir.mkdir(parents=True)
    manifest_path = memory_dir / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    (memory_dir.parent / "run_config.json").write_text(json.dumps({
        "method_config": method_snapshot,
        "dataset_config": dataset_snapshot,
    }), encoding="utf-8")

    assert is_manifest_query_compatible(
        {"retrieval_compatibility_hash": compatibility_hash},
        method,
        persona_dataset,
        manifest_path,
    )


def test_query_report_publishes_available_source_memory_build_logs(tmp_path: Path):
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.execution_stage = "query"
    evaluator.output_dir = tmp_path
    evaluator.run_scoped_output = False
    evaluator._checkpoint_manager = None
    evaluator._build_report = lambda *_args: SimpleNamespace(metadata={})
    evaluator._combined_memory_build_logs = lambda: [{"context_id": 1, "unit_id": 0}]
    evaluator._log = lambda *args, **kwargs: None
    captured = {}

    def save_reports(**kwargs):
        captured.update(kwargs)
        return None, None, None

    evaluator.result_collector = SimpleNamespace(
        save_reports=save_reports,
        last_api_failure_path=None,
    )

    evaluator._generate_report(None, None, 0.0)

    assert captured["include_memory_build"] is True
    assert captured["memory_build_logs"] == [{"context_id": 1, "unit_id": 0}]


def test_batch_error_usage_counts_attempt_without_success():
    response = SimpleNamespace(
        status="provider rejected request",
        input_tokens=4,
        output_tokens=0,
        duration_seconds=7.0,
        per_request_latency_available=False,
    )
    usage = MedMemoryBenchEvaluator._batch_response_usage(
        response, transport="batch"
    )
    assert usage["attempted_calls"] == 1
    assert usage["failed_attempts"] == 1
    assert usage["call_count"] == usage["successful_calls"] == 0
    assert usage["duration_seconds"] is None
    assert usage["total_latency"] == 0.0


def test_batch_failure_identity_reuses_job_and_separates_resubmitted_job(
    tmp_path: Path,
):
    manifest_path = tmp_path / "batch_manifest.json"
    client = SimpleNamespace(manifest_path=manifest_path)
    manifest_path.write_text(json.dumps({
        "jobs": {"query-final": {"job_name": "jobs/one"}},
    }))
    first = MedMemoryBenchEvaluator._batch_failure_dedupe_id(
        client, "query-final", "request-1"
    )
    assert MedMemoryBenchEvaluator._batch_failure_dedupe_id(
        client, "query-final", "request-1"
    ) == first

    manifest_path.write_text(json.dumps({
        "jobs": {"query-final": {"job_name": "jobs/two"}},
    }))
    second = MedMemoryBenchEvaluator._batch_failure_dedupe_id(
        client, "query-final", "request-1"
    )
    assert second != first


def test_replayed_remote_batch_failure_is_counted_once(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator._api_failures = []
    evaluator._api_failure_duration_seconds = 0.0
    evaluator._api_failure_lock = threading.Lock()
    payload = {
        "error_type": "BatchRequestError",
        "error_message": "provider rejected request",
        "attempts": 1,
    }
    evaluator._record_api_failure(
        "batch_query",
        payload,
        failure_duration_seconds=2.0,
        query_id="q1",
        context_id=1,
        unit_id=0,
        operation_id="query:1:0:q1:answer",
        dedupe_id="batch-request:req-1",
    )
    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    resumed = object.__new__(MedMemoryBenchEvaluator)
    resumed._checkpoint_manager = restored
    resumed._api_failures = restored.get_api_failures()
    resumed._api_failure_duration_seconds = 0.0
    resumed._api_failure_lock = threading.Lock()
    resumed._record_api_failure(
        "batch_query",
        payload,
        failure_duration_seconds=2.0,
        query_id="q1",
        context_id=1,
        unit_id=0,
        operation_id="query:1:0:q1:answer",
        dedupe_id="batch-request:req-1",
    )
    assert len(restored.get_api_failures()) == 1
    failure_rows = [
        row for row in restored.get_usage_ledger()
        if row["operation_id"].startswith("failure:")
    ]
    assert len(failure_rows) == 1
    assert failure_rows[0]["usage"]["attempted_calls"] == 1
    assert evaluator._api_failure_duration_seconds == 2.0
    assert resumed._api_failure_duration_seconds == 0.0


def test_api_failure_history_does_not_duplicate_operation_ledger_usage(
    tmp_path: Path,
):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    manager.record_usage(
        "query:1:0:q1:answer",
        phase="query",
        operation="answer",
        usage={
            "attempted_calls": 1,
            "failed_attempts": 1,
            "retry_count": 0,
            "operation_count": 1,
            "failure_duration_seconds": 0.5,
        },
    )
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator._api_failures = []
    evaluator._api_failure_duration_seconds = 0.0
    evaluator._api_failure_lock = threading.Lock()
    evaluator._record_api_failure(
        "batch_query",
        {"error_type": "BatchRequestError", "error_message": "failed", "attempts": 1},
        failure_duration_seconds=0.5,
        query_id="q1",
        context_id=1,
        unit_id=0,
        operation_id="query:1:0:q1:answer",
        dedupe_id="batch-request:req-1",
    )
    assert [row["operation_id"] for row in manager.get_usage_ledger()] == [
        "query:1:0:q1:answer"
    ]
    assert len(manager.get_api_failures()) == 1


def test_failed_batch_attempt_then_retry_success_use_distinct_ledger_rows(
    tmp_path: Path,
):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator._api_failures = []
    evaluator._api_failure_duration_seconds = 0.0
    evaluator._api_failure_lock = threading.Lock()
    evaluator._record_api_failure(
        "batch_query",
        {"error_type": "BatchRequestError", "error_message": "failed", "attempts": 1},
        query_id="q1",
        context_id=1,
        unit_id=0,
        operation_id="query:1:0:q1:answer",
        dedupe_id="batch-request:req-failed",
    )
    assert manager.record_usage(
        "query:1:0:q1:answer",
        phase="query",
        operation="answer",
        usage={
            "input_tokens": 5,
            "output_tokens": 2,
            "total_tokens": 7,
            "call_count": 1,
            "successful_calls": 1,
            "attempted_calls": 1,
            "operation_count": 1,
        },
    )
    usage = evaluator._ledger_usage_report()
    assert usage["query_phase"]["attempted_calls"] == 2
    assert usage["query_phase"]["failed_attempts"] == 1
    assert usage["query_phase"]["successful_calls"] == 1


def test_batch_query_compiler_usage_is_durable_before_plan_cache(tmp_path: Path, monkeypatch):
    import benchmarks.medmemorybench.evaluator as medmemory_evaluator

    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator.method_config = SimpleNamespace(
        method_name="m", model=SimpleNamespace(provider="fake", name="fake-model")
    )
    evaluator.dataset_config = SimpleNamespace()
    evaluator.batch_api = True
    evaluator.batch_gcs_uri = None
    evaluator.batch_wait = False
    evaluator._pending_query_plan_requests = [{
        "request": BatchChatRequest(
            request_id="compiler-request",
            messages=[{"role": "user", "content": "compile"}],
            temperature=0.0,
            max_tokens=16,
            phase="query-plan",
        ),
        "query": SimpleNamespace(query_id="q1", question="question"),
        "question": "formatted question",
        "raw_question": "question",
        "persona_id": 1,
        "unit_id": 0,
        "memory_state": {},
        "memory_time_per_query": 0.0,
        "reference_time": None,
        "compiler_fingerprint": "fingerprint",
        "cached_plan": None,
        "gate_prepared": None,
        "gate_telemetry": {},
    }]
    evaluator._pending_batch_queries = []
    evaluator._compiler_calls_this_run = 0
    evaluator._answer_query_kwargs = lambda query: {}
    evaluator._log = lambda *args, **kwargs: None

    class FakeBatchClient:
        def get_saved_requests(self, stage):
            return []

        def run_stage(self, stage, requests):
            assert stage == "query-plan"
            return {
                "compiler-request": SimpleNamespace(
                    content="validated plan",
                    status=None,
                    input_tokens=11,
                    output_tokens=5,
                    duration_seconds=0.75,
                    per_request_latency_available=True,
                )
            }

    class FakeAgentManager:
        def __init__(self, **kwargs):
            pass

        def import_memory_state(self, state, *, context_id):
            pass

        def prepare_query_compiler_result(self, *args, **kwargs):
            return {"messages": [], "extra": {"query_compiler": {
                "compiler_validation_success": True,
                "validated_plan": {"searches": []},
            }}}

    monkeypatch.setattr(medmemory_evaluator, "AgentManager", FakeAgentManager)
    monkeypatch.setattr(
        medmemory_evaluator,
        "snapshot_prepared_query",
        lambda prepared: {"messages": []},
    )
    evaluator._get_batch_client = lambda: FakeBatchClient()
    cache_entries = []

    def persist_plan(entry):
        cache_entries.append(copy.deepcopy(entry))
        row = next(
            item for item in manager.get_usage_ledger()
            if item["operation_id"] == "query:1:0:q1:query_compiler"
        )
        assert row["usage"]["input_tokens"] == 11

    evaluator._append_query_compiler_plan_cache = persist_plan

    def interrupt_before_final_answer_request(*args, **kwargs):
        raise RuntimeError("controlled interruption after compiler persistence")

    evaluator._query_batch_request_identity = interrupt_before_final_answer_request
    with pytest.raises(RuntimeError, match="controlled interruption"):
        evaluator._complete_combined_batch_queries()

    ledger_rows = manager.get_usage_ledger()
    assert [row["operation_id"] for row in ledger_rows] == [
        "query:1:0:q1:query_compiler"
    ]
    usage = ledger_rows[0]["usage"]
    assert (usage["input_tokens"], usage["output_tokens"]) == (11, 5)
    assert usage["call_count"] == usage["attempted_calls"] == 1
    assert usage["total_latency"] == 0.75
    assert cache_entries[0]["raw_model_output"] == "validated plan"
    assert "compiler_usage" not in cache_entries[0]


def test_query_compiler_cache_recovers_valid_prefix_after_truncated_tail(
    tmp_path: Path,
):
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.output_dir = tmp_path
    evaluator.method_config = SimpleNamespace(raw_config={"retrieval_config": {}})
    evaluator._log = lambda *args, **kwargs: None
    cache_path = tmp_path / "query_compiler_plans.jsonl"
    first = {
        "fingerprint": "first",
        "raw_model_output": "plan one",
    }
    second = {
        "fingerprint": "second",
        "raw_model_output": "plan two",
    }
    cache_path.write_text(json.dumps(first) + "\n{\"fingerprint\":", encoding="utf-8")

    assert list(evaluator._load_query_compiler_plan_cache()) == ["first"]
    evaluator._append_query_compiler_plan_cache(second)
    recovered = evaluator._load_query_compiler_plan_cache()
    assert set(recovered) == {"first", "second"}
    assert recovered["second"]["raw_model_output"] == "plan two"
    assert list(tmp_path.glob("query_compiler_plans.jsonl.invalid-tail.*"))


def test_query_state_is_monotonic_and_truncated_tail_is_ignored(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    assert manager.record_query_state("1:0:q1", "ANSWER_COMPLETE", {"answer": "a"})
    assert manager.record_query_state("1:0:q1", "JUDGE_COMPLETE", {"score": 1})
    with manager.query_state_path.open("a", encoding="utf-8") as handle:
        handle.write('{"schema_version":1,"key":"1:0:q2"')
    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    assert restored.get_query_states()["1:0:q1"]["state"] == "JUDGE_COMPLETE"
    assert "1:0:q2" not in restored.get_query_states()


def test_result_journal_newer_than_compact_checkpoint_is_recovered(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 3, "independent")
    result = MetricResult("q1", "exact", 1.0, True, "a", "a")
    manager.mark_query_completed("q1", result.to_dict(), persona_id=1)
    assert json.loads(manager.checkpoint_path.read_text())["completed_query_count"] == 0
    assert len(manager.result_journal_path.read_text().splitlines()) == 1
    # The result journal alone must suffice at this publication boundary.
    manager.query_state_path.unlink()

    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    checkpoint = restored.load()
    assert checkpoint is not None
    assert checkpoint.completed_query_count == 1
    assert restored.get_completed_results()[1][0]["query_id"] == "q1"


def test_result_journal_truncated_tail_preserves_prefix_and_repairs_before_append(
    tmp_path: Path,
):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 3, "independent")
    for query_id in ("q1", "q2"):
        result = MetricResult(query_id, "exact", 1.0, True, query_id, query_id)
        manager.mark_query_completed(query_id, result.to_dict(), persona_id=1)
    with manager.result_journal_path.open("ab") as handle:
        handle.write(b'{"persona_id":"1","result":{"query_id":"q3"}')

    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    assert [item["query_id"] for item in restored.get_completed_results()[1]] == [
        "q1", "q2"
    ]
    result = MetricResult("q3", "exact", 1.0, True, "q3", "q3")
    restored.mark_query_completed("q3", result.to_dict(), persona_id=1)

    final = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert final.load() is not None
    assert [item["query_id"] for item in final.get_completed_results()[1]] == [
        "q1", "q2", "q3"
    ]
    assert list(tmp_path.rglob("results.jsonl.invalid-tail.*"))


def test_completion_receipt_is_retained_after_checkpoint_gc(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 0, "independent")
    manager.mark_completed()
    manager.delete()
    receipt = tmp_path / "medmemorybench" / "m_model" / "completion_receipt.json"
    assert receipt.is_file()
    assert json.loads(receipt.read_text())["status"] == "completed"


def test_checkpoint_gc_preserves_published_artifact_hash(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 0, "independent")
    manager.mark_artifacts_published("artifact-hash")
    manager.mark_completed()
    manager.delete()
    receipt = json.loads(
        (tmp_path / "medmemorybench" / "m_model" / "completion_receipt.json").read_text()
    )
    assert receipt["artifact_manifest_sha256"] == "artifact-hash"


class _FakeStagedAgent:
    def __init__(self):
        self.prepares = 0
        self.answers = 0

    def prepare_query(self, **kwargs):
        self.prepares += 1
        return {"prepared": {"messages": [{"role": "user", "content": kwargs["message"]}]}, "started_at": 1.0}

    def answer_prepared_query(self, staged_query):
        self.answers += 1
        return {
            "output": "canonical answer",
            "query_time": 2.0,
            "retrieved_count": 1,
            "retrieved_memories": [{"memory_id": "m1", "memory": "fact"}],
            "extra": {"planner": {"plan": "p"}},
        }


def _staged_evaluator(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    agent = _FakeStagedAgent()
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator.agent_manager = agent
    evaluator.method_config = SimpleNamespace(method_name="m")
    evaluator.dry_run = False
    evaluator.retrieval_only = False
    evaluator._format_query_prompt = lambda **kwargs: kwargs["question"]
    evaluator._answer_query_kwargs = lambda query: {}
    evaluator._query_artifact_references = lambda **kwargs: {}
    evaluator._log = lambda *args, **kwargs: None
    query = SimpleNamespace(query_id="q1", question="question", query_type="exact")
    manager.set_query_order([
        EvaluationUnit(
            unit_id=0,
            context_id=1,
            sessions_to_inject=[],
            queries_to_evaluate=[query],
        )
    ])
    return evaluator, manager, agent, query


def test_staged_answer_is_reused_after_judge_crash(tmp_path: Path):
    evaluator, manager, agent, query = _staged_evaluator(tmp_path)
    scores = []

    def score(*args, **kwargs):
        scores.append(1)
        if len(scores) == 1:
            raise RuntimeError("after answer, before judge commit")
        return MetricResult("q1", "exact", 1.0, True, "canonical answer", "canonical answer")

    evaluator._score_agent_response = score
    with pytest.raises(RuntimeError, match="after answer"):
        evaluator._evaluate_query_staged(query, 1, unit_id=0)
    assert manager.get_query_states()["1:0:q1"]["state"] == "ANSWER_COMPLETE"

    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    evaluator._checkpoint_manager = restored
    result = evaluator._evaluate_query_staged(query, 1, unit_id=0)
    assert result.model_output == "canonical answer"
    assert (agent.prepares, agent.answers, len(scores)) == (1, 1, 2)
    # A second interruption after judge persistence reuses the verdict too.
    result_again = evaluator._evaluate_query_staged(query, 1, unit_id=0)
    assert result_again.to_dict() == result.to_dict()
    assert (agent.prepares, agent.answers, len(scores)) == (1, 1, 2)
    operation_ids = [row["operation_id"] for row in restored.get_usage_ledger()]
    assert len(operation_ids) == len(set(operation_ids))


def test_retry_success_usage_survives_answer_judge_interruption(tmp_path: Path):
    evaluator, manager, agent, query = _staged_evaluator(tmp_path)
    agent.answer_prepared_query = lambda staged_query: _answer_after_one_retry(
        agent, staged_query
    )
    score_calls = []

    def score(query, response, **kwargs):
        score_calls.append(query.query_id)
        if len(score_calls) == 1:
            raise RuntimeError("interrupt after durable answer")
        return MetricResult(
            query.query_id,
            query.query_type,
            1.0,
            True,
            response["output"],
            response["output"],
            details={"execution_usage": kwargs["execution_usage"]},
        )

    evaluator._score_agent_response = score
    with pytest.raises(RuntimeError, match="durable answer"):
        evaluator._evaluate_query_staged(query, 1, unit_id=0)

    answer_row = next(
        row for row in manager.get_usage_ledger()
        if row["operation_id"] == "query:1:0:q1:answer"
    )
    answer_usage = answer_row["usage"]["query_phase"]
    assert answer_usage["attempted_calls"] == 2
    assert answer_usage["failed_attempts"] == 1
    assert answer_usage["retry_count"] == 1
    assert answer_usage["successful_calls"] == 1
    assert answer_usage["total_latency"] == 0.5
    assert answer_usage["failure_duration_seconds"] == 0.25

    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    evaluator._checkpoint_manager = restored
    result = evaluator._evaluate_query_staged(query, 1, unit_id=0)
    restored.mark_query_completed("q1", result.to_dict(), persona_id=1)
    assert result.model_output == "canonical answer"
    assert agent.answers == 1
    assert score_calls == ["q1", "q1"]
    assert [row["operation_id"] for row in restored.get_usage_ledger()].count(
        "query:1:0:q1:answer"
    ) == 1


def _answer_after_one_retry(agent, staged_query):
    tracker = get_usage_tracker()
    with tracker.phase("query"), tracker.scope("query.answer_realtime"):
        tracker.record_attempt()
        tracker.record_failure()
        tracker.record_failure_duration(0.25)
        tracker.record_retry()
        tracker.record_attempt()
        tracker.record(LLMResponse(
            "canonical answer", input_tokens=4, output_tokens=2,
            latency=0.5,
        ))
    agent.answers += 1
    return {
        "output": "canonical answer",
        "query_time": 0.5,
        "retrieved_count": 1,
        "retrieved_memories": [{"memory_id": "m1", "memory": "fact"}],
        "extra": {"planner": {"plan": "p"}},
    }


def test_retrieval_only_output_is_durable_before_result_publication(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")

    class RetrievalAgent:
        calls = 0

        def retrieve_query(self, **kwargs):
            self.calls += 1
            return {
                "output": "",
                "query_time": 0.5,
                "retrieved_count": 1,
                "retrieved_memories": [{"memory_id": "m1", "memory": "fact"}],
                "extra": {"diagnostics": {"ok": True}},
            }

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator.agent_manager = RetrievalAgent()
    evaluator.dry_run = False
    evaluator.retrieval_only = True
    evaluator._format_query_prompt = lambda **kwargs: kwargs["question"]
    evaluator._answer_query_kwargs = lambda query: {}
    evaluator._session_retrieval_quality = lambda *args: None
    evaluator._attach_session_retrieval_quality = lambda *args: None
    evaluator._log = lambda *args, **kwargs: None
    query = SimpleNamespace(
        query_id="q1", question="question", query_type="exact",
        get_correct_answers=lambda: ["fact"],
    )

    result = evaluator._evaluate_retrieval_only(query, 1, unit_id=0)
    assert result.retrieved_count == 1
    assert manager.get_query_states()["1:0:q1"]["state"] == "ANSWER_COMPLETE"
    assert evaluator.agent_manager.calls == 1

    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    evaluator._checkpoint_manager = restored
    result_again = evaluator._evaluate_retrieval_only(query, 1, unit_id=0)
    assert result_again.to_dict() == result.to_dict()
    assert evaluator.agent_manager.calls == 1


def test_judge_complete_state_promotes_result_if_final_journal_was_not_written(tmp_path: Path):
    evaluator, manager, agent, query = _staged_evaluator(tmp_path)
    evaluator._score_agent_response = lambda *args, **kwargs: MetricResult(
        "q1", "exact", 1.0, True, "canonical answer", "canonical answer"
    )
    result = evaluator._evaluate_query_staged(query, 1, unit_id=0)
    assert result is not None
    assert manager.get_query_states()["1:0:q1"]["state"] == "JUDGE_COMPLETE"
    assert not manager.is_query_completed("q1", persona_id=1)

    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    restored.set_query_order([
        EvaluationUnit(
            unit_id=0,
            context_id=1,
            sessions_to_inject=[],
            queries_to_evaluate=[query],
        )
    ])
    recovering = object.__new__(MedMemoryBenchEvaluator)
    recovering._checkpoint_manager = restored
    recovering._api_failures = []
    recovering._api_failure_duration_seconds = 0.0
    recovering._source_memory_build_logs = []
    recovering._resumed_usage = {}
    recovering.aggregator = MetricsAggregator()
    recovering.result_collector = ResultCollector()
    recovering._evaluation_units = []
    recovering._load_checkpoint_results()
    assert recovering.aggregator.results[0].query_id == "q1"
    assert restored.is_query_completed("q1", persona_id=1)


def test_crash_after_judge_state_before_return_is_recovered(tmp_path: Path):
    evaluator, manager, agent, query = _staged_evaluator(tmp_path)
    judge_usage = {
        "judge_phase": {
            "input_tokens": 7, "output_tokens": 3, "visible_output_tokens": 3,
            "thinking_tokens": 0, "total_tokens": 10, "call_count": 1,
            "successful_calls": 1, "attempted_calls": 1,
        },
        "operations": {"judge": {"judge.realtime": {
            "input_tokens": 7, "output_tokens": 3, "visible_output_tokens": 3,
            "thinking_tokens": 0, "total_tokens": 10, "call_count": 1,
            "successful_calls": 1, "attempted_calls": 1,
        }}},
    }
    canonical = MetricResult(
        "q1", "exact", 1.0, True, "canonical answer", "canonical answer",
        details={"execution_usage": {"judge": judge_usage}},
    )

    def score(*args, **kwargs):
        kwargs["judge_state_callback"](canonical)
        raise RuntimeError("after judge commit")

    evaluator._score_agent_response = score
    with pytest.raises(RuntimeError, match="after judge commit"):
        evaluator._evaluate_query_staged(query, 1, unit_id=0)
    assert manager.get_query_states()["1:0:q1"]["state"] == "JUDGE_COMPLETE"

    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    restored.set_query_order([
        EvaluationUnit(
            unit_id=0,
            context_id=1,
            sessions_to_inject=[],
            queries_to_evaluate=[query],
        )
    ])
    recovering = object.__new__(MedMemoryBenchEvaluator)
    recovering._checkpoint_manager = restored
    recovering._api_failures = []
    recovering._api_failure_duration_seconds = 0.0
    recovering._source_memory_build_logs = []
    recovering._resumed_usage = {}
    recovering.method_config = SimpleNamespace(
        method_name="m", model=SimpleNamespace(provider="fake", name="fake")
    )
    recovering.aggregator = MetricsAggregator()
    recovering.result_collector = ResultCollector()
    recovering._evaluation_units = []
    recovering._load_checkpoint_results()
    assert recovering.aggregator.results[0].model_output == "canonical answer"
    ledger = restored.get_usage_ledger()
    judge_rows = [row for row in ledger if row["operation_id"].endswith(":judge")]
    assert len(judge_rows) == 1
    assert judge_rows[0]["usage"]["judge_phase"]["total_tokens"] == 10


def test_batch_answer_persists_realtime_judge_before_result_publication(
    tmp_path: Path,
):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator.method_config = SimpleNamespace(
        method_name="m",
        model=SimpleNamespace(
            temperature=0.0,
            max_completion_tokens=None,
            max_tokens=16,
        ),
    )
    evaluator.batch_api = True
    evaluator.batch_wait = False
    evaluator._batch_fallback_logged = True
    evaluator._log = lambda *args, **kwargs: None
    evaluator._advance_query_progress = lambda *args, **kwargs: None
    evaluator._is_deferred_judge_query = lambda *args, **kwargs: False
    evaluator._format_query_prompt = lambda **kwargs: kwargs["question"]
    evaluator._answer_query_kwargs = lambda query: {}
    evaluator._query_artifact_references = lambda **kwargs: {}

    preparation_calls = 0

    def prepare_batch_query(*args, **kwargs):
        nonlocal preparation_calls
        preparation_calls += 1
        tracker = get_usage_tracker()
        with tracker.phase("query"), tracker.scope("query.retrieval_preparation"):
            tracker.record_attempt()
            tracker.record(LLMResponse("prompt", input_tokens=2, output_tokens=1))
        return {
            "messages": [{"role": "user", "content": "question"}],
            "extra": {},
            "retrieved_memories": [],
            "retrieved_count": 0,
            "query_time": 0.25,
        }

    evaluator.agent_manager = SimpleNamespace(
        prepare_batch_query=prepare_batch_query,
        finalize_batch_query=lambda *args, **kwargs: {
            "output": "batch answer",
            "query_time": 0.25,
            "retrieved_memories": [],
            "retrieved_count": 0,
            "extra": {},
        },
    )

    class BatchClient:
        def __init__(self):
            self.run_stage_calls = 0

        def get_saved_request(self, stage, request_id):
            return None

        def get_saved_requests(self, stage):
            return []

        def run_stage(self, stage, requests):
            self.run_stage_calls += 1
            if self.run_stage_calls == 1:
                raise RuntimeError("crash after durable query preparation")
            return {
                request.request_id: SimpleNamespace(
                    status=None,
                    content="provider answer",
                    input_tokens=3,
                    output_tokens=2,
                    visible_output_tokens=2,
                    thinking_tokens=0,
                    duration_seconds=0.5,
                )
                for request in requests
            }

    batch_client = BatchClient()
    evaluator._get_batch_client = lambda: batch_client
    query = SimpleNamespace(
        query_id="q1",
        query_type="exact",
        question="question",
        metadata={},
        get_correct_answers=lambda: ["expected"],
    )

    def crash_after_durable_judge(*args, **kwargs):
        result = MetricResult(
            "q1", "exact", 1.0, True, "batch answer", "expected"
        )
        callback = kwargs.get("judge_state_callback")
        assert callable(callback)
        callback(result)
        raise RuntimeError("crash after persisted batch judge")

    evaluator._score_agent_response = crash_after_durable_judge
    with pytest.raises(RuntimeError, match="durable query preparation"):
        evaluator._evaluate_batch_queries(
            EvaluationUnit(
                unit_id=0,
                context_id=1,
                sessions_to_inject=[],
                queries_to_evaluate=[query],
            ),
            0.0,
        )
    prepared_state = manager.get_query_states()["1:0:q1"]
    assert prepared_state["state"] == "QUERY_PREPARED"
    assert preparation_calls == 1
    assert batch_client.run_stage_calls == 1

    with pytest.raises(RuntimeError, match="persisted batch judge"):
        evaluator._evaluate_batch_queries(
            EvaluationUnit(
                unit_id=0,
                context_id=1,
                sessions_to_inject=[],
                queries_to_evaluate=[query],
            ),
            0.0,
        )

    state = manager.get_query_states()["1:0:q1"]
    assert state["state"] == "JUDGE_COMPLETE"
    assert state["payload"]["result"]["model_output"] == "batch answer"
    assert preparation_calls == 1
    assert batch_client.run_stage_calls == 2
    usage_by_id = {
        row["operation_id"]: row["usage"]
        for row in manager.get_usage_ledger()
    }
    assert usage_by_id[
        "query:1:0:q1:query_preparation"
    ]["query_phase"]["input_tokens"] == 2

    # Loading a new invocation promotes the durable judge state into the
    # result journal, after which normal batch evaluation skips the query.
    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    evaluator._checkpoint_manager = restored
    evaluator.aggregator = MetricsAggregator()
    evaluator.result_collector = ResultCollector()
    evaluator._evaluation_units = [
        EvaluationUnit(
            unit_id=0,
            context_id=1,
            sessions_to_inject=[],
            queries_to_evaluate=[query],
        )
    ]
    evaluator._api_failures = []
    evaluator._api_failure_duration_seconds = 0.0
    evaluator._source_memory_build_logs = []
    evaluator._resumed_usage = {}
    evaluator._load_checkpoint_results()
    assert len(evaluator.aggregator.results) == 1
    assert evaluator.aggregator.results[0].model_output == "batch answer"
    assert evaluator._evaluate_batch_queries(evaluator._evaluation_units[0], 0.0) == []
    assert preparation_calls == 1
    assert batch_client.run_stage_calls == 2


def test_outer_artifact_validation_rejects_partial_or_stale_set(tmp_path: Path):
    evaluator = object.__new__(Evaluator)
    evaluator.output_dir = tmp_path
    evaluator.execution_stage = "query"
    result = tmp_path / "result.json"
    answer = tmp_path / "query_answer.json"
    result.write_text('{"score": 1}', encoding="utf-8")
    answer.write_text('{"answer": "a"}', encoding="utf-8")
    entries = [
        {"role": role, "filename": path.name, "bytes": path.stat().st_size,
         "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "schema_version": 1}
        for role, path in (("result", result), ("query_answer", answer))
    ]
    (tmp_path / "artifact_manifest.json").write_text(
        json.dumps({"status": "published", "artifacts": entries}), encoding="utf-8"
    )
    assert len(evaluator._validate_medmemorybench_artifacts()["artifacts"]) == 2
    answer.write_text('{"answer": "changed"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        evaluator._validate_medmemorybench_artifacts()


def test_run_scoped_artifact_publication_is_idempotent(tmp_path: Path):
    collector = ResultCollector()
    report = EvaluationReport(
        method_name="m", model_name="model", dataset_name="medmemorybench",
        start_time="t0", end_time="t1", duration_seconds=1.0,
        summary={"total": 0}, metadata={},
    )
    first = collector.save_reports(
        report, tmp_path, [], include_result=True, include_memory_build=True,
        include_query_answer=True, use_method_subdir=False,
        artifact_prefix="medmemorybench_run",
    )
    second = collector.save_reports(
        report, tmp_path, [], include_result=True, include_memory_build=True,
        include_query_answer=True, use_method_subdir=False,
        artifact_prefix="medmemorybench_run",
    )
    assert [path.name if path else None for path in first] == [
        path.name if path else None for path in second
    ]
    manifest = json.loads((tmp_path / "artifact_manifest.json").read_text())
    assert manifest["status"] == "published"
    assert len({entry["filename"] for entry in manifest["artifacts"]}) == len(manifest["artifacts"])
    assert not list(tmp_path.glob("*2026*_result.json"))


def test_memory_build_artifact_preserves_memfolio_source_uid(tmp_path: Path):
    report = EvaluationReport(
        method_name="memfolio", model_name="gpt-5.1",
        dataset_name="medmemorybench", start_time="t0", end_time="t1",
        duration_seconds=1.0, summary={}, metadata={},
    )
    build_result = MemoryBuildResult(
        success=True,
        method="memfolio",
        extra={"accepted_claim_count": 1},
    ).to_dict()
    memory_build_log = {
        "unit_id": 0,
        "context_id": 1,
        "session_ids": ["legacy-session-id"],
        "session_count": 1,
        "session_builds": [{
            "source_uid": "source-session-uid",
            "session_id": "legacy-session-id",
            "session_index": 0,
            "build_result": build_result,
        }],
    }

    _, memory_build_path, _ = ResultCollector().save_reports(
        report,
        tmp_path,
        [memory_build_log],
        include_result=False,
        include_query_answer=False,
        include_api_failures=False,
        use_method_subdir=False,
    )

    artifact = json.loads(Path(memory_build_path).read_text(encoding="utf-8"))
    saved_session = artifact["units"][0]["session_builds"][0]
    assert saved_session["source_uid"] == "source-session-uid"
    assert saved_session["session_id"] == "legacy-session-id"


@pytest.mark.parametrize(
    "boundary",
    [
        "memory_build", "query_answer", "retrieval_records", "result",
        "artifact_manifest",
    ],
)
def test_partial_final_artifact_publication_recovers_with_same_names(
    tmp_path: Path, boundary: str
):
    report = EvaluationReport(
        method_name="m", model_name="model", dataset_name="medmemorybench",
        start_time="t0", end_time="t1", duration_seconds=1.0,
        summary={"total": 1, "correct": 1, "overall_accuracy": 1.0}, metadata={},
    )
    collector = ResultCollector()
    result = MetricResult(
        "q1", "exact", 1.0, True, "answer", "expected", question="question",
        details={"method_retrieval": {"retrieval_diagnostics_level": "full"}},
        retrieved_memories=[{"memory_id": "m1", "memory": "fact"}],
        retrieved_count=1,
    )
    collector.add_result(result, context_id=1)
    report.detailed_results = [result.to_dict()]

    def interrupt(name):
        if name == boundary:
            raise RuntimeError(f"after {boundary}")

    collector._persistence_boundary = interrupt
    with pytest.raises(RuntimeError, match=f"after {boundary}"):
        collector.save_reports(
            report, tmp_path, [], use_method_subdir=False,
            artifact_prefix="medmemorybench_run",
        )
    resumed = ResultCollector()
    resumed.save_reports(
        report, tmp_path, [], use_method_subdir=False,
        artifact_prefix="medmemorybench_run",
    )
    manifest = json.loads((tmp_path / "artifact_manifest.json").read_text())
    assert manifest["status"] == "published"
    assert {entry["role"] for entry in manifest["artifacts"]} >= {
        "result", "query_answer", "retrieval_records", "memory_build"
    }
    for entry in manifest["artifacts"]:
        path = tmp_path / entry["filename"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    assert len(list(tmp_path.glob("*_result.json"))) == 1


def test_timing_semantics_separate_active_and_calendar_elapsed_time(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    checkpoint = manager.create(1, 0, "independent")
    checkpoint.created_at = "2020-01-01T00:00:00"
    manager.save()
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator.aggregator = MetricsAggregator()
    evaluator.result_collector = ResultCollector()
    evaluator._evaluation_units = []
    evaluator._api_failures = []
    evaluator._api_failure_duration_seconds = 0.0
    evaluator._memory_build_logs = []
    evaluator._source_memory_build_logs = []
    evaluator._resumed_usage = {}
    evaluator._embedding_reindex_records = []
    evaluator.method_config = SimpleNamespace(
        method_name="m", model=SimpleNamespace(name="model"), raw_config={}
    )
    evaluator.dataset_config = SimpleNamespace(
        dataset_name="medmemorybench", evaluation_mode="independent",
        evaluation_interval=10, raw_config={},
    )
    evaluator.execution_stage = "query"
    evaluator.prompt_protocol = "type_aware"
    evaluator.dry_run = False
    evaluator.retrieval_only = False
    evaluator._expected_query_count = lambda: 0
    evaluator._build_metrics_report = lambda: {
        "memory_size": {}, "feature_configuration": {},
    }
    evaluator._summarize_memory_builds = lambda: {"total_builds": 0}
    evaluator._stage_usage_report = lambda usage: {}
    evaluator._retry_failure_duration = lambda usage: 0.0
    report = evaluator._build_report(
        __import__("datetime").datetime(2026, 1, 1),
        __import__("datetime").datetime(2026, 1, 1, 0, 0, 2),
        12.0,
    )
    timing = report.metadata["timing_semantics"]
    assert timing["logical_execution_seconds"] == 12.0
    assert timing["current_invocation_seconds"] == 2.0
    assert timing["calendar_elapsed_seconds"] > timing["current_invocation_seconds"]


def test_append_accepts_target_before_source_endpoint_as_inclusive_prefix(tmp_path: Path):
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "manifest.json").write_text(json.dumps({
        "format": "medmemorybench.memory_manifest",
        "version": 1,
        "status": "complete",
        "snapshots": [
            {"context_id": 1, "unit_id": unit, "path": f"unit_{unit}.json"}
            for unit in range(3)
        ],
    }), encoding="utf-8")
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.append = True
    evaluator.append_persona = 1
    evaluator.append_unit = 1
    evaluator.memory_source_run_dir = tmp_path
    evaluator.dataset_config = SimpleNamespace(evaluation_mode="independent")
    evaluator._evaluation_units = [
        EvaluationUnit(unit_id=unit, context_id=1, sessions_to_inject=[], queries_to_evaluate=[])
        for unit in range(3)
    ]
    evaluator._prepare_append_plan()
    assert evaluator._append_target_index == 1
    assert set(evaluator._append_source_snapshot_records) == {(1, 0), (1, 1), (1, 2)}


def test_append_copies_only_source_prefix_with_child_lineage_and_semantic_equivalence(
    tmp_path: Path,
):
    """Copied append snapshots are immutable source-prefix materializations."""
    source_dir = tmp_path / "source"
    child_dir = tmp_path / "child" / "memory"
    source_memory_dir = source_dir / "memory"
    source_memory_dir.mkdir(parents=True)
    child_dir.mkdir(parents=True)

    units = [
        EvaluationUnit(
            unit_id=index,
            context_id=1,
            sessions_to_inject=[],
            queries_to_evaluate=[],
        )
        for index in range(4)
    ]
    source_manifest = {
        "format": "medmemorybench.memory_manifest",
        "version": 1,
        "status": "complete",
        "build_id": "source-build",
        "snapshots": [
            {
                "context_id": 1,
                "unit_id": index,
                "path": f"persona_1_unit_{index}.json",
            }
        for index in range(3)
        ],
    }
    child_manifest = {
        "format": "medmemorybench.memory_manifest",
        "version": 1,
        "status": "building",
        "build_id": "child-build",
        "unit_ids": [0, 1],
        "snapshots": [],
    }
    source_payloads = {}
    for index in range(3):
        payload = {
            "format": "medmemorybench.memory_snapshot",
            "version": 1,
            "method_name": "fake",
            "model_name": "model",
            "build_id": "source-build",
            "context_id": 1,
            "unit_id": index,
            "session_ids": [f"source-session-{index}"],
            "memory_build_time": float(index + 1),
            "memory_build_metrics": {"unit": index, "usage": {"total_tokens": index + 3}},
            "memory_build_telemetry": {
                "session_builds": [{"source_uid": f"source-session-{index}"}],
            },
            "memory_size": {"bytes": index + 10},
            "memory_state": {
                "system_state": {"memories": [{"memory_id": f"m{index}"}]},
            },
        }
        source_path = source_memory_dir / f"persona_1_unit_{index}.json"
        payload["memory_size"] = MedMemoryBenchEvaluator._measure_snapshot_memory_size(
            payload, source_path
        )
        payload["semantic_content_sha256"] = MedMemoryBenchEvaluator._snapshot_semantic_hash(payload)
        payload["integrity_hash"] = MedMemoryBenchEvaluator._snapshot_integrity_hash(payload)
        source_payloads[index] = payload
        source_path.write_text(
            json.dumps(payload), encoding="utf-8"
        )

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(
        method_name="fake", model=SimpleNamespace(name="model")
    )
    evaluator.execution_stage = "memory"
    evaluator.memory_source_run_dir = source_dir
    evaluator._append_source_manifest = source_manifest
    evaluator._append_source_snapshot_records = {
        (1, index): source_manifest["snapshots"][index]
        for index in range(3)
    }
    evaluator._append_target_index = 1
    evaluator._memory_snapshot_manifest = child_manifest
    evaluator._memory_snapshot_run_dir = child_dir
    evaluator._evaluation_units = units
    evaluator._read_snapshot_payload = lambda path, manifest, unit, **kwargs: copy.deepcopy(
        source_payloads[unit.unit_id]
    )
    evaluator._log = lambda *args, **kwargs: None

    evaluator._copy_append_source_snapshots()

    assert [item["unit_id"] for item in child_manifest["snapshots"]] == [0, 1]
    assert child_manifest["unit_ids"] == [0, 1]
    for index in range(2):
        source_before = json.loads(
            (source_memory_dir / f"persona_1_unit_{index}.json").read_text()
        )
        child_path = child_dir / f"persona_1_unit_{index}.json"
        child_payload = json.loads(child_path.read_text())
        assert source_before == source_payloads[index]
        assert child_payload["build_id"] == "child-build"
        assert child_payload["append_source"] == {
            "run_id": "source",
            "build_id": "source-build",
        }
        assert child_payload["semantic_content_sha256"] == source_payloads[index][
            "semantic_content_sha256"
        ]
        assert child_payload["integrity_hash"] == MedMemoryBenchEvaluator._snapshot_integrity_hash(
            child_payload
        )
    assert not (child_dir / "persona_1_unit_2.json").exists()


def test_append_all_evaluates_every_prefix_query_without_reusing_source_answers():
    """All-stage append evaluates the child prefix, including carried snapshots."""
    units = [
        EvaluationUnit(
            unit_id=index,
            context_id=1,
            sessions_to_inject=[],
            queries_to_evaluate=[
                SimpleNamespace(query_id=f"q{index}", question=f"question-{index}")
            ],
        )
        for index in range(3)
    ]
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.execution_stage = "all"
    evaluator.method_config = SimpleNamespace(method_name="fake")
    evaluator._memory_snapshot_run_dir = Path(".")
    evaluator._log = lambda *args, **kwargs: None
    evaluator.agent_manager = SimpleNamespace(
        supports_memory_snapshots=lambda: True,
        import_memory_state=lambda *args, **kwargs: None,
    )
    evaluator._memory_snapshot_payloads = {
        0: {"memory_state": {"unit": 0}, "memory_build_time": 1.0},
        1: {"memory_state": {"unit": 1}, "memory_build_time": 1.0},
    }
    evaluator._read_memory_snapshot = lambda unit: evaluator._memory_snapshot_payloads.get(
        unit.unit_id
    )
    evaluator._record_source_build_metrics = lambda unit, payload: None
    evaluated_queries = []
    built_units = []
    evaluator._evaluate_unit_queries = lambda unit, **kwargs: evaluated_queries.extend(
        query.query_id for query in unit.queries_to_evaluate
    ) or []
    evaluator._evaluate_unit_with_checkpoint = lambda unit: built_units.append(unit.unit_id) or []

    for unit in units:
        evaluator._evaluate_append_unit(unit)

    assert evaluated_queries == ["q0", "q1"]
    assert built_units == [2]
    assert evaluated_queries == [query.query_id for unit in units[:2] for query in unit.queries_to_evaluate]


def test_append_memory_and_all_stage_match_clean_target_prefix(tmp_path: Path):
    """Carried snapshots retain clean-build telemetry and are queried in the child."""
    units = [
        EvaluationUnit(
            unit_id=index,
            context_id=1,
            sessions_to_inject=[],
            queries_to_evaluate=[SimpleNamespace(
                query_id=f"q{index}", question=f"question-{index}", query_type="exact"
            )],
        )
        for index in range(3)
    ]
    source_dir = tmp_path / "source"
    source_memory_dir = source_dir / "memory"
    source_memory_dir.mkdir(parents=True)
    child_dir = tmp_path / "child" / "memory"
    child_dir.mkdir(parents=True)
    clean_dir = tmp_path / "clean" / "memory"
    clean_dir.mkdir(parents=True)

    def make_build(index: int, build_id: str, directory: Path) -> tuple[dict, dict]:
        usage = {
            "memorize_phase": {
                "input_tokens": index + 2,
                "output_tokens": 1,
                "total_tokens": index + 3,
                "call_count": 1,
                "successful_calls": 1,
                "attempted_calls": 1,
                "operation_count": 1,
                "total_latency": 0.125,
            },
            "operations": {"memorize": {"amem.update": {
                "input_tokens": index + 2,
                "output_tokens": 1,
                "total_tokens": index + 3,
                "call_count": 1,
                "successful_calls": 1,
                "attempted_calls": 1,
                "operation_count": 1,
                "total_latency": 0.125,
            }}},
        }
        telemetry = {
            "unit_id": index,
            "context_id": 1,
            "session_ids": [f"source-{index}"],
            "session_count": 1,
            "total_time": 0.25,
            "session_builds": [{
                "source_uid": f"source-{index}",
                "status": "success",
                "build_result": {"stored_content": f"fact-{index}"},
                "build_metrics": {"usage": usage},
                "usage_operation_id": f"memory:1:{index}:source-{index}:update",
            }],
            "build_metrics": {"usage": usage, "wall_time_seconds": 0.25},
            "usage_ledger_operations": [
                f"memory:1:{index}:source-{index}:update"
            ],
            "feature_configuration": {"features": {"base_memory": True}},
        }
        state = {"system_state": {"memories": [
            {"memory_id": f"m{prior}", "memory": f"fact-{prior}"}
            for prior in range(index + 1)
        ]}}
        payload = {
            "format": "medmemorybench.memory_snapshot",
            "version": 1,
            "method_name": "memfolio",
            "model_name": "fake",
            "build_id": build_id,
            "context_id": 1,
            "unit_id": index,
            "session_ids": [f"source-{index}"],
            "memory_build_time": 0.25,
            "memory_build_metrics": telemetry["build_metrics"],
            "memory_build_telemetry": telemetry,
            "usage_ledger_operations": telemetry["usage_ledger_operations"],
            "feature_configuration": telemetry["feature_configuration"],
            "memory_state": state,
        }
        helper = object.__new__(MedMemoryBenchEvaluator)
        payload = helper._write_snapshot_payload(
            payload, directory / f"persona_1_unit_{index}.json"
        )
        return payload, telemetry

    clean_payloads: dict[int, dict] = {}
    clean_logs = []
    source_records = []
    source_payloads: dict[int, dict] = {}
    for index in range(3):
        clean_payload, telemetry = make_build(index, "clean-build", clean_dir)
        clean_payloads[index] = clean_payload
        clean_logs.append({**telemetry, "memory_size": clean_payload["memory_size"]})
        if index < 2:
            source_payload, _ = make_build(index, "source-build", source_memory_dir)
            source_payloads[index] = source_payload
            source_records.append({
                "context_id": 1,
                "unit_id": index,
                "path": f"persona_1_unit_{index}.json",
            })

    source_manifest = {
        "format": "medmemorybench.memory_manifest",
        "version": 1,
        "status": "complete",
        "build_id": "source-build",
        "snapshots": source_records,
    }
    child_manifest = {
        "format": "medmemorybench.memory_manifest",
        "version": 1,
        "status": "building",
        "build_id": "child-build",
        "unit_ids": [0, 1, 2],
        "snapshots": [],
    }
    appended = object.__new__(MedMemoryBenchEvaluator)
    appended.method_config = SimpleNamespace(
        method_name="memfolio", model=SimpleNamespace(name="fake"), build_config={}
    )
    appended.execution_stage = "all"
    appended.memory_source_run_dir = source_dir
    appended._append_source_manifest = source_manifest
    appended._append_source_snapshot_records = {
        (1, record["unit_id"]): record for record in source_records
    }
    appended._append_target_index = 2
    appended._memory_snapshot_manifest = child_manifest
    appended._memory_snapshot_run_dir = child_dir
    appended._evaluation_units = units
    appended._memory_build_logs = []
    appended._source_memory_build_logs = []
    appended._resumed_usage = {}
    appended._checkpoint_manager = None
    appended._read_snapshot_payload = lambda path, manifest, unit, **kwargs: copy.deepcopy(
        source_payloads[unit.unit_id]
    )
    appended._log = lambda *args, **kwargs: None
    appended._copy_append_source_snapshots()
    appended_payloads = {
        index: json.loads((child_dir / f"persona_1_unit_{index}.json").read_text())
        for index in (0, 1)
    }
    # The missing target is built by the same deterministic fake method used to
    # create the clean prefix, then published under the child's build identity.
    target_payload, target_log = make_build(2, "child-build", child_dir)
    target_payload["append_source"] = {"run_id": "source", "build_id": "source-build"}
    target_payload["integrity_hash"] = MedMemoryBenchEvaluator._snapshot_integrity_hash(
        target_payload
    )
    (child_dir / "persona_1_unit_2.json").write_text(
        json.dumps(target_payload), encoding="utf-8"
    )
    appended_payloads[2] = target_payload
    appended._memory_build_logs.append({
        **target_log,
        "memory_size": target_payload["memory_size"],
    })
    for index in (0, 1):
        appended._record_source_build_metrics(units[index], appended_payloads[index])

    clean = object.__new__(MedMemoryBenchEvaluator)
    clean.method_config = appended.method_config
    clean._memory_build_logs = clean_logs
    clean._source_memory_build_logs = []
    clean._evaluation_units = units

    def normalized_build_report(report: dict) -> dict:
        report = copy.deepcopy(report)
        for unit in report["units"]:
            unit.pop("restored_from_snapshot", None)
        return report

    assert [
        MedMemoryBenchEvaluator._snapshot_semantic_hash(appended_payloads[index])
        for index in range(3)
    ] == [
        MedMemoryBenchEvaluator._snapshot_semantic_hash(clean_payloads[index])
        for index in range(3)
    ]
    assert normalized_build_report(appended._build_metrics_report()) == normalized_build_report(
        clean._build_metrics_report()
    )

    class SnapshotAgent:
        def __init__(self):
            self.memory = {}

        def supports_memory_snapshots(self):
            return True

        def import_memory_state(self, state, *, context_id):
            self.memory = copy.deepcopy(state)

    def query_evaluator(agent, unit, **kwargs):
        memories = agent.memory["system_state"]["memories"]
        answer = ",".join(item["memory_id"] for item in memories)
        return [MetricResult(
            query.query_id,
            query.query_type,
            1.0,
            True,
            answer,
            answer,
            question=query.question,
            retrieved_memories=[{"memory_id": item["memory_id"]} for item in memories],
            retrieved_count=len(memories),
            details={"retrieval_diagnostics": {"memory_ids": [
                item["memory_id"] for item in memories
            ]}},
        ) for query in unit.queries_to_evaluate]

    appended.agent_manager = SnapshotAgent()
    appended._memory_snapshot_path = lambda unit: child_dir / f"persona_1_unit_{unit.unit_id}.json"
    appended._supports_memory_snapshots = lambda: True
    appended._read_memory_snapshot = lambda unit: appended_payloads.get(unit.unit_id)
    appended._evaluate_unit_queries = lambda unit, **kwargs: query_evaluator(
        appended.agent_manager, unit, **kwargs
    )
    appended._evaluate_unit_with_checkpoint = lambda unit: (
        appended.agent_manager.import_memory_state(
            appended_payloads[unit.unit_id]["memory_state"], context_id=unit.context_id
        ) or appended._evaluate_unit_queries(unit)
    )
    append_results = [
        result.to_dict()
        for unit in units
        for result in appended._evaluate_append_unit(unit)
    ]

    clean_agent = SnapshotAgent()
    clean_results = []
    for unit in units:
        clean_agent.import_memory_state(
            clean_payloads[unit.unit_id]["memory_state"], context_id=unit.context_id
        )
        clean_results.extend(
            result.to_dict() for result in query_evaluator(clean_agent, unit)
        )
    assert append_results == clean_results


def test_thread_local_usage_capture_isolated_from_other_calls():
    from concurrent.futures import ThreadPoolExecutor

    tracker = get_usage_tracker()
    tracker.reset()

    def call(tokens):
        with tracker.capture() as captured:
            with tracker.phase("query"):
                with tracker.scope("query.answer_realtime"):
                    tracker.record_attempt()
                    tracker.record(LLMResponse("a", input_tokens=tokens, output_tokens=1))
        return captured.to_dict()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(call, [2, 7]))
    assert [item["input_tokens"] for item in results] == [2, 7]
    assert [item["attempted_calls"] for item in results] == [1, 1]
    assert tracker.get_stats()["query_phase"]["input_tokens"] == 9


def test_parallel_journal_restores_dataset_order_across_personas(tmp_path: Path):
    units = [
        EvaluationUnit(
            unit_id=unit_id, context_id=persona,
            sessions_to_inject=[],
            queries_to_evaluate=[SimpleNamespace(query_id=query_id)],
        )
        for unit_id, persona, query_id in (
            (0, 1, "q1"), (1, 1, "q2"), (2, 2, "q1"), (3, 2, "q2")
        )
    ]
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(2, 4, "independent")
    manager.set_query_order(units)
    for unit in reversed(units):
        query_id = unit.queries_to_evaluate[0].query_id
        result = MetricResult(query_id, "exact", 1.0, True, query_id, query_id)
        manager.mark_query_completed(query_id, result.to_dict(), persona_id=unit.context_id)
    rows = [json.loads(line) for line in manager.result_journal_path.read_text().splitlines()]
    assert [(row["persona_id"], row["result"]["query_id"]) for row in rows] == [
        ("2", "q2"), ("2", "q1"), ("1", "q2"), ("1", "q1")
    ]
    assert rows[0]["canonical_order"] == [3, 3, 0]

    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = restored
    evaluator._evaluation_units = units
    evaluator.dataset = None
    evaluator.aggregator = MetricsAggregator()
    evaluator.result_collector = ResultCollector()
    evaluator._load_checkpoint_results()
    assert [(context, result.query_id) for context in (1, 2)
            for result in evaluator.result_collector.get_results_by_context(context)] == [
        (1, "q1"), (1, "q2"), (2, "q1"), (2, "q2")
    ]


def test_parallel_journal_resume_publishes_clean_ordered_artifacts(tmp_path: Path):
    """Completion order may vary while restored reports remain canonical."""
    query_ids = ["q1", "q2", "q3", "q4", "q5"]
    units = [
        EvaluationUnit(
            unit_id=index,
            context_id=1,
            sessions_to_inject=[],
            queries_to_evaluate=[SimpleNamespace(query_id=query_id)],
        )
        for index, query_id in enumerate(query_ids)
    ]
    usage = {
        "input_tokens": 3,
        "output_tokens": 2,
        "visible_output_tokens": 2,
        "thinking_tokens": 0,
        "total_tokens": 5,
        "call_count": 1,
        "successful_calls": 1,
        "attempted_calls": 1,
        "failed_attempts": 0,
        "retry_count": 0,
        "operation_count": 1,
        "total_latency": 0.125,
    }

    def result_for(index: int) -> MetricResult:
        query_id = query_ids[index]
        return MetricResult(
            query_id,
            "exact",
            1.0,
            True,
            f"answer-{query_id}",
            f"gold-{query_id}",
            question=f"question-{query_id}",
            query_time=0.25,
            retrieved_memories=[{"memory_id": f"memory-{index}", "memory": f"fact-{index}"}],
            retrieved_count=1,
            details={
                "execution_usage": {"answer": copy.deepcopy(usage), "judge": copy.deepcopy(usage)},
                "method_retrieval": {
                    "retrieval_diagnostics_level": "full",
                    "selected_ids": [f"memory-{index}"],
                    "candidate_count": 1,
                },
            },
        )

    def make_manager(root: Path, completion_order: list[int], *, resume: bool = False):
        manager = MedMemoryBenchCheckpointManager("m", "model", root)
        manager.set_query_order(units)
        if resume:
            assert manager.load() is not None
        else:
            manager.create(1, len(units), "independent")
        for index in completion_order:
            item = result_for(index)
            manager.mark_query_completed(item.query_id, item.to_dict(), persona_id=1)
        return manager

    def publish(manager, root: Path):
        evaluator = object.__new__(MedMemoryBenchEvaluator)
        evaluator._checkpoint_manager = manager
        evaluator._evaluation_units = units
        evaluator.dataset = None
        evaluator.aggregator = MetricsAggregator()
        evaluator.result_collector = ResultCollector()
        evaluator._source_memory_build_logs = []
        evaluator._resumed_usage = {}
        evaluator._record_failure_usage = lambda _failure: None
        evaluator._load_checkpoint_results()

        restored = evaluator.result_collector.get_all_results()
        assert [item.query_id for item in restored] == query_ids
        report = EvaluationReport(
            method_name="m",
            model_name="model",
            dataset_name="medmemorybench",
            start_time="2026-01-01T00:00:00",
            end_time="2026-01-01T00:00:01",
            duration_seconds=1.0,
            summary=evaluator.aggregator.get_summary(),
            detailed_results=evaluator.aggregator.get_detailed_results(),
            metadata={
                "llm_usage": evaluator._ledger_usage_report(),
                "evaluation_coverage": {"expected_queries": len(units), "evaluated_queries": len(restored)},
            },
        )
        evaluator.result_collector.save_reports(
            report,
            root,
            [],
            use_method_subdir=False,
            artifact_prefix="medmemorybench_ordering",
        )
        return report, manager.get_usage_ledger()

    clean_root = tmp_path / "clean"
    clean_manager = make_manager(clean_root, list(range(len(units))))
    clean_report, clean_ledger = publish(clean_manager, clean_root)

    resumed_root = tmp_path / "resumed"
    # These records model parallel completion followed by process loss. The
    # second process appends the remaining work in a different completion order.
    make_manager(resumed_root, [2, 0])
    resumed_manager = make_manager(resumed_root, [4, 1, 3], resume=True)
    resumed_report, resumed_ledger = publish(resumed_manager, resumed_root)

    assert resumed_report.summary == clean_report.summary
    assert sorted(clean_ledger, key=lambda row: row["operation_id"]) == sorted(
        resumed_ledger, key=lambda row: row["operation_id"]
    )
    for name in (
        "medmemorybench_ordering_result.json",
        "medmemorybench_ordering_query_answer.json",
        "medmemorybench_ordering_retrieval_records.json",
        "medmemorybench_ordering_memory_build.json",
    ):
        assert _normalized_artifact(resumed_root / name) == _normalized_artifact(
            clean_root / name
        ), name

    clean_manifest = _normalized_artifact(clean_root / "artifact_manifest.json")
    resumed_manifest = _normalized_artifact(resumed_root / "artifact_manifest.json")
    for manifest in (clean_manifest, resumed_manifest):
        for artifact in manifest["artifacts"]:
            content = (clean_root if manifest is clean_manifest else resumed_root) / artifact["filename"]
            assert hashlib.sha256(content.read_bytes()).hexdigest() == artifact["sha256"]
            # The result file embeds live file mtimes, so its raw content hash
            # may differ while its normalized scientific artifact is equal.
            artifact["sha256"] = "<validated-content-hash>"
    assert resumed_manifest == clean_manifest

    query_answers = json.loads(
        (resumed_root / "medmemorybench_ordering_query_answer.json").read_text()
    )
    assert [query["query_id"] for query in query_answers["queries"]] == query_ids
    retrieval_records = json.loads(
        (resumed_root / "medmemorybench_ordering_retrieval_records.json").read_text()
    )
    assert [record["query_id"] for record in retrieval_records["records"]] == query_ids


def test_deferred_judge_deduplication_is_persona_scoped():
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._deferred_judges = [{"persona_id": 1, "query_id": "q1"}]
    assert evaluator._is_deferred_judge_query("q1", 1)
    assert not evaluator._is_deferred_judge_query("q1", 2)


def test_batch_request_identity_is_persona_scoped_and_legacy_safe():
    from utils.vertex_batch import make_request_id

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(method_name="m")
    query = SimpleNamespace(query_id="q1")
    evaluator._evaluation_units = [
        EvaluationUnit(unit_id=0, context_id=1, sessions_to_inject=[], queries_to_evaluate=[query]),
        EvaluationUnit(unit_id=0, context_id=2, sessions_to_inject=[], queries_to_evaluate=[query]),
    ]
    request_1, _ = evaluator._query_batch_request_identity("query", 1, 0, "q1")
    request_2, _ = evaluator._query_batch_request_identity("query", 2, 0, "q1")
    assert request_1 != request_2

    class EmptyManifestClient:
        def get_saved_requests(self, stage):
            return []

    assert evaluator._query_unit_batch_stage(
        EmptyManifestClient(), 1, 0, ["q1"]
    ) == "query-unit-1-0"

    class LegacyManifestClient:
        def get_saved_requests(self, stage):
            return (
                [SimpleNamespace(
                    request_id=make_request_id("query", "m:0:q1"), metadata={}
                )]
                if stage == "query-unit-0" else []
            )

    assert evaluator._query_unit_batch_stage(
        LegacyManifestClient(), 2, 0, ["q1"]
    ) == "query-unit-0"

    legacy_id = make_request_id("query", "m:0:q1")
    legacy_request = SimpleNamespace(
        request_id=legacy_id,
        metadata={"query_id": "q1", "unit_id": 0},
    )

    class SavedBatchClient:
        def get_saved_requests(self, stage):
            return [legacy_request]

        def get_saved_request(self, stage, request_id):
            return legacy_request if request_id == legacy_id else None

    with pytest.raises(VertexBatchError, match="multiple personas"):
        evaluator._query_batch_request_identity(
            "query", 1, 0, "q1", batch_client=SavedBatchClient(), stage="query-final"
        )

    legacy_request.metadata["context_id"] = 2
    resolved_id, resolved = evaluator._query_batch_request_identity(
        "query", 2, 0, "q1", batch_client=SavedBatchClient(), stage="query-final"
    )
    assert resolved_id == legacy_id
    assert resolved is legacy_request


def test_snapshot_restores_canonical_session_build_telemetry_once():
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._source_memory_build_logs = []
    evaluator._resumed_usage = {}
    unit = EvaluationUnit(unit_id=2, context_id=1, sessions_to_inject=[], queries_to_evaluate=[])
    canonical = {
        "unit_id": 2, "context_id": 1, "session_ids": ["src_p1_r0"],
        "session_count": 1, "total_time": 1.5,
        "session_builds": [{"source_uid": "src_p1_r0", "build_result": {"stored_content": "fact"}}],
        "build_metrics": {"usage": {"memorize_phase": {"input_tokens": 4, "output_tokens": 2, "call_count": 1}}},
    }
    payload = {"memory_build_telemetry": canonical, "memory_size": {"bytes": 12}}
    evaluator._record_source_build_metrics(unit, payload)
    evaluator._record_source_build_metrics(unit, payload)
    assert evaluator._source_memory_build_logs == [{**canonical, "memory_size": {"bytes": 12}}]
    assert evaluator._resumed_usage["memorize_phase"]["input_tokens"] == 4


def test_legacy_snapshot_build_log_deduplication_is_persona_scoped(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(2, 0, "independent")
    existing_log = {
        "unit_id": 0,
        "context_id": 1,
        "session_count": 1,
        "build_metrics": {"usage": {"memorize_phase": {"input_tokens": 2}}},
    }
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator._source_memory_build_logs = [copy.deepcopy(existing_log)]
    evaluator._resumed_usage = {}
    evaluator._record_source_build_metrics(
        EvaluationUnit(
            unit_id=0,
            context_id=2,
            sessions_to_inject=[],
            queries_to_evaluate=[],
        ),
        {
            "memory_build_time": 0.5,
            "memory_build_metrics": {
                "usage": {"memorize_phase": {"input_tokens": 3}}
            },
            "memory_size": {"bytes": 20},
        },
    )

    assert [
        (row["context_id"], row["unit_id"])
        for row in evaluator._source_memory_build_logs
    ] == [(1, 0), (2, 0)]
    assert [row["operation_id"] for row in manager.get_usage_ledger()] == [
        "memory:2:0:build"
    ]


def test_memory_unit_snapshot_resume_preserves_build_telemetry_without_rewriting(
    tmp_path: Path,
):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path / "checkpoint")
    manager.create(1, 0, "independent")
    usage = {
        "memorize_phase": {
            "input_tokens": 4,
            "output_tokens": 2,
            "total_tokens": 6,
            "call_count": 1,
            "successful_calls": 1,
            "attempted_calls": 1,
            "operation_count": 1,
            "total_latency": 0.25,
        },
        "operations": {"memorize": {"fake.update": {
            "input_tokens": 4,
            "output_tokens": 2,
            "total_tokens": 6,
            "call_count": 1,
            "successful_calls": 1,
            "attempted_calls": 1,
            "operation_count": 1,
            "total_latency": 0.25,
        }}},
    }
    operation_id = "memory:1:0:source-7:build"
    manager.record_usage(
        operation_id,
        phase="memory",
        operation="build_session",
        usage=usage,
    )
    session_record = {
        "source_uid": "source-7",
        "session_index": 0,
        "build_result": {
            "stored_content": "durable fact",
            "all_passages": [{"id": "p1"}],
        },
        "wall_time_seconds": 0.25,
        "build_metrics": {"wall_time_seconds": 0.25, "usage": usage},
        "usage_operation_id": operation_id,
    }
    build_metrics = {"wall_time_seconds": 0.25, "usage": usage}
    memory_size = {
        "measurement": "serialized_memory_state",
        "bytes": 64,
        "memory_entry_count": 1,
    }
    feature_configuration = {"features": {"base_memory": True}}
    canonical_log = {
        "unit_id": 0,
        "context_id": 1,
        "session_ids": ["source-7"],
        "session_count": 1,
        "total_time": 0.25,
        "total_passages": 1,
        "session_builds": [session_record],
        "build_metrics": build_metrics,
        "usage_ledger_operations": [operation_id],
        "feature_configuration": feature_configuration,
    }
    snapshot = {
        "memory_build_time": 0.25,
        "memory_build_metrics": build_metrics,
        "memory_build_telemetry": canonical_log,
        "memory_size": memory_size,
        "memory_state": {"system_state": {"memories": [{"id": "m1"}]}},
        "usage_ledger_operations": [operation_id],
    }
    imported = []

    class SnapshotAgent:
        def supports_memory_snapshots(self):
            return True

        def import_memory_state(self, state, *, context_id):
            imported.append((copy.deepcopy(state), context_id))

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.execution_stage = "memory"
    evaluator.method_config = SimpleNamespace(
        method_name="snapshot_fixture",
        model=SimpleNamespace(provider="fake", name="model"),
    )
    evaluator.dry_run = False
    evaluator.resume = True
    evaluator.force_resume = False
    evaluator.agent_manager = SnapshotAgent()
    evaluator._checkpoint_manager = manager
    evaluator._memory_snapshot_manifest = {"build_id": "build-1"}
    evaluator._source_memory_build_logs = [copy.deepcopy(canonical_log)]
    evaluator._memory_build_logs = []
    evaluator._resumed_usage = {}
    evaluator._read_memory_snapshot = lambda _unit: copy.deepcopy(snapshot)
    snapshot_path = tmp_path / "memory" / "persona_1_unit_0.json"
    evaluator._memory_snapshot_path = lambda _unit: snapshot_path
    rewrites = []
    evaluator._save_and_restore_unit_memory = lambda *args, **kwargs: (
        rewrites.append(True) or snapshot_path
    )
    evaluator._method_feature_configuration = lambda: feature_configuration
    evaluator._log = lambda *args, **kwargs: None
    unit = EvaluationUnit(
        unit_id=0,
        context_id=1,
        sessions_to_inject=[
            MedSession(
                session_id=7,
                source_uid="source-7",
                benchmark_session_id=7,
                content="patient reports a symptom",
            )
        ],
        queries_to_evaluate=[],
    )

    assert evaluator._evaluate_unit_with_checkpoint(unit) == []
    assert imported == [(snapshot["memory_state"], 1)]
    assert rewrites == []
    restored_log = evaluator._memory_build_logs[0]
    assert restored_log["session_builds"] == [session_record]
    assert restored_log["build_metrics"] == build_metrics
    assert restored_log["memory_size"] == memory_size
    assert manager.get_completed_memory_builds()[0]["session_builds"] == [session_record]
    assert [row["operation_id"] for row in manager.get_usage_ledger()] == [operation_id]


def test_append_snapshot_restore_does_not_duplicate_build_ledger_rows(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    usage = {"memorize_phase": {"input_tokens": 9, "output_tokens": 4, "call_count": 1}}
    assert manager.record_usage(
        "memory:1:7:build", phase="memory", operation="build", usage=usage
    )
    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    assert not restored.record_usage(
        "memory:1:7:build", phase="memory", operation="build", usage=usage,
        restored_from_snapshot=True,
    )
    assert len(restored.get_usage_ledger()) == 1


def test_snapshot_restore_prefers_per_session_build_ledger_operations(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator._source_memory_build_logs = []
    evaluator._resumed_usage = {}
    unit = EvaluationUnit(unit_id=7, context_id=1, sessions_to_inject=[], queries_to_evaluate=[])
    session_usage = {"memorize_phase": {"input_tokens": 3, "output_tokens": 1, "call_count": 1}}
    payload = {
        "memory_build_metrics": {"usage": {"memorize_phase": {"input_tokens": 3, "output_tokens": 1}}},
        "memory_build_telemetry": {
            "unit_id": 7, "context_id": 1,
            "usage_ledger_operations": ["memory:1:7:s1:build"],
            "session_builds": [{"source_uid": "s1", "build_metrics": {"usage": session_usage}}],
            "build_metrics": {"usage": session_usage},
        },
        "memory_size": {"bytes": 1},
    }
    evaluator._record_source_build_metrics(unit, payload)
    rows = manager.get_usage_ledger()
    assert [row["operation_id"] for row in rows] == ["memory:1:7:s1:build"]


def test_staged_snapshot_restore_reuses_staged_build_operation_id(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator._source_memory_build_logs = []
    evaluator._resumed_usage = {}
    unit = EvaluationUnit(unit_id=7, context_id=1, sessions_to_inject=[], queries_to_evaluate=[])
    usage = {"memorize_phase": {"input_tokens": 5, "output_tokens": 2, "call_count": 1}}
    payload = {
        "memory_build_metrics": {"usage": usage},
        "memory_build_telemetry": {
            "unit_id": 7,
            "context_id": 1,
            "usage_ledger_operations": ["memory:1:7:staged_build"],
            "session_builds": [{
                "source_uid": "s1",
                "usage_operation_id": "memory:1:7:staged_build",
                "build_metrics": {"usage": usage},
            }],
            "build_metrics": {"usage": usage},
        },
        "memory_size": {"bytes": 1},
    }
    evaluator._record_source_build_metrics(unit, payload)
    rows = manager.get_usage_ledger()
    assert [row["operation_id"] for row in rows] == ["memory:1:7:staged_build"]
    assert rows[0]["operation"] == "build_staged"


def test_terminal_api_failure_journal_survives_restart(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    failure = {"phase": "judge", "query_id": "q1", "duration_seconds": 1.25}
    manager.record_api_failure(failure)
    with manager.api_failure_path.open("a", encoding="utf-8") as handle:
        handle.write('{"schema_version":1,"failure":')
    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    assert restored.get_api_failures() == [failure]


def test_failure_accounting_is_durable_and_exactly_once(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    usage = {
        "attempted_calls": 3, "failed_attempts": 2, "retry_count": 2,
        "failure_duration_seconds": 1.5,
    }
    assert manager.record_usage(
        "failure:f1", phase="query", operation="query.failure",
        status="failed", usage=usage, failure_id="f1",
    )
    assert not manager.record_usage(
        "failure:f1", phase="query", operation="query.failure",
        status="failed", usage=usage, failure_id="f1",
    )
    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    rows = restored.get_usage_ledger()
    assert len(rows) == 1
    assert rows[0]["usage"]["retry_count"] == 2


def test_failure_duration_uses_ledger_once(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    manager.record_usage(
        "failure:f1", phase="query", operation="query.failure",
        status="failed", usage={"failure_duration_seconds": 2.0}, failure_id="f1",
    )
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator._api_failure_duration_seconds = 2.0
    assert evaluator._retry_failure_duration(
        {"total": {"failure_duration_seconds": 2.0}}
    ) == 2.0


def test_identical_terminal_failures_count_each_retry_round_once(
    tmp_path: Path,
):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator._api_failures = []
    evaluator._api_failure_duration_seconds = 0.0
    evaluator._api_failure_lock = threading.Lock()
    evaluator._record_api_failure(
        "query",
        {"error_type": "Timeout", "error_message": "provider timeout", "attempts": 2},
        failure_duration_seconds=1.25,
        query_id="q1",
        context_id=1,
        unit_id=0,
    )
    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    recovering = object.__new__(MedMemoryBenchEvaluator)
    recovering._checkpoint_manager = restored
    recovering._evaluation_units = []
    recovering._api_failures = restored.get_api_failures()
    recovering._api_failure_duration_seconds = 0.0
    recovering._source_memory_build_logs = []
    recovering._resumed_usage = {}
    recovering.aggregator = MetricsAggregator()
    recovering.result_collector = ResultCollector()
    recovering._load_checkpoint_results()

    # A resumed retry that fails with the same error is a second observed
    # failure event, not a duplicate recovery write.
    recovering._record_api_failure(
        "query",
        {"error_type": "Timeout", "error_message": "provider timeout", "attempts": 2},
        failure_duration_seconds=1.25,
        query_id="q1",
        context_id=1,
        unit_id=0,
    )
    failures = restored.get_api_failures()
    assert len(failures) == 2
    assert [item["failure_occurrence"] for item in failures] == [1, 2]
    assert len({item["failure_id"] for item in failures}) == 2
    rows = restored.get_usage_ledger()
    assert len(rows) == 2
    assert all(row["usage"]["attempted_calls"] == 2 for row in rows)
    assert all(row["usage"]["operation_count"] == 1 for row in rows)
    assert recovering._api_failure_duration_seconds == 2.5

    restored_again = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored_again.load() is not None
    repeated_recovery = object.__new__(MedMemoryBenchEvaluator)
    repeated_recovery._checkpoint_manager = restored_again
    repeated_recovery._evaluation_units = []
    repeated_recovery._api_failures = []
    repeated_recovery._api_failure_duration_seconds = 0.0
    repeated_recovery._source_memory_build_logs = []
    repeated_recovery._resumed_usage = {}
    repeated_recovery.aggregator = MetricsAggregator()
    repeated_recovery.result_collector = ResultCollector()
    repeated_recovery._load_checkpoint_results()
    assert len(restored_again.get_api_failures()) == 2
    assert len(restored_again.get_usage_ledger()) == 2
    assert repeated_recovery._api_failure_duration_seconds == 2.5


def test_failure_journal_backfills_missing_usage_row_after_restart(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    manager.create(1, 1, "independent")
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = manager
    evaluator._api_failures = []
    evaluator._api_failure_duration_seconds = 0.0

    original_record_usage = manager.record_usage

    def crash_before_usage_commit(*args, **kwargs):
        raise RuntimeError("crash after durable failure journal")

    manager.record_usage = crash_before_usage_commit
    with pytest.raises(RuntimeError, match="durable failure journal"):
        evaluator._record_api_failure(
            "query",
            {"error_type": "Timeout", "error_message": "retry exhausted", "attempts": 3},
            failure_duration_seconds=1.75,
            query_id="q1",
            context_id=1,
            unit_id=0,
            operation_count=2,
        )
    manager.record_usage = original_record_usage

    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path)
    assert restored.load() is not None
    recovering = object.__new__(MedMemoryBenchEvaluator)
    recovering._checkpoint_manager = restored
    recovering._evaluation_units = []
    recovering.aggregator = MetricsAggregator()
    recovering.result_collector = ResultCollector()
    recovering._source_memory_build_logs = []
    recovering._resumed_usage = {}
    recovering._load_checkpoint_results()

    rows = [
        row for row in restored.get_usage_ledger()
        if row["operation_id"].startswith("failure:")
    ]
    assert len(rows) == 1
    assert rows[0]["usage"] == {
        "attempted_calls": 3,
        "failed_attempts": 3,
        "retry_count": 2,
        "operation_count": 2,
        "failure_duration_seconds": 1.75,
    }


def test_legacy_resume_identity_ignores_execution_policy_changes():
    method = MethodConfig.from_dict({
        "method_name": "fake",
        "method_type": "agentic_memory",
        "model": {"name": "model", "provider": "openai"},
    })
    dataset = DatasetConfig.from_dict({"dataset_name": "medmemorybench"})
    evaluator = object.__new__(Evaluator)
    evaluator.method_config_name = "method"
    evaluator.dataset_config_name = "dataset"
    evaluator.method_config = method
    evaluator.dataset_config = dataset
    evaluator.execution_stage = "query"
    evaluator.retrieval_only = False
    evaluator.reindex_embedding = False
    evaluator.append = False
    evaluator.append_persona = None
    evaluator.append_unit = None
    evaluator.dry_run = False
    evaluator.batch_api = True
    evaluator.batch_gcs_uri = "gs://bucket"
    evaluator.memory_run = None
    evaluator.memory_source_run_dir = None
    old = {
        "method_config_name": "method",
        "dataset_config_name": "dataset",
        "method_config": evaluator._config_value(method),
        "dataset_config": evaluator._config_value(dataset),
        "judge_configuration": evaluator._judge_configuration(),
        "execution": {
            "stage": "query", "retrieval_only": False, "reindex_embedding": False,
            "append": False, "append_persona": None, "append_unit": None,
            "dry_run": False, "batch_api": True, "batch_gcs_uri": "gs://bucket",
            "memory_run": None, "memory_source_run_dir": None,
            "batch_wait": False, "workers": 8, "query_workers": 4,
        },
    }
    evaluator.batch_wait = True
    evaluator.workers = 1
    evaluator.query_workers = 1
    assert evaluator._legacy_resume_semantics_match(old)
    changed = dict(old)
    changed["method_config"] = evaluator._config_value(
        MethodConfig.from_dict({
            "method_name": "fake", "method_type": "agentic_memory",
            "model": {"name": "different", "provider": "openai"},
        })
    )
    assert not evaluator._legacy_resume_semantics_match(changed)


def test_query_hash_excludes_irrelevant_build_settings_but_tracks_query_semantics():
    base = MethodConfig.from_dict({
        "method_name": "fake", "method_type": "rag",
        "model": {"name": "answer-a", "provider": "openai"},
        "build_config": {"irrelevant_build_setting": 1},
        "retrieval_config": {"top_k": 4},
    })
    dataset = DatasetConfig.from_dict({"dataset_name": "medmemorybench"})
    build_changed = MethodConfig.from_dict({
        "method_name": "fake", "method_type": "rag",
        "model": {"name": "answer-a", "provider": "openai"},
        "build_config": {"irrelevant_build_setting": 2},
        "retrieval_config": {"top_k": 4},
    })
    retrieval_changed = MethodConfig.from_dict({
        "method_name": "fake", "method_type": "rag",
        "model": {"name": "answer-a", "provider": "openai"},
        "build_config": {"irrelevant_build_setting": 1},
        "retrieval_config": {"top_k": 8},
    })
    answer_changed = MethodConfig.from_dict({
        "method_name": "fake", "method_type": "rag",
        "model": {"name": "answer-b", "provider": "openai"},
        "build_config": {"irrelevant_build_setting": 1},
        "retrieval_config": {"top_k": 4},
    })
    assert compute_query_config_hash(base, dataset) == compute_query_config_hash(build_changed, dataset)
    assert compute_query_config_hash(base, dataset) != compute_query_config_hash(retrieval_changed, dataset)
    assert compute_query_config_hash(base, dataset) != compute_query_config_hash(answer_changed, dataset)


def test_legacy_build_hash_query_checkpoint_rejects_semantic_change_without_snapshot(
    tmp_path: Path,
):
    base = MethodConfig.from_dict({
        "method_name": "fake",
        "method_type": "rag",
        "model": {"name": "answer", "provider": "openai"},
        "retrieval_config": {"top_k": 4},
    })
    changed = MethodConfig.from_dict({
        "method_name": "fake",
        "method_type": "rag",
        "model": {"name": "answer", "provider": "openai"},
        "retrieval_config": {"top_k": 8},
    })
    dataset = DatasetConfig.from_dict({"dataset_name": "medmemorybench"})
    legacy = MedMemoryBenchCheckpointManager(
        "fake", "answer", tmp_path,
        config_hash=compute_build_config_hash(base, dataset),
        config_hash_kind="build",
    )
    legacy.create(1, 1, "independent")

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = MedMemoryBenchCheckpointManager(
        "fake", "answer", tmp_path,
        config_hash=compute_query_config_hash(changed, dataset),
        config_hash_kind="query",
    )
    evaluator.output_dir = tmp_path
    evaluator.execution_stage = "query"
    evaluator.method_config = changed
    evaluator.dataset_config = dataset
    evaluator.force_resume = False
    evaluator._log = lambda *args, **kwargs: None
    with pytest.raises(ValueError, match="incompatible"):
        evaluator._try_resume_from_checkpoint()
    assert legacy.checkpoint_path.is_file()


def test_legacy_query_checkpoint_without_saved_judge_identity_is_preserved(
    tmp_path: Path,
):
    method = MethodConfig.from_dict({
        "method_name": "fake",
        "method_type": "rag",
        "model": {"name": "answer", "provider": "openai"},
        "retrieval_config": {"top_k": 4},
    })
    dataset = DatasetConfig.from_dict({"dataset_name": "medmemorybench"})
    manager = MedMemoryBenchCheckpointManager(
        "fake", "answer", tmp_path / "checkpoints",
        config_hash=compute_build_config_hash(method, dataset),
        config_hash_kind="build",
    )
    checkpoint = manager.create(1, 0, "independent")
    old_hash = checkpoint.config_hash
    (tmp_path / "run_config.json").write_text(json.dumps({
        "method_config": {"raw_config": method.raw_config},
        "dataset_config": {"raw_config": dataset.raw_config},
        # Legacy run config predates persisted judge identity.
    }), encoding="utf-8")

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = MedMemoryBenchCheckpointManager(
        "fake", "answer", tmp_path / "checkpoints",
        config_hash=compute_query_config_hash(method, dataset),
        config_hash_kind="query",
    )
    evaluator.output_dir = tmp_path
    evaluator.execution_stage = "query"
    evaluator.method_config = method
    evaluator.dataset_config = dataset
    evaluator.force_resume = False
    evaluator._log = lambda *args, **kwargs: None

    with pytest.raises(ValueError, match="incompatible"):
        evaluator._try_resume_from_checkpoint()
    assert manager.checkpoint_path.is_file()
    preserved = json.loads(manager.checkpoint_path.read_text(encoding="utf-8"))
    assert preserved["config_hash"] == old_hash


def test_legacy_query_checkpoint_migrates_with_matching_saved_judge_identity(
    tmp_path: Path,
):
    method = MethodConfig.from_dict({
        "method_name": "fake",
        "method_type": "rag",
        "model": {"name": "answer", "provider": "openai"},
        "retrieval_config": {"top_k": 4},
    })
    dataset = DatasetConfig.from_dict({"dataset_name": "medmemorybench"})
    manager = MedMemoryBenchCheckpointManager(
        "fake", "answer", tmp_path / "checkpoints",
        config_hash=compute_build_config_hash(method, dataset),
        config_hash_kind="build",
    )
    manager.create(1, 0, "independent")
    (tmp_path / "run_config.json").write_text(json.dumps({
        "method_config": {"raw_config": method.raw_config},
        "dataset_config": {"raw_config": dataset.raw_config},
        "judge_configuration": Evaluator._judge_configuration(),
    }), encoding="utf-8")

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._checkpoint_manager = MedMemoryBenchCheckpointManager(
        "fake", "answer", tmp_path / "checkpoints",
        config_hash=compute_query_config_hash(method, dataset),
        config_hash_kind="query",
    )
    evaluator.output_dir = tmp_path
    evaluator.execution_stage = "query"
    evaluator.method_config = method
    evaluator.dataset_config = dataset
    evaluator.force_resume = False
    evaluator._load_checkpoint_results = lambda: None
    evaluator._log = lambda *args, **kwargs: None

    assert evaluator._try_resume_from_checkpoint()
    assert evaluator._checkpoint_manager._checkpoint.config_hash == compute_query_config_hash(
        method, dataset
    )
    assert evaluator._checkpoint_manager._checkpoint.config_hash_kind == "query"


@pytest.mark.parametrize("interrupt_after", [1, 24, 25, 26])
def test_clean_and_interrupted_query_prefixes_have_identical_durable_results(
    tmp_path: Path, interrupt_after: int
):
    def run_queries(root: Path, stop_after: int | None = None):
        manager = MedMemoryBenchCheckpointManager("m", "model", root)
        if not manager.exists():
            manager.create(1, 30, "independent")
        else:
            assert manager.load() is not None
        class UsageAgent(_FakeStagedAgent):
            def answer_prepared_query(self, staged_query):
                value = super().answer_prepared_query(staged_query)
                value["answer_usage"] = {
                    "query_phase": {
                        "input_tokens": 2, "output_tokens": 1,
                        "total_tokens": 3, "call_count": 1,
                        "attempted_calls": 1, "operation_count": 1,
                    },
                    "operations": {"query": {"query.answer_realtime": {
                        "input_tokens": 2, "output_tokens": 1,
                        "total_tokens": 3, "call_count": 1,
                        "attempted_calls": 1, "operation_count": 1,
                    }}},
                }
                return value

        agent = UsageAgent()
        evaluator = object.__new__(MedMemoryBenchEvaluator)
        evaluator._checkpoint_manager = manager
        evaluator.agent_manager = agent
        evaluator.method_config = SimpleNamespace(method_name="m")
        evaluator.dry_run = False
        evaluator.retrieval_only = False
        evaluator._format_query_prompt = lambda **kwargs: kwargs["question"]
        evaluator._answer_query_kwargs = lambda query: {}
        evaluator._query_artifact_references = lambda **kwargs: {}
        evaluator._log = lambda *args, **kwargs: None
        scores = []

        def score(query, response, **kwargs):
            scores.append(query.query_id)
            return MetricResult(
                query.query_id, query.query_type, 1.0, True,
                response["output"], response["output"], question=query.question,
            )

        evaluator._score_agent_response = score
        results = []
        for index in range(30):
            query = SimpleNamespace(
                query_id=f"q{index + 1}", question=f"question-{index + 1}",
                query_type="exact",
            )
            if manager.is_query_completed(query.query_id, persona_id=1):
                continue
            result = evaluator._evaluate_query_staged(query, 1, unit_id=index)
            manager.mark_query_completed(query.query_id, result.to_dict(), persona_id=1)
            results.append(result.to_dict())
            if stop_after is not None and index + 1 == stop_after:
                break
        return manager, agent, scores, results

    clean_root = tmp_path / "clean"
    resumed_root = tmp_path / "resumed"
    clean_manager, _, clean_scores, _ = run_queries(clean_root)
    resumed_manager, first_agent, first_scores, _ = run_queries(resumed_root, interrupt_after)
    final_manager, second_agent, second_scores, _ = run_queries(resumed_root)
    clean_results = clean_manager.get_completed_results()[1]
    resumed_results = final_manager.get_completed_results()[1]
    assert clean_results == resumed_results
    assert len(second_scores) == 30 - interrupt_after
    assert len(first_scores) == interrupt_after
    assert first_agent.answers == interrupt_after
    assert second_agent.answers == 30 - interrupt_after
    assert len(clean_scores) == len(resumed_results)
    assert clean_manager.get_usage_ledger() == final_manager.get_usage_ledger()


def test_repeated_resume_keeps_results_and_usage_exactly_once(tmp_path: Path):
    query_list = [
        SimpleNamespace(
            query_id=f"q{index}", query_type="exact",
            question=f"question-{index}", metadata={},
        )
        for index in range(1, 5)
    ]
    units = [
        EvaluationUnit(
            unit_id=index,
            context_id=1,
            sessions_to_inject=[],
            queries_to_evaluate=[query],
        )
        for index, query in enumerate(query_list)
    ]

    class UsageAgent:
        def __init__(self):
            self.prepares = 0
            self.answers = 0

        def prepare_query(self, **kwargs):
            self.prepares += 1
            tracker = get_usage_tracker()
            with tracker.phase("query"), tracker.scope("query.retrieval_preparation"):
                tracker.record_attempt()
                tracker.record(LLMResponse("prepared", input_tokens=2, output_tokens=1))
            return {"messages": [{"role": "user", "content": kwargs["message"]}]}

        def answer_prepared_query(self, staged_query):
            self.answers += 1
            tracker = get_usage_tracker()
            with tracker.phase("query"), tracker.scope("query.answer_realtime"):
                tracker.record_attempt()
                tracker.record(LLMResponse("answer", input_tokens=3, output_tokens=2))
            return {
                "output": staged_query["messages"][0]["content"],
                "query_time": 0.5,
                "retrieved_memories": [],
                "retrieved_count": 0,
                "extra": {},
            }

    def run_invocation(root: Path, stop_after_new: int | None = None):
        manager = MedMemoryBenchCheckpointManager("m", "model", root)
        if manager.exists():
            assert manager.load() is not None
        else:
            manager.create(1, len(query_list), "independent")
        manager.set_query_order(units)

        agent = UsageAgent()
        evaluator = object.__new__(MedMemoryBenchEvaluator)
        evaluator._checkpoint_manager = manager
        evaluator.agent_manager = agent
        evaluator.method_config = SimpleNamespace(
            method_name="m", model=SimpleNamespace(provider="fake", name="fake")
        )
        evaluator.dry_run = False
        evaluator.retrieval_only = False
        evaluator._format_query_prompt = lambda **kwargs: kwargs["question"]
        evaluator._answer_query_kwargs = lambda query: {}
        evaluator._query_artifact_references = lambda **kwargs: {}
        evaluator._log = lambda *args, **kwargs: None
        evaluator._evaluation_units = units
        def deterministic_usage(captured, phase, operation):
            phase_key = {"memory": "memorize_phase", "query": "query_phase", "judge": "judge_phase"}[phase]
            payload = {
                "input_tokens": 2 if operation.endswith("preparation") else 3,
                "output_tokens": 1,
                "visible_output_tokens": 1,
                "thinking_tokens": 0,
                "total_tokens": 3 if operation.endswith("preparation") else 4,
                "call_count": 1,
                "successful_calls": 1,
                "attempted_calls": 1,
                "operation_count": 1,
                "total_latency": 0.125,
            }
            return {
                phase_key: payload,
                "operations": {phase: {operation: payload}},
            }

        evaluator._captured_usage = deterministic_usage
        evaluator.aggregator = MetricsAggregator()
        evaluator.result_collector = ResultCollector()
        evaluator._api_failures = []
        evaluator._api_failure_duration_seconds = 0.0
        evaluator._source_memory_build_logs = []
        evaluator._resumed_usage = {}

        def score(query, response, **kwargs):
            execution_usage = copy.deepcopy(kwargs["execution_usage"])
            execution_usage["judge"] = {
                "judge_phase": {
                    "input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                    "call_count": 1, "successful_calls": 1,
                    "attempted_calls": 1, "operation_count": 1,
                }
            }
            return MetricResult(
                query.query_id, query.query_type, 1.0, True,
                response["output"], response["output"],
                question=query.question,
                details={"execution_usage": execution_usage},
            )

        evaluator._score_agent_response = score
        if manager.get_completed_results():
            evaluator._load_checkpoint_results()
        completed_this_invocation = 0
        for unit in units:
            query = unit.queries_to_evaluate[0]
            if manager.is_query_completed(query.query_id, persona_id=unit.context_id):
                continue
            result = evaluator._evaluate_query_staged(
                query, unit.context_id, unit_id=unit.unit_id
            )
            manager.mark_query_completed(
                query.query_id, result.to_dict(), persona_id=unit.context_id
            )
            completed_this_invocation += 1
            if stop_after_new is not None and completed_this_invocation >= stop_after_new:
                break
        return manager

    clean = run_invocation(tmp_path / "clean")
    resumed_root = tmp_path / "resumed"
    for stop_after in (1, 1, 1, None):
        resumed = run_invocation(resumed_root, stop_after)

    assert clean.get_completed_results() == resumed.get_completed_results()
    assert clean.get_usage_ledger() == resumed.get_usage_ledger()


def test_outer_commit_retains_checkpoint_and_hashes_receipt(tmp_path: Path):
    evaluator = object.__new__(Evaluator)
    evaluator.output_dir = tmp_path
    evaluator.execution_stage = "query"
    evaluator.method_config = SimpleNamespace(
        method_name="m", model=SimpleNamespace(name="model")
    )
    manifest = tmp_path / "artifact_manifest.json"
    manifest.write_text('{"status":"published"}', encoding="utf-8")
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path / "checkpoints")
    manager.create(1, 0, "independent")
    evaluator._complete_medmemorybench_checkpoint()
    assert manager.checkpoint_path.is_file()
    receipt = json.loads(manager.checkpoint_path.with_name("completion_receipt.json").read_text())
    assert receipt["status"] == "completed"
    assert receipt["artifact_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert receipt["finalization"]["state"] == "COMPLETE"


def test_artifact_publication_boundary_is_durable_before_outer_completion(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager("m", "model", tmp_path / "checkpoints")
    manager.create(1, 0, "independent")
    manager.mark_artifacts_published("manifest-hash")
    restored = MedMemoryBenchCheckpointManager("m", "model", tmp_path / "checkpoints")
    checkpoint = restored.load()
    assert checkpoint is not None
    assert checkpoint.status == "artifacts_published"
    assert checkpoint.finalization["state"] == "ARTIFACTS_PUBLISHED"
    assert checkpoint.finalization["artifact_manifest_sha256"] == "manifest-hash"


def test_outer_complete_run_without_receipt_resumes_and_finishes_commit(
    tmp_path: Path, monkeypatch
):
    method = MethodConfig.from_dict({
        "method_name": "memfolio",
        "method_type": "agentic_memory",
        "model": {"provider": "openai", "name": "fake"},
    })
    dataset = DatasetConfig.from_dict({"dataset_name": "medmemorybench"})

    def create_outer(resume: bool = False):
        return Evaluator(
            method_config=method,
            dataset_config=dataset,
            output_dir=tmp_path,
            resume=resume,
            verbose=False,
            method_config_name="fake-method",
            dataset_config_name="medmemorybench",
        )

    first = create_outer()
    report = EvaluationReport(
        method_name="memfolio",
        model_name="fake",
        dataset_name="medmemorybench",
        start_time="t0",
        end_time="t1",
        duration_seconds=1.0,
        summary={"total": 0, "correct": 0, "overall_accuracy": 0.0},
        metadata={"api_failures": [], "timing_semantics": {}, "evaluation_coverage": {}},
    )
    ResultCollector().save_reports(
        report,
        first.output_dir,
        [],
        use_method_subdir=False,
        artifact_prefix=f"medmemorybench_{first.output_dir.name}",
    )
    manager = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", first.output_dir / "checkpoints"
    )
    manager.create(1, 0, "independent")
    manifest_bytes = (first.output_dir / "artifact_manifest.json").read_bytes()
    manager.mark_artifacts_published(hashlib.sha256(manifest_bytes).hexdigest())
    assert manager.load().status == "artifacts_published"
    first._write_run_config(status="complete")
    assert not manager.checkpoint_path.with_name("completion_receipt.json").exists()

    resumed = create_outer(resume=True)
    assert resumed.output_dir == first.output_dir
    monkeypatch.setitem(DATASET_EVALUATOR_REGISTRY, "medmemorybench", lambda **kwargs: report)
    resumed.run()

    receipt_path = manager.checkpoint_path.with_name("completion_receipt.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    run_config = json.loads((first.output_dir / "run_config.json").read_text())
    assert receipt["status"] == "completed"
    assert run_config["duration_semantics_version"] == 1
    assert run_config["logical_execution_seconds"] == run_config[
        "current_invocation_seconds"
    ]
    assert run_config["current_invocation_seconds"] == run_config[
        "last_invocation_duration_seconds"
    ]
    assert run_config["calendar_elapsed_seconds"] >= run_config[
        "current_invocation_seconds"
    ]
    assert receipt["artifact_manifest_sha256"] == hashlib.sha256(
        (first.output_dir / "artifact_manifest.json").read_bytes()
    ).hexdigest()

    completed = create_outer(resume=True)
    assert completed.output_dir != first.output_dir


def test_snapshot_semantic_hash_ignores_child_lineage():
    original = {
        "build_id": "source", "created_at": "first",
        "memory_state": {"memories": [{"id": "m1", "text": "fact"}]},
        "memory_build_telemetry": {"session_builds": [{"source_uid": "s1"}]},
        "memory_size": {"bytes": 42},
    }
    derived = {**original, "build_id": "child", "created_at": "second",
               "append_source": {"build_id": "source"}}
    assert MedMemoryBenchEvaluator._snapshot_semantic_hash(original) == (
        MedMemoryBenchEvaluator._snapshot_semantic_hash(derived)
    )


def test_batch_submission_intent_prevents_duplicate_remote_job(tmp_path: Path):
    client = object.__new__(VertexBatchClient)
    client.manifest_path = tmp_path / "batch_manifest.json"
    client._progress = lambda message: None
    client._validate_request_correlation = lambda requests: {}
    client._load_manifest = lambda: (
        json.loads(client.manifest_path.read_text())
        if client.manifest_path.exists() else {"run_id": "run", "jobs": {}}
    )
    client._save_manifest = lambda manifest: atomic_dump_json(client.manifest_path, manifest)
    submissions = []

    def submit(stage, requests, run_id, on_before_create=None):
        on_before_create({
            "stage": stage, "state": "SUBMITTING", "request_fingerprint": "same",
            "requests": [], "responses": {},
        })
        submissions.append(stage)
        raise RuntimeError("remote accepted job; process died before job ID persisted")

    client._submit = submit
    request = BatchChatRequest("q1", [{"role": "user", "content": "question"}], 0.0, 16)
    with pytest.raises(RuntimeError, match="remote accepted"):
        client.run_stage("query-final", [request])
    assert client._load_manifest()["jobs"]["query-final"]["state"] == "SUBMITTING"
    with pytest.raises(VertexBatchError, match="durable submission intent"):
        client.run_stage("query-final", [request])
    assert submissions == ["query-final"]


def test_batch_no_wait_then_resume_wait_reuses_manifest_job(tmp_path: Path):
    manifest_path = tmp_path / "batch_manifest.json"
    submissions = []
    request = BatchChatRequest(
        "stable-request",
        [{"role": "user", "content": "question"}],
        0.0,
        16,
    )

    def make_client(wait: bool):
        client = object.__new__(VertexBatchClient)
        client.manifest_path = manifest_path
        client.model = "fake-model"
        client.project = "fake-project"
        client.location = "fake-location"
        client.gcs_uri = "gs://fake-bucket"
        client.config_hash = "query-config"
        client.wait_for_completion = wait
        client._progress = lambda message: None
        client._validate_request_correlation = lambda requests: {}
        client._load_manifest = lambda: (
            json.loads(manifest_path.read_text())
            if manifest_path.exists()
            else {
                "version": 4,
                "run_id": "same-batch-namespace",
                "model": client.model,
                "project": client.project,
                "location": client.location,
                "gcs_uri": client.gcs_uri,
                "config_hash": client.config_hash,
                "jobs": {},
            }
        )
        client._save_manifest = lambda manifest: atomic_dump_json(manifest_path, manifest)

        def submit(stage, requests, run_id, on_before_create=None):
            submissions.append((stage, run_id, tuple(item.request_id for item in requests)))
            if on_before_create is not None:
                on_before_create({
                    "stage": stage,
                    "state": "SUBMITTING",
                    "job_name": "",
                    "requests": [item.to_manifest_dict() for item in requests],
                    "request_fingerprint": client._request_fingerprint(requests),
                    "responses": {},
                })
            return {
                "stage": stage,
                "job_name": "jobs/fake-123",
                "state": "JOB_STATE_RUNNING",
                "project": client.project,
                "input_uri": "gs://fake-bucket/input.jsonl",
                "output_uri": "gs://fake-bucket/output",
                "submitted_at": "2026-01-01T00:00:00+00:00",
                "request_count": len(requests),
                "requests": [item.to_manifest_dict() for item in requests],
                "request_fingerprint": client._request_fingerprint(requests),
                "responses": {},
            }

        client._submit = submit

        def wait_or_raise(stage, job_entry, manifest):
            if not wait:
                job_entry["state"] = "JOB_STATE_RUNNING"
                client._save_manifest(manifest)
                raise VertexBatchPending(stage, job_entry["job_name"], manifest_path)
            job_entry["state"] = "JOB_STATE_SUCCEEDED"
            client._save_manifest(manifest)

        client._wait_or_raise_pending = wait_or_raise
        client._collect = lambda job_entry: {
            request.request_id: BatchChatResponse(
                request_id=request.request_id,
                content="answer",
                input_tokens=4,
                output_tokens=2,
                visible_output_tokens=2,
                thinking_tokens=0,
                status="",
            )
        }
        client._validate_responses = lambda *args, **kwargs: None
        return client

    submit_only = make_client(wait=False)
    with pytest.raises(VertexBatchPending):
        submit_only.run_stage("query-final", [request])
    submitted_manifest = json.loads(manifest_path.read_text())
    original_job = submitted_manifest["jobs"]["query-final"]["job_name"]
    original_namespace = submitted_manifest["run_id"]

    waiting_resume = make_client(wait=True)
    responses = waiting_resume.run_stage("query-final", [request])
    assert responses[request.request_id].content == "answer"
    assert submissions == [
        ("query-final", original_namespace, (request.request_id,))
    ]
    final_manifest = json.loads(manifest_path.read_text())
    assert final_manifest["run_id"] == original_namespace
    assert final_manifest["jobs"]["query-final"]["job_name"] == original_job
