"""Regression coverage for bounded real-time query concurrency."""

import json
import copy
import threading
import time
from types import SimpleNamespace

import pytest
import numpy as np

import main
from benchmarks.reindex_cache import (
    load_reindexed_memory_cache,
    publish_reindexed_memory_cache,
    reindex_cache_path,
)
from benchmarks.medmemorybench.dataset import MedQuery
from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator
from metrics import MetricResult
from src.agent import AgentManager
from src.result import EvaluationReport, ResultCollector

def test_medmemorybench_workers_keep_answer_and_judge_together_and_ordered():
    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.workers = 2
    evaluator._log = lambda *args, **kwargs: None
    evaluator._supports_memory_snapshots = lambda: False

    active_workers = 0
    max_active_workers = 0
    events = []
    lock = threading.Lock()

    def evaluate_query(query, *args, **kwargs):
        nonlocal active_workers, max_active_workers
        with lock:
            active_workers += 1
            max_active_workers = max(max_active_workers, active_workers)
            events.append((query.query_id, "answer"))
        time.sleep(0.02)
        with lock:
            events.append((query.query_id, "judge"))
            active_workers -= 1
        return SimpleNamespace(query_id=query.query_id)

    evaluator._evaluate_query = evaluate_query
    queries = [SimpleNamespace(query_id=f"q{index}") for index in range(4)]

    completed = evaluator._evaluate_realtime_queries(
        queries,
        context_id=1,
        memory_time_per_query=0.0,
        unit_id=1,
    )

    assert max_active_workers == 2
    assert [query.query_id for query, _ in completed] == ["q0", "q1", "q2", "q3"]
    for query in queries:
        assert events.index((query.query_id, "answer")) < events.index(
            (query.query_id, "judge")
        )

def test_medmemorybench_query_progress_advances_for_serial_and_parallel_queries():
    class Progress:
        def __init__(self):
            self.updates = []

        def update(self, count):
            self.updates.append(count)

    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator._log = lambda *args, **kwargs: None
    evaluator._supports_memory_snapshots = lambda: False
    evaluator._evaluate_query = lambda query, *args, **kwargs: query

    for worker_count in (1, 2):
        progress = Progress()
        evaluator.workers = worker_count
        evaluator._query_progress = progress
        evaluator._query_progress_lock = threading.Lock()
        evaluator._query_progress_completed = set()
        queries = [SimpleNamespace(query_id=f"q{index}") for index in range(3)]

        evaluator._evaluate_realtime_queries(
            queries,
            context_id=1,
            memory_time_per_query=0.0,
            unit_id=1,
        )

        assert progress.updates == [1, 1, 1]

def test_medmemorybench_query_progress_is_created_only_at_query_start():
    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.execution_stage = "all"
    evaluator.verbose = False
    evaluator._checkpoint_manager = None
    units = [
        SimpleNamespace(
            context_id=1,
            queries_to_evaluate=[SimpleNamespace(query_id="q1")],
        )
    ]

    evaluator._configure_query_progress(units)
    assert getattr(evaluator, "_query_progress", None) is None

    evaluator._start_query_progress()
    assert evaluator._query_progress is not None
    evaluator._finish_query_progress()

def test_medmemorybench_batch_path_does_not_dispatch_real_time_workers():
    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.batch_api = True
    evaluator.dry_run = False
    evaluator._batch_fallback_logged = False
    evaluator._checkpoint_manager = None
    evaluator._deferred_judges = []
    evaluator._log = lambda *args, **kwargs: None
    evaluator._is_deferred_judge_query = lambda query_id, context_id: False
    evaluator._supports_batch_queries = lambda: True
    evaluator._get_batch_client = lambda: SimpleNamespace(has_stage=lambda stage: False)
    prepared = []
    evaluator._prepare_combined_batch_queries = (
        lambda unit, memory_time_per_query: prepared.append(unit.unit_id) or 2
    )
    evaluator._evaluate_realtime_queries = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("real-time workers must not run for an eligible batch stage")
    )
    unit = SimpleNamespace(
        unit_id=7,
        context_id=1,
        queries_to_evaluate=[
            SimpleNamespace(query_id="q1"),
            SimpleNamespace(query_id="q2"),
        ],
    )

    assert evaluator._evaluate_unit_queries(unit, total_memory_time=0.0) == []
    assert prepared == [7]

def test_retrieval_flag_requires_query_stage(monkeypatch):
    monkeypatch.setattr(
        main.sys, "argv", ["main.py", "--stage", "query", "--retrieval"]
    )
    assert main.parse_args().retrieval is True

    monkeypatch.setattr(main.sys, "argv", ["main.py", "--retrieval"])
    with pytest.raises(SystemExit):
        main.parse_args()

def test_reindex_embedding_flag_requires_query_stage(monkeypatch):
    monkeypatch.setattr(
        main.sys,
        "argv",
        ["main.py", "--stage", "query", "--reindex-embedding"],
    )
    assert main.parse_args().reindex_embedding is True

    monkeypatch.setattr(main.sys, "argv", ["main.py", "--reindex-embedding"])
    with pytest.raises(SystemExit):
        main.parse_args()


def test_reindexed_memory_cache_persists_and_validates_embedding_sidecars(tmp_path):
    source = tmp_path / "source.json"
    source.write_text("{}")
    cache_path = reindex_cache_path(tmp_path / "query", source, "target-hash")
    state = {
        "method": "memfolio",
        "embedding_artifacts": {
            "chunks": {
                "ids": ["0", "1"],
                "dtype": "float32",
                "shape": [2, 2],
                "values": np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            }
        },
    }

    published = publish_reindexed_memory_cache(
        cache_path,
        state,
        {"item_count": 2, "dimension": 2, "duration_seconds": 0.1},
        source_snapshot=source,
        source_integrity_hash="source-hash",
        target_compatibility_hash="target-hash",
        method_name="memfolio",
        context_id=1,
    )
    loaded, details = load_reindexed_memory_cache(
        cache_path,
        source_snapshot=source,
        source_integrity_hash="source-hash",
        target_compatibility_hash="target-hash",
        method_name="memfolio",
        context_id=1,
    )

    assert published["cache_hit"] is False
    assert details["cache_hit"] is True
    assert loaded["embedding_artifacts"]["chunks"]["values"].tolist() == [
        [1.0, 2.0],
        [3.0, 4.0],
    ]
    assert list(cache_path.parent.glob("*.npy"))

    with pytest.raises(ValueError):
        load_reindexed_memory_cache(
            cache_path,
            source_snapshot=source,
            source_integrity_hash="changed-source",
            target_compatibility_hash="target-hash",
            method_name="memfolio",
            context_id=1,
        )

def test_agent_manager_retrieval_does_not_call_answer_model():
    class FailingLLM:
        def chat(self, *args, **kwargs):
            raise AssertionError("final answer model must not be called")

    class FakeAgent:
        _llm_client = FailingLLM()

        def prepare_batch_query(self, message, system_message=None, **kwargs):
            return {
                "messages": [{"role": "user", "content": message}],
                "retrieved_count": 1,
                "retrieved_memories": [{"id": "m1", "memory": "evidence"}],
                "extra": {"method": "fake"},
            }

    manager = AgentManager.__new__(AgentManager)
    manager.method_name = "memfolio"
    manager.dataset_config = SimpleNamespace(dataset_name="medmemorybench")
    manager._context_id = None
    manager._agent = FakeAgent()

    result = manager.retrieve_query("question", query_system_prompt="system")

    assert result["output"] == ""
    assert result["retrieved_count"] == 1
    assert result["retrieved_memories"][0]["id"] == "m1"

def test_medmemorybench_retrieval_only_skips_answer_scoring():
    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.retrieval_only = True
    evaluator.dry_run = False
    evaluator.prompt_protocol = "type_aware"
    evaluator.prompt_manager = SimpleNamespace(
        format_query=lambda **kwargs: kwargs["question"]
    )
    evaluator.agent_manager = SimpleNamespace(
        retrieve_query=lambda **kwargs: {
            "output": "",
            "query_time": 0.25,
            "retrieved_count": 1,
            "retrieved_memories": [{"source_session_id": "source-1"}],
            "extra": {"method": "fake"},
        }
    )
    evaluator._run_api_call = lambda func, *args, **kwargs: func(*args, **kwargs)
    evaluator._session_retrieval_quality = lambda *args: {
        "available": True,
        "hit": True,
        "recall": 1.0,
    }
    evaluator.metrics_calculator = SimpleNamespace(
        compute=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("answer scoring must not run")
        )
    )
    query = MedQuery(
        query_id="q1",
        question="What happened?",
        query_type="entity_exact_match",
        expected_answers=["answer"],
    )

    result = evaluator._evaluate_query(query, context_id=1)

    assert result.score is None
    assert result.is_correct is None
    assert result.model_output == ""
    assert result.details["evaluation_status"] == "retrieval_only"
    assert result.details["metric_groups"]["retrieval_quality"]["hit"] is True

def test_empty_retrieval_only_result_still_writes_retrieval_record(tmp_path):
    collector = ResultCollector()
    result = MetricResult(
        query_id="q1",
        query_type="single_hop",
        score=None,
        is_correct=None,
        model_output="",
        expected_answer="answer",
        details={"evaluation_status": "retrieval_only"},
    )
    collector.add_result(result, context_id=1)
    report = EvaluationReport(
        method_name="method",
        model_name="model",
        dataset_name="medmemorybench",
        start_time="start",
        end_time="end",
        duration_seconds=0.1,
        summary={
            "total": 0,
            "metric_groups": {
                "retrieval_quality": {"macro": {"hit_rate": 0.0}}
            },
        },
        detailed_results=[result.to_dict()],
    )

    result_path, _, query_path = collector.save_reports(
        report, tmp_path, [], include_memory_build=False
    )
    result_payload = json.loads(result_path.read_text())
    payload = json.loads(query_path.read_text())
    retrieval_path = query_path.parent / payload["retrieval_records_path"]
    retrieval_payload = json.loads(retrieval_path.read_text())

    assert payload["queries"][0]["evaluation_status"] == "retrieval_only"
    assert retrieval_payload["records"][0]["retrieved_memories"] == []
    assert result_payload["retrieval_quality"]["macro"]["hit_rate"] == 0.0
