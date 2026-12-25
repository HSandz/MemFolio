"""Focused scheduling and identity regressions for sequential Batch API runs."""

from types import SimpleNamespace
import json

import pytest

import main
from benchmarks.base import EvaluationUnit
from benchmarks.locomo.native_unified.evaluator import NativeUnifiedLoCoMoEvaluator
from benchmarks.locomo.native_unified.judge import JudgeConfig
from benchmarks.locomo.native_unified.reader import ReaderConfig
from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator
from metrics.base import MetricResult
from src.result import ResultCollector
from utils.batch_client import scoped_batch_stage
from utils.llm_client import LLMResponse

from test_combined_batch_queries import _evaluator_state, _query


def test_batch_mode_cli_defaults_and_rejects_invalid_or_nonwaiting(monkeypatch):
    monkeypatch.setattr(main.sys, "argv", ["main.py"])
    assert main.parse_args().batch_mode == "combined"
    monkeypatch.setattr(main.sys, "argv", ["main.py", "--batch-mode", "bad"])
    with pytest.raises(SystemExit):
        main.parse_args()
    monkeypatch.setattr(main.sys, "argv", [
        "main.py", "--batch-api", "--batch-mode", "sequential", "--no-batch-wait",
    ])
    with pytest.raises(SystemExit, match="2"):
        main.parse_args()


@pytest.mark.parametrize("batch_flag", [[], ["--batch-api"]])
def test_standalone_rejudge_rejects_sequential_mode(monkeypatch, capsys, batch_flag):
    monkeypatch.setattr(main.sys, "argv", ["main.py", "--rejudge", "answers.json", *batch_flag, "--batch-mode", "sequential"])
    with pytest.raises(SystemExit, match="2"):
        main.parse_args()
    assert "standalone --rejudge supports only --batch-mode combined" in capsys.readouterr().err


def test_scoped_stage_keeps_combined_names_and_distinguishes_unsafe_ids():
    assert scoped_batch_stage("query-final", "one", "combined") == "query-final"
    first = scoped_batch_stage("query-final", "a/b")
    second = scoped_batch_stage("query-final", "a?b")
    assert first != second
    assert "/" not in first and "?" not in second
    assert first == scoped_batch_stage("query-final", "a/b")


def test_medmemorybench_sequential_batches_all_units_of_one_persona():
    evaluator = _evaluator_state(MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator))
    evaluator.batch_mode = "sequential"
    evaluator._checkpoint_manager = None
    evaluator._deferred_judges = []
    evaluator._record_batch_api_failure = lambda *args, **kwargs: None
    evaluator._score_agent_response = lambda query, response, **kwargs: MetricResult(
        query.query_id, query.query_type, 1.0, True, response.output, "answer",
    )
    for unit_id, context_id in [(0, 10), (1, 10), (2, 20)]:
        evaluator._prepare_combined_batch_queries(
            EvaluationUnit(unit_id, [], [_query(f"q{unit_id}")], context_id=context_id),
            memory_time_per_query=0.0,
        )
    assert evaluator._batch_client.calls == []
    first = evaluator._complete_combined_batch_queries(10)
    assert [item["result"].query_id for item in first] == ["q0", "q1"]
    assert len(evaluator._pending_batch_queries) == 1
    second = evaluator._complete_combined_batch_queries(20)
    assert [item["result"].query_id for item in second] == ["q2"]
    stages = [stage for stage, _ in evaluator._batch_client.calls]
    assert stages == [
        scoped_batch_stage("query-final", 10),
        scoped_batch_stage("query-final", 20),
    ]


def test_medmemorybench_persona_query_and_judge_finish_before_next_preparation():
    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.batch_api = True
    evaluator.batch_mode = "sequential"
    evaluator.execution_stage = "all"
    evaluator.dry_run = False
    evaluator.append = False
    evaluator._checkpoint_manager = None
    evaluator.dataset_config = SimpleNamespace(evaluation_mode="independent")
    evaluator._deferred_judges = []
    evaluator._pending_batch_queries = []
    evaluator._pending_query_plan_requests = []
    evaluator._configure_query_progress = lambda units: None
    evaluator._finish_query_progress = lambda: None
    evaluator._flush_query_checkpoint = lambda: None
    evaluator._init_agent_for_context = lambda **kwargs: None
    evaluator.aggregator = SimpleNamespace(add_result=lambda result: None)
    evaluator.result_collector = SimpleNamespace(add_result=lambda result, persona: None)
    events = []
    evaluator._log = lambda *args, **kwargs: None
    evaluator._get_evaluation_units = lambda: [
        SimpleNamespace(unit_id=0, context_id=1),
        SimpleNamespace(unit_id=1, context_id=1),
        SimpleNamespace(unit_id=2, context_id=2),
    ]
    evaluator._evaluate_unit_with_checkpoint = lambda unit: events.append(("prepare", unit.context_id, unit.unit_id)) or []
    evaluator._complete_combined_batch_queries = lambda persona_id: events.append(("query", persona_id)) or []
    evaluator._complete_deferred_judges = lambda persona_id: events.append(("judge", persona_id)) or []
    evaluator._clear_deferred_judges = lambda: None
    evaluator._run_evaluation_loop()
    assert events == [
        ("prepare", 1, 0), ("prepare", 1, 1), ("query", 1), ("judge", 1),
        ("prepare", 2, 2), ("query", 2), ("judge", 2),
    ]


def _locomo_identity_evaluator():
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator._build_identity_value = "build"
    evaluator.context_budget = 100
    evaluator._tokenizer_name = "cl100k_base"
    evaluator.method_config = SimpleNamespace(
        method_name="method", build_config={}, retrieval_config={}, agent_params={},
        memorize_model=SimpleNamespace(name="memory", batch=True),
        embedding=SimpleNamespace(model="embedding"),
        model=SimpleNamespace(name="query", batch=True), query_model=None,
    )
    return evaluator


def test_locomo_model_batch_toggle_does_not_change_semantic_identities():
    evaluator = _locomo_identity_evaluator()
    dataset = SimpleNamespace(get_evaluation_units=lambda: [])
    build = evaluator._build_identity(dataset)
    retrieval = evaluator._retrieval_identity()
    evaluator.method_config.memorize_model.batch = False
    evaluator.method_config.model.batch = False
    assert evaluator._build_identity(dataset) == build
    assert evaluator._retrieval_identity() == retrieval
    evaluator.method_config.model.name = "different"
    assert evaluator._retrieval_identity() != retrieval




def test_locomo_sequential_answers_keep_previous_contexts(tmp_path):
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.batch_mode = "sequential"
    evaluator.reader_config = ReaderConfig("openai", "reader", 0.0, 10)
    evaluator._answers_path = tmp_path / "answers.json"
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.execute_categories = None
    for context in ("one", "two"):
        pending = {context: {
            "reader_request_identity": context, "rendered_evidence_sha256": context,
            "context_id": context, "query": SimpleNamespace(query_id=context),
        }}
        evaluator._save_answers({context: context}, pending)
    assert set(evaluator._load_json(evaluator._answers_path, "answers")["answers"]) == {"one", "two"}


def test_locomo_judge_scopes_current_context_only(tmp_path):
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.batch_api = True
    evaluator.batch_mode = "sequential"
    evaluator.judge_enabled = True
    evaluator.judge_required = True
    evaluator.judge_adversarial = False
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.judge_config = JudgeConfig("openai", "judge", votes=1)
    evaluator._judge_cache_path = tmp_path / "judge.json"
    evaluator._log = lambda *args, **kwargs: None
    evaluator._record_logical_usage = lambda *args, **kwargs: None
    evaluator._save_logical_usage = lambda: None
    evaluator._judge = lambda: SimpleNamespace(
        prepare=lambda *args: {"messages": []}, parse=lambda text: {"is_correct": True},
    )
    calls = []
    evaluator._batch_stage = lambda owner, pending, **kwargs: calls.append((kwargs["stage"], len(pending))) or {
        key: LLMResponse('{"is_correct": true}', input_tokens=3, output_tokens=1, latency=0, model="judge")
        for key in pending
    }
    results = []
    for context in ("one", "two"):
        result = MetricResult(context, "single_hop", 1.0, True, "answer", "reference", "question", details={"category": 1})
        result.context_id = context
        results.append(result)
    evaluator.results = results
    evaluator._judge_results([results[0]], context_id="one")
    assert calls == [(scoped_batch_stage("native-unified-judge", "one"), 1)]
    assert "common_judge" in results[0].details
    assert "common_judge" not in results[1].details


def test_medmemorybench_sequential_judge_stage_only_has_current_persona():
    class StopAtSubmit(Exception):
        pass

    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.batch_mode = "sequential"
    evaluator.method_config = SimpleNamespace(method_name="method")
    evaluator._deferred_judges = [
        {"persona_id": persona, "query_id": f"q{persona}", "prepared_metric": {"prepared": {
            "query_type": "state_update", "judge_payload": {"prompt": "judge", "max_tokens": 20},
        }}}
        for persona in (1, 2)
    ]
    evaluator.metrics_calculator = SimpleNamespace(
        get_batch_judge_client=lambda query_type: SimpleNamespace(model="judge"),
    )
    evaluator._save_deferred_judges = lambda client: None
    evaluator._log = lambda message: None
    captured = []

    def run_stage(stage, requests):
        captured.append((stage, [request.metadata["query_id"] for request in requests]))
        raise StopAtSubmit

    evaluator._get_judge_batch_client = lambda client: SimpleNamespace(run_stage=run_stage)
    with pytest.raises(StopAtSubmit):
        evaluator._complete_deferred_judges(1)
    assert captured == [(scoped_batch_stage("judge-final", 1), ["q1"])]


def test_locomo_context_one_persists_before_context_two_prepares():
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.batch_mode = "sequential"
    evaluator.batch_api = True
    evaluator.dry_run = False
    evaluator.resume = False
    evaluator.execution_stage = "all"
    evaluator.build_logs = []
    evaluator._unit_memory_digests = {}
    evaluator._log = lambda message: None
    evaluator._build_identity = lambda dataset: "build"
    evaluator._reader = lambda: object()
    evaluator._report = lambda *args: "report"
    units = [SimpleNamespace(context_id=context) for context in ("one", "two")]
    evaluator._dataset = lambda: SimpleNamespace(get_evaluation_units=lambda: units)
    events = []
    evaluator._backend = lambda: SimpleNamespace(reset=lambda: None, supports_snapshot=False)
    evaluator._build_unit = lambda backend, unit, **kwargs: events.append(("build", unit.context_id))
    evaluator._retrieve_unit = lambda backend, unit, reader, pending: events.append(("prepare", unit.context_id))
    evaluator._finish_pending = lambda reader, pending, **kwargs: events.append(("reader-judge", kwargs["context_id"]))
    evaluator._persist_context_progress = lambda context, dataset, started: events.append(("persist", context))
    evaluator.evaluate()
    assert events == [
        ("build", "one"), ("prepare", "one"), ("reader-judge", "one"), ("persist", "one"),
        ("build", "two"), ("prepare", "two"), ("reader-judge", "two"), ("persist", "two"),
    ]


def test_locomo_sequential_retrieval_artifact_keeps_previous_contexts(tmp_path):
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.batch_mode = "sequential"
    evaluator._retrieval_path = tmp_path / "retrieval.json"
    evaluator._retrieval_identity = lambda: "retrieval"
    evaluator.context_budget = 100
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.execute_categories = None
    evaluator.method_config = SimpleNamespace(method_name="method", retrieval_config={}, build_config={})
    for context in ("one", "two"):
        evaluator._save_retrieval({context: {
            "query": SimpleNamespace(query_id=context, query_type="single_hop", category=1),
            "context_id": context, "evidence": [], "raw_evidence_text_tokens": 0,
            "rendered_context_tokens": 0, "final_evidence_truncated": False,
            "rendered_evidence_sha256": context, "reader_request_identity": context,
            "native_retrieval_time_seconds": 0.0, "build_time": 0.0,
        }})
    records = evaluator._load_json(evaluator._retrieval_path, "retrieval")["records"]
    assert set(records) == {"one", "two"}


def test_locomo_context_progress_restores_scores_usage_and_completed_ids(tmp_path):
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator._progress_path = tmp_path / "progress.json"
    evaluator._build_identity_value = "build"
    evaluator._unit_memory_digests = {"one": "digest"}
    evaluator.build_logs = [{"context_id": "one"}]
    evaluator._report = lambda *args: None
    evaluator._logical_usage = lambda: ({"query_phase": {"input_tokens": 7}}, [])
    result = MetricResult("q", "single_hop", 0.5, True, "answer", "reference")
    result.context_id = "one"
    evaluator.results = [result]
    evaluator._persist_context_progress("one", None, None)

    resumed = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    resumed._progress_path = evaluator._progress_path
    resumed._build_identity_value = "build"
    resumed._unit_memory_digests = {}
    resumed.collector = ResultCollector()
    assert resumed._restore_context_progress() == {"one"}
    assert len(resumed.results) == 1 and resumed.results[0].score == 0.5
    assert resumed._completed_context_usage["query_phase"]["input_tokens"] == 7
    assert resumed._unit_memory_digests == {"one": "digest"}


def test_locomo_context_progress_commits_before_report(tmp_path):
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator._progress_path = tmp_path / "progress.json"
    evaluator._build_identity_value = "build"
    evaluator._unit_memory_digests = {}
    evaluator.build_logs = []
    evaluator.results = []
    evaluator._logical_usage = lambda: ({}, [])
    def publish(*_args):
        assert evaluator._progress_path.exists()
        assert "one" in evaluator._load_json(evaluator._progress_path, "progress")["completed_contexts"]
    evaluator._report = publish
    evaluator._persist_context_progress("one", None, None)


def _sequential_identity_evaluator(tmp_path):
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator._progress_path = tmp_path / "progress.json"
    evaluator._build_identity_value = "build-id"
    evaluator._unit_memory_digests = {}
    evaluator.build_logs = []
    evaluator.results = []
    evaluator.batch_mode = "sequential"
    evaluator.method_config = SimpleNamespace(
        retrieval_config={"top_k": 5}, query_model=None,
        model=SimpleNamespace(provider="openai", model="embed", batch=False),
        agent_params={"retrieve_num": 5},
    )
    evaluator.reader_config = ReaderConfig("openai", "reader", 0.0, 100)
    evaluator.reader_batch_enabled = True
    evaluator.judge_config = JudgeConfig("openai", "judge", votes=1)
    evaluator.judge_batch_enabled = True
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.execute_categories = None
    evaluator.context_budget = 1024
    evaluator._tokenizer_name = "cl100k_base"
    return evaluator


def test_locomo_sequential_progress_checks_semantic_identity_and_ignores_transport(tmp_path):
    evaluator = _sequential_identity_evaluator(tmp_path)
    state = {
        "batch_mode": "sequential", "build_identity": "build-id",
        "progress_identity": evaluator._progress_identity(),
        "completed_contexts": ["one"], "memory_digests": {},
        "build_logs": [], "results": [], "usage": {},
    }
    evaluator._progress_path.write_text(json.dumps(state), encoding="utf-8")
    evaluator.collector = ResultCollector()
    evaluator._restore_context_progress()

    # Batch and local response caching are transport policy.
    evaluator.reader_batch_enabled = False
    evaluator.judge_batch_enabled = False
    evaluator.reader_config = ReaderConfig("openai", "reader", 0.0, 100, local_cache=object())
    evaluator.judge_config = JudgeConfig("openai", "judge", votes=1, local_cache=object())
    assert evaluator._restore_context_progress() == {"one"}


@pytest.mark.parametrize("change", ["reader", "judge", "retrieval", "scope"])
def test_locomo_sequential_progress_rejects_semantic_identity_changes(tmp_path, change):
    evaluator = _sequential_identity_evaluator(tmp_path)
    state = {
        "batch_mode": "sequential", "build_identity": "build-id",
        "progress_identity": evaluator._progress_identity(),
        "completed_contexts": ["one"], "memory_digests": {},
        "build_logs": [], "results": [], "usage": {},
    }
    evaluator._progress_path.write_text(json.dumps(state), encoding="utf-8")
    evaluator.collector = ResultCollector()
    if change == "reader":
        evaluator.reader_config = ReaderConfig("openai", "reader-v2", 0.0, 100)
    elif change == "judge":
        evaluator.judge_config = JudgeConfig("openai", "judge-v2", votes=1)
    elif change == "retrieval":
        evaluator.method_config.retrieval_config["top_k"] = 10
    else:
        evaluator.execute_categories = [1, 2, 3, 4, 5]
    with pytest.raises(ValueError, match="incompatible retrieval, reader, judge, or execution-scope identity"):
        evaluator._restore_context_progress()


def test_medmemorybench_sequential_resume_skips_completed_query_and_usage():
    completed = set()
    usage = []
    batch_calls = []

    class Checkpoint:
        def is_query_completed(self, query_id, *, persona_id):
            return (persona_id, query_id) in completed

        def mark_query_completed(self, query_id, result, *, persona_id):
            completed.add((persona_id, query_id))

    class Client:
        def get_saved_request(self, stage, request_id):
            return None

        def get_saved_requests(self, stage):
            return []

        def run_stage(self, stage, requests):
            batch_calls.append(stage)
            return {
                request.request_id: SimpleNamespace(
                    content="answer", status="", input_tokens=7, output_tokens=3,
                ) for request in requests
            }

    client = Client()
    checkpoint = Checkpoint()
    for invocation in (1, 2):
        evaluator = _evaluator_state(MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator))
        evaluator.batch_mode = "sequential"
        evaluator._batch_client = client
        evaluator._checkpoint_manager = checkpoint
        evaluator._deferred_judges = []
        evaluator._record_query_usage = lambda key, record: usage.append((key, record))
        evaluator._record_batch_api_failure = lambda *args, **kwargs: None
        evaluator._score_agent_response = lambda query, response, **kwargs: MetricResult(
            query.query_id, query.query_type, 1.0, True, response.output, "reference",
        )
        evaluator._prepare_combined_batch_queries(
            EvaluationUnit(0, [], [_query("q")], context_id=1), memory_time_per_query=0,
        )
        for item in evaluator._complete_combined_batch_queries(1):
            checkpoint.mark_query_completed(item["result"].query_id, item["result"].to_dict(), persona_id=1)
    assert batch_calls == [scoped_batch_stage("query-final", 1)]
    assert len(usage) == 1
    assert usage[0][1]["answer"]["input_tokens"] == 7
    assert usage[0][1]["answer"]["output_tokens"] == 3


def test_locomo_judge_batch_false_stays_realtime_in_sequential_mode(tmp_path):
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.batch_api = True
    evaluator.batch_mode = "sequential"
    evaluator.judge_batch_enabled = False
    evaluator.judge_enabled = True
    evaluator.judge_required = True
    evaluator.judge_adversarial = False
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.judge_config = JudgeConfig("openai", "judge", votes=1)
    evaluator._judge_cache_path = tmp_path / "judge.json"
    evaluator._log = lambda *args, **kwargs: None
    evaluator._record_logical_usage = lambda *args, **kwargs: None
    evaluator._save_logical_usage = lambda: None
    calls = []
    evaluator._batch_stage = lambda *args, **kwargs: pytest.fail("Batch must remain disabled")
    evaluator._judge = lambda: SimpleNamespace(
        prepare=lambda *args: {"messages": []},
        parse=lambda text: {"is_correct": True},
        answer=lambda _prepared: calls.append("realtime") or LLMResponse(
            '{"is_correct": true}', input_tokens=3, output_tokens=1, latency=0, model="judge",
        ),
    )
    result = MetricResult("q", "single_hop", 1.0, True, "answer", "reference", "question", details={"category": 1})
    result.context_id = "one"
    evaluator._judge_results([result], context_id="one")
    assert calls == ["realtime"]
    assert result.details["common_judge"]["is_correct"]
