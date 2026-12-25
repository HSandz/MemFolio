"""Judge refresh reuses durable method work and commits append-only revisions."""

import copy
import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import main
from benchmarks.base import EvaluationUnit
from benchmarks.medmemorybench.checkpoint import (
    MedMemoryBenchCheckpointManager, compute_judge_config_hash,
)
from benchmarks.medmemorybench.dataset import MedQuery
from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator
from metrics.base import MetricResult
from metrics.retrieval_quality import RETRIEVAL_QUALITY_GROUP
from src.agent import AgentResponse
from src.config import DatasetConfig, MethodConfig, resolve_judge_model_config, get_api_config
from src.evaluator import Evaluator


def configs(judge="judge-A"):
    method = MethodConfig.from_dict({
        "method_name": "memfolio", "method_type": "rag",
        "query_model": {"provider": "openai", "name": "answer-model"},
        "judge_model": {"provider": "openai", "name": judge},
        "retrieval_config": {"top_k": 3},
    })
    dataset = DatasetConfig.from_dict({"dataset_name": "medmemorybench", "evaluation_mode": "independent"})
    return method, dataset


def outer(tmp_path, judge="judge-A", **kwargs):
    method, dataset = configs(judge)
    return Evaluator(method, dataset, output_dir=tmp_path, verbose=False,
                     method_config_name=kwargs.pop("method_config_name", "config"),
                     dataset_config_name="medmemorybench", **kwargs)


def unit(*types):
    return EvaluationUnit(7, [], [MedQuery(f"q{i}", f"question {i}", kind, ["gold"])
                                   for i, kind in enumerate(types)], context_id=1)


def inner(run, queries, *, refresh=False):
    evaluator = MedMemoryBenchEvaluator(run.method_config, run.dataset_config, run.output_dir,
                                       verbose=False, resume=refresh, refresh_judge=refresh, query_workers=1)
    evaluator._get_evaluation_units = lambda: [queries]
    evaluator._checkpoint_manager.set_query_order([queries])
    evaluator.agent_manager = SimpleNamespace(send_message=Mock(return_value=AgentResponse(
        output="new answer", retrieved_memories=[{"memory_id": "new"}], retrieved_count=1)))
    evaluator._supports_staged_queries = lambda: False
    evaluator._start_query_progress = lambda: None
    evaluator._advance_query_progress = lambda *args, **kwargs: None

    def compute(**kwargs):
        assert kwargs["query_type"] != "exact", "deterministic metric was rerun"
        return MetricResult(kwargs["query_id"], kwargs["query_type"], .9, True,
                            kwargs["model_output"], "gold", question=kwargs["question"])

    evaluator.metrics_calculator = SimpleNamespace(
        compute=Mock(side_effect=compute),
        get_metric_name=lambda kind: "exact_match" if kind == "exact" else "llm_judge",
    )
    return evaluator


def saved(query, *, fingerprint=None):
    details = {"execution_usage": {"answer": {"query_phase": {"total_tokens": 3}},
                                    "judge": {"judge_phase": {"total_tokens": 5}}},
               "metric_groups": {RETRIEVAL_QUALITY_GROUP: {"saved_local_metric": .6}},
               "planner": {"saved": True}}
    if fingerprint:
        details["judge_fingerprint"] = fingerprint
    return MetricResult(query.query_id, query.query_type, .1, False, "saved answer", "gold",
                        question=query.question, query_time=2.5, memory_construction_time=1.5,
                        retrieved_memories=[{"memory_id": "saved", "memory": "evidence"}],
                        retrieved_count=1, details=details).to_dict()


def start(tmp_path, queries, completed=1, *, journal_only=False):
    run = outer(tmp_path)
    evaluator = inner(run, queries)
    manager = evaluator._checkpoint_manager
    manager.result_journal_only = journal_only
    manager.create(1, len(queries.queries_to_evaluate), "independent")
    for query in queries.queries_to_evaluate[:completed]:
        manager.mark_query_completed(query.query_id, saved(query), persona_id=1)
    manager.flush_query_progress(force=True)
    return run, evaluator


def test_cli_requires_resume(monkeypatch, capsys):
    monkeypatch.setattr(main.sys, "argv", ["main.py", "--refresh-judge"])
    with pytest.raises(SystemExit):
        main.parse_args()
    assert "--refresh-judge requires --resume" in capsys.readouterr().err


def test_judge_only_resume_selects_same_run_and_keeps_provenance(tmp_path):
    first = outer(tmp_path)
    strict = copy.copy(first)
    strict.method_config, strict.dataset_config = configs("judge-B")
    strict.resolved_judge_model = resolve_judge_model_config(strict.method_config, get_api_config())
    strict.resume = True
    assert strict._resume_run_candidates() == []
    refreshed = outer(tmp_path, "judge-B", resume=True, refresh_judge=True)
    assert refreshed.output_dir == first.output_dir
    config = json.loads((first.output_dir / "run_config.json").read_text())
    assert config["original_config_snapshot"]["judge_configuration"]["model"] == "judge-A"
    assert config["judge_configuration"]["model"] == "judge-B"
    assert len(config["judge_refresh_history"]) == 1
    assert config["judge_refresh_history"][0]["from"] != config["judge_refresh_history"][0]["to"]


def test_refresh_selects_equivalent_differently_named_method_config(tmp_path):
    first = outer(tmp_path, method_config_name="memfolio_judge_a")
    strict = copy.copy(first)
    strict.method_config_name = "memfolio_judge_b"
    strict.method_config, strict.dataset_config = configs("judge-B")
    strict.resolved_judge_model = resolve_judge_model_config(strict.method_config, get_api_config())
    strict.resume = True
    assert strict._resume_run_candidates() == []
    refreshed = outer(tmp_path, "judge-B", method_config_name="memfolio_judge_b",
                      resume=True, refresh_judge=True)
    assert refreshed.output_dir == first.output_dir


@pytest.mark.parametrize("change", ["retrieval", "method_type", "method_name"])
def test_differently_named_config_still_requires_same_semantics(tmp_path, change):
    first = outer(tmp_path, method_config_name="memfolio_judge_a")
    method, dataset = configs("judge-B")
    if change == "retrieval":
        method.retrieval_config["top_k"] = 9
    elif change == "method_type":
        method.method_type = "baseline"
    else:
        method.method_name = "removed_method"
    if change == "method_name":
        with pytest.raises(ValueError, match="Unknown or removed method"):
            Evaluator(method, dataset, output_dir=tmp_path, verbose=False,
                      method_config_name="memfolio_judge_b", dataset_config_name="medmemorybench",
                      resume=True, refresh_judge=True)
        return
    changed = Evaluator(method, dataset, output_dir=tmp_path, verbose=False,
                        method_config_name="memfolio_judge_b", dataset_config_name="medmemorybench",
                        resume=True, refresh_judge=True)
    assert changed.output_dir != first.output_dir


@pytest.mark.parametrize("change", ["answer", "retrieval", "prompt", "embedding", "build", "selection", "language", "query_batch"])
def test_refresh_rejects_non_judge_changes(tmp_path, change):
    first = outer(tmp_path)
    method, dataset = configs("judge-B")
    if change == "answer":
        method.model.temperature = .3
    elif change == "retrieval":
        method.retrieval_config["top_k"] = 9
    elif change == "prompt":
        dataset.prompt_protocol = "neutral"
    elif change == "embedding":
        from src.config import EmbeddingConfig
        method.embedding = EmbeddingConfig(model="different")
    elif change == "build":
        method.build_config["new_build_setting"] = True
    elif change == "selection":
        dataset.persona_ids = [9]
    elif change == "query_batch":
        method.model.batch = False
    else:
        dataset.language = "vi"
    changed = Evaluator(method, dataset, output_dir=tmp_path, verbose=False, resume=True, refresh_judge=True,
                        method_config_name="config", dataset_config_name="medmemorybench")
    assert changed.output_dir != first.output_dir


def test_completed_answer_reused_local_metrics_preserved_and_future_query_uses_new_judge(tmp_path):
    queries = unit("llm", "exact", "llm")
    run, original = start(tmp_path, queries, completed=2)
    before = original._checkpoint_manager.get_completed_results()[1]
    resumed = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    resumed._session_retrieval_quality = Mock(side_effect=AssertionError("local metric rerun"))
    assert resumed._try_resume_from_checkpoint()
    resumed.agent_manager.send_message.assert_not_called()
    resumed.metrics_calculator.compute.assert_called_once()
    after = resumed._checkpoint_manager.get_completed_results()[1]
    assert after[1] == before[1]
    assert after[0]["model_output"] == before[0]["model_output"]
    assert after[0]["score"] == .9
    for key in ("query_time", "memory_construction_time", "retrieved_memories", "retrieved_count"):
        assert after[0][key] == before[0][key]
    assert after[0]["details"]["metric_groups"] == before[0]["details"]["metric_groups"]
    assert resumed._checkpoint_manager.get_resume_info()["completed_queries"] == 2
    assert len(resumed.aggregator.results) == 2
    assert resumed.aggregator.results[0].score == .9
    resumed._session_retrieval_quality = lambda *args: None
    new_results = resumed._evaluate_unit_queries(queries, 0)
    resumed.agent_manager.send_message.assert_called_once()
    assert len(new_results) == 1
    assert new_results[0].details["judge_fingerprint"] == after[0]["details"]["judge_fingerprint"]
    assert resumed.metrics_calculator.compute.call_count == 2
    ledger = resumed._checkpoint_manager.get_usage_ledger()
    old_judge = next(row for row in ledger if row["operation_id"] == "query:1:7:q0:judge")
    new_judge = next(row for row in ledger if row["operation_id"].startswith("query:1:7:q0:judge:") )
    assert old_judge["usage"]["judge_phase"]["total_tokens"] == 5
    assert old_judge["operation_id"] != new_judge["operation_id"]
    assert sum(row["operation_id"] == "query:1:7:q0:answer" for row in ledger) == 1


@pytest.mark.parametrize("journal_only", [False, True])
def test_revisions_reload_and_truncated_tail_repair(tmp_path, journal_only):
    manager = MedMemoryBenchCheckpointManager("method", "model", tmp_path, result_journal_only=journal_only)
    manager.create(1, 1, "independent")
    original = saved(unit("llm").queries_to_evaluate[0])
    manager.mark_query_completed("q0", original, persona_id=1)
    replacement = copy.deepcopy(original)
    replacement["score"] = .9
    replacement["details"]["judge_fingerprint"] = "judge-B"
    manager.mark_query_completed("q0", replacement, persona_id=1, replace=True)
    with manager.result_journal_path.open("ab") as handle:
        handle.write(b'{"persona_id":"1","result":')
    restored = MedMemoryBenchCheckpointManager("method", "model", tmp_path, result_journal_only=journal_only)
    restored.load()
    assert restored.get_resume_info()["completed_queries"] == 1
    assert restored.get_completed_results()[1][0]["score"] == .9
    replacement["score"] = .8
    restored.mark_query_completed("q0", replacement, persona_id=1, replace=True)
    reloaded = MedMemoryBenchCheckpointManager("method", "model", tmp_path, result_journal_only=journal_only)
    reloaded.load()
    assert reloaded.get_completed_results()[1][0]["details"]["result_revision"] == 2
    assert reloaded.get_completed_results()[1][0]["score"] == .8
    assert reloaded.get_resume_info()["completed_queries"] == 1
    rows = [json.loads(line) for line in manager.result_journal_path.read_text().splitlines()]
    assert len(rows) == 3
    assert rows[0]["result"] == original
    assert list(manager.result_journal_path.parent.glob("results.jsonl.invalid-tail.*"))


def test_interrupted_refresh_skips_durable_prefix_and_requires_explicit_flag(tmp_path):
    queries = unit("llm", "llm", "llm")
    start(tmp_path, queries, completed=3)
    resumed = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    compute = resumed.metrics_calculator.compute.side_effect
    def interrupted(**kwargs):
        if kwargs["query_id"] == "q1":
            raise KeyboardInterrupt
        return compute(**kwargs)
    resumed.metrics_calculator.compute.side_effect = interrupted
    with pytest.raises(KeyboardInterrupt):
        resumed._try_resume_from_checkpoint()
    assert resumed._checkpoint_manager.get_completed_results()[1][0]["score"] == .9
    strict = inner(outer(tmp_path, "judge-B", resume=True), queries)
    with pytest.raises(ValueError, match="refresh is incomplete"):
        strict._try_resume_from_checkpoint()
    continuation = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    assert continuation._try_resume_from_checkpoint()
    called = [call.kwargs["query_id"] for call in continuation.metrics_calculator.compute.call_args_list]
    assert called == ["q1", "q2"]
    assert len(continuation.aggregator.results) == 3
    assert all(result.score == .9 for result in continuation.aggregator.results)
    assert continuation._checkpoint_manager.get_resume_info()["completed_queries"] == 3
    continuation.agent_manager.send_message.assert_not_called()


def test_fingerprint_ignores_transport_and_secrets():
    method, _ = configs()
    judge = resolve_judge_model_config(method, get_api_config())
    first = compute_judge_config_hash(judge)
    judge.batch = not judge.batch
    judge.local_cache = "off"
    assert compute_judge_config_hash(judge) == first
    judge.name = "judge-B"
    assert compute_judge_config_hash(judge) != first


def test_pending_old_judge_batch_inputs_are_rejudged_without_using_old_output(tmp_path):
    queries = unit("llm", "llm")
    run, original = start(tmp_path, queries, completed=1)
    original.metrics_calculator.prepare_batch = lambda **kwargs: {"prepared": {
        "query_id": kwargs["query_id"], "query_type": kwargs["query_type"],
        "judge_payload": {"prompt": "judge-A prompt", "max_tokens": 50}}}
    original.metrics_calculator.get_batch_judge_client = lambda kind: SimpleNamespace(model="judge-A")
    original.judge_batch_enabled = True
    query = queries.queries_to_evaluate[1]
    assert original._score_agent_response(query, {"output": "pending saved answer"}, context_id=1, unit_id=7) is None
    original._save_deferred_judges(SimpleNamespace(model="judge-A"))
    old_hash = original._judge_batch_config_hash()
    old_answer_hash = original._batch_manifest_config_hash()
    resumed = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    resumed._get_judge_batch_client = Mock(side_effect=AssertionError("old batch output consumed"))
    assert resumed._try_resume_from_checkpoint()
    assert resumed._judge_batch_config_hash() != old_hash
    assert resumed._batch_manifest_config_hash() == old_answer_hash
    assert [call.kwargs["model_output"] for call in resumed.metrics_calculator.compute.call_args_list] == ["pending saved answer", "saved answer"]
    assert len(resumed.aggregator.results) == 2
    resumed.agent_manager.send_message.assert_not_called()


def test_judge_failure_with_saved_answer_can_be_refreshed(tmp_path):
    queries = unit("llm")
    run, original = start(tmp_path, queries, completed=0)
    failed = saved(queries.queries_to_evaluate[0])
    failed.update(score=None, is_correct=None)
    failed["details"].update(evaluation_status="judge_failed", judge_failure={"error": "failed"})
    original._checkpoint_manager.mark_query_completed("q0", failed, persona_id=1)
    failure = {"query_id": "q0", "stage": "judge", "error": "judge-A failed"}
    original._checkpoint_manager.record_api_failure(failure)
    resumed = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    assert resumed._try_resume_from_checkpoint()
    assert resumed.aggregator.results[0].score == .9
    assert "judge_failure" not in resumed.aggregator.results[0].details
    resumed.agent_manager.send_message.assert_not_called()
    resumed._build_metrics_report = lambda: {"memory_size": {}, "feature_configuration": {}}
    report = resumed._build_report(datetime.now(), datetime.now(), 0.0)
    coverage = report.metadata["evaluation_coverage"]
    assert coverage["failed_queries"] == 0
    assert coverage["api_failed_queries"] == 0
    assert coverage["api_failure_events"] == 1
    assert coverage["complete"] is True
    assert report.metadata["api_failures"] == [failure]
    assert resumed._checkpoint_manager.get_api_failures() == [failure]


def batch_metrics(evaluator, *, interrupt=False):
    compute = evaluator.metrics_calculator.compute.side_effect
    evaluator.judge_batch_enabled = True
    evaluator.metrics_calculator.prepare_batch = lambda **kwargs: {"prepared": {
        **kwargs, "judge_payload": {"prompt": "judge-B:" + kwargs["model_output"], "max_tokens": 50}}}
    evaluator.metrics_calculator.get_batch_judge_client = lambda kind: SimpleNamespace(model="judge-B")
    def finalize(prepared, content):
        kwargs = prepared["prepared"]
        if interrupt and kwargs["query_id"] == "q1":
            raise KeyboardInterrupt
        return compute(**{key: value for key, value in kwargs.items() if key != "judge_payload"})
    evaluator.metrics_calculator.finalize_batch = finalize
    calls = []
    def run_stage(stage, requests, **kwargs):
        calls.append((stage, [request.request_id for request in requests], kwargs))
        return {request.request_id: SimpleNamespace(content="judge-B verdict", status=None,
                usage={"total_tokens": 7}) for request in requests}
    evaluator._get_judge_batch_client = lambda client: SimpleNamespace(run_stage=run_stage)
    return calls


def test_interrupted_batch_refresh_keeps_full_manifest_and_skips_committed_prefix(tmp_path):
    queries = unit("llm", "llm")
    start(tmp_path, queries, completed=2)
    resumed = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    first_calls = batch_metrics(resumed, interrupt=True)
    with pytest.raises(KeyboardInterrupt):
        resumed._try_resume_from_checkpoint()
    assert resumed._checkpoint_manager.get_completed_results()[1][0]["score"] == .9
    continuation = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    second_calls = batch_metrics(continuation)
    assert continuation._try_resume_from_checkpoint()
    assert second_calls[0][:2] == first_calls[0][:2]
    assert len(second_calls[0][2]["account_request_ids"]) == 1
    assert len(continuation.aggregator.results) == 2
    assert all(result.score == .9 for result in continuation.aggregator.results)
    continuation.agent_manager.send_message.assert_not_called()


def test_query_stage_refresh_preserves_answer_batch_namespace_and_adopts_new_hash(tmp_path):
    from benchmarks.medmemorybench.checkpoint import compute_query_config_hash
    queries = unit("llm")
    run = outer(tmp_path)
    original = inner(run, queries)
    original.execution_stage = "query"
    original._init_checkpoint_manager()
    original._checkpoint_manager.set_query_order([queries])
    original._checkpoint_manager.create(1, 1, "independent")
    original._checkpoint_manager.mark_query_completed("q0", saved(queries.queries_to_evaluate[0]), persona_id=1)
    old_answer_hash = original._batch_manifest_config_hash()
    refreshed_run = outer(tmp_path, "judge-B", resume=True, refresh_judge=True)
    resumed = inner(refreshed_run, queries, refresh=True)
    resumed.execution_stage = "query"
    resumed._init_checkpoint_manager()
    resumed._checkpoint_manager.set_query_order([queries])
    assert resumed._try_resume_from_checkpoint()
    assert resumed._batch_manifest_config_hash() == old_answer_hash
    assert resumed._checkpoint_manager.validate_config()
    assert resumed._checkpoint_manager._checkpoint.config_hash == compute_query_config_hash(resumed.method_config, resumed.dataset_config)


def test_result_revision_digest_corruption_does_not_override_original(tmp_path):
    manager = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    manager.create(1, 1, "independent")
    result = saved(unit("llm").queries_to_evaluate[0])
    manager.mark_query_completed("q0", result, persona_id=1)
    result["score"] = .9
    manager.mark_query_completed("q0", result, persona_id=1, replace=True)
    rows = [json.loads(line) for line in manager.result_journal_path.read_text().splitlines()]
    rows[-1]["result"]["details"]["result_revision"] = 100
    manager.result_journal_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    restored = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    restored.load()
    assert restored.get_completed_results()[1][0]["score"] == .1


def test_reverting_to_previous_judge_keeps_distinct_usage_generation(tmp_path):
    queries = unit("llm")
    start(tmp_path, queries)
    for judge in ("judge-B", "judge-A", "judge-B"):
        resumed = inner(outer(tmp_path, judge, resume=True, refresh_judge=True), queries, refresh=True)
        assert resumed._try_resume_from_checkpoint()
        resumed.metrics_calculator.compute.assert_called_once()
    judges = [row for row in resumed._checkpoint_manager.get_usage_ledger() if row["phase"] == "judge"]
    assert len(judges) == 4
    assert len({row["operation_id"] for row in judges}) == 4
    assert resumed._checkpoint_manager.get_resume_info()["completed_queries"] == 1


def test_durable_judge_state_is_promoted_then_refreshed_without_answer_call(tmp_path, monkeypatch):
    """Retained generic per-call checkpoint policy with injected managers."""
    monkeypatch.setattr(MedMemoryBenchEvaluator, "_uses_final_result_query_checkpoint", lambda self: False)
    queries = unit("llm")
    run, original = start(tmp_path, queries, completed=0)
    original._checkpoint_manager.record_query_state("1:7:q0", "JUDGE_COMPLETE", {
        "result": saved(queries.queries_to_evaluate[0], fingerprint=original._judge_fingerprint())})
    resumed = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    assert resumed._try_resume_from_checkpoint()
    resumed.agent_manager.send_message.assert_not_called()
    assert resumed.aggregator.results[0].score == .9
    assert resumed._checkpoint_manager.get_resume_info()["completed_queries"] == 1


def test_answer_complete_state_uses_new_judge_without_regenerating_answer(tmp_path, monkeypatch):
    """Retained generic per-call checkpoint policy with injected managers."""
    monkeypatch.setattr(MedMemoryBenchEvaluator, "_uses_final_result_query_checkpoint", lambda self: False)
    queries = unit("llm")
    run, original = start(tmp_path, queries, completed=0)
    original._checkpoint_manager.record_query_state("1:7:q0", "ANSWER_COMPLETE", {
        "response": original._serialize_query_response(AgentResponse(output="durable answer")),
        "answer_usage": {"query_phase": {"total_tokens": 3}}})
    resumed = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    assert resumed._try_resume_from_checkpoint()
    results = resumed._evaluate_unit_queries(queries, 0)
    resumed.agent_manager.send_message.assert_not_called()
    assert results[0].model_output == "durable answer"
    assert results[0].details["judge_fingerprint"] == resumed._judge_fingerprint()


def test_journal_only_refresh_retains_historical_judge_cost(tmp_path):
    queries = unit("llm")
    start(tmp_path, queries, journal_only=True)
    resumed = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    resumed._checkpoint_manager.result_journal_only = True
    resumed._uses_final_result_query_checkpoint = lambda: True
    assert resumed._try_resume_from_checkpoint()
    details = resumed.aggregator.results[0].details
    assert details["judge_usage_history"][0]["usage"]["judge_phase"]["total_tokens"] == 5
    ledger = resumed._checkpoint_manager.get_usage_ledger()
    assert len([row for row in ledger if row["phase"] == "judge"]) == 2
    assert not [row for row in ledger if row["phase"] == "query"]
    resumed.agent_manager.send_message.assert_not_called()


def test_fully_valid_completed_run_is_not_reopened(tmp_path, monkeypatch):
    run, original = start(tmp_path, unit("llm"))
    run._write_run_config(status="complete")
    monkeypatch.setattr(Evaluator, "_has_valid_medmemorybench_completion", lambda *args: True)
    resumed = outer(tmp_path, "judge-B", resume=True, refresh_judge=True)
    assert resumed.output_dir != run.output_dir


def test_changing_judge_during_pending_refresh_is_rejected(tmp_path):
    queries = unit("llm", "llm")
    start(tmp_path, queries, completed=2)
    resumed = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    resumed.metrics_calculator.compute.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        resumed._try_resume_from_checkpoint()
    path = resumed.output_dir / "run_config.json"
    before = json.loads(path.read_text())
    assert before["judge_configuration"]["model"] == "judge-B"
    with pytest.raises(ValueError, match="Finish the pending judge refresh"):
        outer(tmp_path, "judge-C", resume=True, refresh_judge=True)
    after = json.loads(path.read_text())
    for key in ("judge_configuration", "judge_refresh_history", "original_config_snapshot"):
        assert after[key] == before[key]
    assert after == before
    # The inner validation also protects callers that bypass outer orchestration.
    changed = inner(outer(tmp_path, "judge-B", resume=True, refresh_judge=True), queries, refresh=True)
    changed.method_config, changed.dataset_config = configs("judge-C")
    changed.resolved_judge_model = resolve_judge_model_config(changed.method_config, get_api_config())
    with pytest.raises(ValueError, match="Finish the pending judge refresh"):
        changed._try_resume_from_checkpoint()
    changed.metrics_calculator.compute.assert_not_called()


def test_legacy_checkpoint_without_journal_seeds_original_before_replacement(tmp_path):
    manager = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    manager.create(1, 1, "independent")
    manager._checkpoint.result_journal = {}
    original = saved(unit("llm").queries_to_evaluate[0])
    manager.mark_query_completed("q0", original, persona_id=1)
    replacement = copy.deepcopy(original)
    replacement["score"] = .9
    replacement["details"]["judge_fingerprint"] = "judge-B"
    manager.mark_query_completed("q0", replacement, persona_id=1, replace=True)
    restored = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    restored.load()
    assert restored.get_completed_results()[1][0]["score"] == .9
    assert restored.get_resume_info()["completed_queries"] == 1
    rows = [json.loads(line) for line in manager.result_journal_path.read_text().splitlines()]
    assert rows[0]["result"] == original
    assert rows[1]["result"]["details"]["result_revision"] == 1


def test_failed_revision_append_does_not_expose_replacement(tmp_path, monkeypatch):
    manager = MedMemoryBenchCheckpointManager("method", "model", tmp_path)
    manager.create(1, 1, "independent")
    original = saved(unit("llm").queries_to_evaluate[0])
    manager.mark_query_completed("q0", original, persona_id=1)
    replacement = copy.deepcopy(original)
    replacement["score"] = .9
    monkeypatch.setattr(manager, "_append_result_journal", Mock(side_effect=OSError("write failed")))
    with pytest.raises(OSError):
        manager.mark_query_completed("q0", replacement, persona_id=1, replace=True)
    assert manager.get_completed_results()[1][0]["score"] == .1
    assert manager.get_resume_info()["completed_queries"] == 1


def test_refresh_with_force_still_rejects_non_judge_config_change(tmp_path):
    first = outer(tmp_path)
    method, dataset = configs("judge-B")
    dataset.prompt_protocol = "neutral"
    changed = Evaluator(method, dataset, output_dir=tmp_path, verbose=False, resume=True,
                        force_resume=True, refresh_judge=True,
                        method_config_name="config", dataset_config_name="medmemorybench")
    assert changed.output_dir != first.output_dir


def test_judge_permission_change_can_deactivate_batch_without_changing_resume_policy(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_BATCH_GCS_URI", raising=False)
    def make(judge, enabled, **kwargs):
        method, dataset = configs(judge)
        method.raw_config["judge_model"].update(provider="openrouter", batch=enabled)
        method.raw_config["query_model"]["batch"] = False
        method = MethodConfig.from_dict(method.raw_config)
        return Evaluator(method, dataset, output_dir=tmp_path, verbose=False, batch_api=True,
                         method_config_name="config", dataset_config_name="medmemorybench", **kwargs)
    first = make("judge-A", True)
    assert first.batch_api
    refreshed = make("judge-B", False, resume=True, refresh_judge=True)
    assert not refreshed.batch_api
    assert refreshed.output_dir == first.output_dir
