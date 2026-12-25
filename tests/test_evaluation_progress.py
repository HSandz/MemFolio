"""Progress must preserve execution, partial work, and quiet output."""

import io
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from tqdm.auto import tqdm

import utils.progress as progress
from benchmarks.locomo.native_unified.evaluator import NativeUnifiedLoCoMoEvaluator
from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator
from utils.llm_client import LLMResponse


@pytest.fixture
def bars(monkeypatch):
    created = []

    def create(**kwargs):
        kwargs["file"] = io.StringIO()
        bar = tqdm(**kwargs)
        created.append(bar)
        return bar

    monkeypatch.setattr(progress, "tqdm", create)
    return created


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_loop_progress_closes_and_keeps_completed_count_on_interruption(bars, error):
    with pytest.raises(error):
        with progress.progress_iter(None, [1, 2, 3], "Retrieval") as items:
            for item in items:
                if item == 2:
                    raise error()
    assert bars[0].n == 1
    assert bars[0].total == 3
    assert bars[0].disable  # tqdm marks a closed display disabled.


def test_concurrent_phase_operations_count_once_and_close(bars):
    phases = progress.PhaseProgress(None, {"Reader": 100})

    def read(index):
        with phases.operation("Reader"):
            if index % 10 == 0:
                raise ValueError("provider failure")

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(read, index) for index in range(100)]
        for future in futures:
            try:
                future.result()
            except ValueError:
                pass
    phases.close()
    assert len(bars) == 1
    assert bars[0].n == bars[0].total == 100
    assert bars[0].disable


def test_loop_progress_counts_processed_item_before_early_stop(bars):
    with progress.progress_iter(None, [1, 2, 3], "Memory build") as items:
        for item in items:
            if item == 2:
                break
    assert bars[0].n == 2
    assert bars[0].total == 3
    assert bars[0].disable


def test_batch_progress_counts_only_returned_requested_rows(bars):
    requests = [SimpleNamespace(request_id=key) for key in ("a", "b", "c")]

    def run(stage, submitted, **kwargs):
        assert bars[0].n == 0
        assert "waiting for batch" in bars[0].postfix
        assert submitted is requests
        assert kwargs == {"account_request_ids": {"a"}}
        return {"a": object(), "b": object(), "unrelated": object()}

    responses = progress.run_batch_stage(
        None, SimpleNamespace(run_stage=run), "judge", requests,
        desc="Judge (batch)", account_request_ids={"a"},
    )
    assert set(responses) == {"a", "b", "unrelated"}
    assert bars[0].n == 2
    assert bars[0].total == 3
    assert bars[0].disable


def test_all_progress_helpers_obey_quiet_mode(capsys):
    owner = SimpleNamespace(verbose=False)
    with progress.progress_iter(owner, [1, 2], "Retrieval") as items:
        assert list(items) == [1, 2]
    phases = progress.PhaseProgress(owner, {"Reader": 1})
    with phases.operation("Reader"):
        pass
    phases.close()
    progress.run_batch_stage(
        None, SimpleNamespace(run_stage=lambda *args: {}), "judge", [],
        desc="Judge (batch)", enabled=False,
    )
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_locomo_reader_resume_counts_only_missing_answers_and_closes(bars):
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.verbose = True
    evaluator.resume = True
    evaluator.dry_run = evaluator.batch_api = False
    evaluator._log = lambda *args: None
    evaluator._restore_answers = lambda *args, **kwargs: ({"a": "cached"}, {})
    evaluator._save_answers = lambda *args: None
    evaluator._checkpoint = lambda *args, **kwargs: None
    pending = {key: {"prepared": key} for key in ("a", "b", "c")}
    called = []

    def answer(item):
        called.append(item)
        if item == "c":
            raise KeyboardInterrupt()
        return LLMResponse("answer", input_tokens=1, output_tokens=1)

    with pytest.raises(KeyboardInterrupt):
        evaluator._read_answers(SimpleNamespace(answer=answer), pending)
    assert called == ["b", "c"]
    assert bars[0].desc == "Reader"
    assert bars[0].total == 2
    assert bars[0].n == 1
    assert bars[0].disable


def test_medmemorybench_phase_totals_exclude_completed_and_saved_stages(bars):
    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.execution_stage = "query"
    evaluator.verbose = True
    evaluator._is_deferred_judge_query = lambda query_id, context_id: query_id == "deferred"
    evaluator._checkpoint_manager = SimpleNamespace(
        is_query_completed=lambda query_id, **kwargs: query_id == "completed",
        get_query_states=lambda: {
            "1:2:prepared": {"state": "QUERY_PREPARED"},
            "1:2:answered": {"state": "ANSWER_COMPLETE"},
        },
    )
    queries = [SimpleNamespace(query_id=key) for key in (
        "new", "prepared", "answered", "completed", "deferred",
    )]
    evaluator._configure_query_progress([
        SimpleNamespace(context_id=1, unit_id=2, queries_to_evaluate=queries),
    ])
    assert bars == []
    assert evaluator._query_progress_total == 3
    totals = evaluator._phase_progress.totals
    assert totals["Retrieval"] == 1
    assert totals["Reader"] == 2
    assert totals["Judge / metrics"] == 3
    evaluator._run_progress_call("Retrieval", lambda: "evidence")
    evaluator._run_progress_call("Reader", lambda: "answer")
    evaluator._finish_query_progress()
    assert [bar.n for bar in bars] == [1, 1]
    assert all(bar.disable for bar in bars)


@pytest.mark.parametrize("interrupted", [False, True])
def test_medmemorybench_staged_execution_updates_actual_phase_boundaries(bars, interrupted):
    evaluator = MedMemoryBenchEvaluator.__new__(MedMemoryBenchEvaluator)
    evaluator.verbose = True
    evaluator._checkpoint_manager = None
    evaluator._phase_progress = progress.PhaseProgress(evaluator, {"Retrieval": 1, "Reader": 1})
    evaluator._format_query_prompt = lambda **kwargs: kwargs["question"]
    evaluator._answer_query_kwargs = lambda query: {}
    evaluator._query_artifact_references = lambda **kwargs: {}
    evaluator._query_batch_request_identity = lambda *args, **kwargs: ("request", None)
    evaluator._score_agent_response = lambda *args, **kwargs: None
    calls = []

    def prepare(**kwargs):
        calls.append("retrieval")
        return {"evidence": "medical history"}

    def answer(prepared):
        assert bars[0].n == 1
        assert prepared == {"evidence": "medical history"}
        calls.append("reader")
        if interrupted:
            raise KeyboardInterrupt()
        return SimpleNamespace(output="answer")

    evaluator.agent_manager = SimpleNamespace(prepare_query=prepare, answer_prepared_query=answer)
    query = SimpleNamespace(query_id="q", query_type="inference_generation", question="Question?")
    try:
        if interrupted:
            with pytest.raises(KeyboardInterrupt):
                evaluator._evaluate_query_staged(query, context_id=1, unit_id=2)
        else:
            evaluator._evaluate_query_staged(query, context_id=1, unit_id=2)
    finally:
        evaluator._finish_query_progress()
    assert calls == ["retrieval", "reader"]
    assert [bar.desc for bar in bars] == ["Retrieval", "Reader"]
    assert [bar.n for bar in bars] == [1, int(not interrupted)]
    assert all(bar.disable for bar in bars)
