"""Checkpoint cost and interruption/replay regressions, without provider calls."""
import json
from types import SimpleNamespace

import pytest

import benchmarks.locomo.native_unified.evaluator as native
from benchmarks.locomo.native_unified.evaluator import NativeUnifiedLoCoMoEvaluator
from benchmarks.locomo.native_unified.judge import CommonJudge, JudgeConfig
from benchmarks.locomo.native_unified.reader import ReaderConfig
from metrics.base import MetricResult
from utils.llm_client import LLMResponse, get_usage_tracker


def evaluator(tmp_path):
    result = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    result._logical_usage_path = tmp_path / 'usage.json'
    result._answers_path = tmp_path / 'answers.json'
    result._judge_cache_path = tmp_path / 'judge.json'
    result.reader_config = ReaderConfig('openai', 'reader')
    result.judge_config = JudgeConfig('openai', 'judge')
    result.primary_categories = [1, 2, 3, 4]
    result.execute_categories = None
    result.resume = False
    result.dry_run = False
    result.batch_api = False
    result.judge_enabled = True
    result.judge_required = True
    result.judge_adversarial = False
    result._judge_warning = None
    result._log = lambda *args: None
    get_usage_tracker().reset()
    return result


def record(result, key):
    result._record_logical_usage(key, identity=key, phase='query', operation='native_retrieval',
                                usage=None, usage_available=False)


def test_usage_batches_writes_and_skips_unchanged_replay(tmp_path, monkeypatch):
    result = evaluator(tmp_path)
    writes = []
    original = native.atomic_dump_json
    monkeypatch.setattr(native, 'atomic_dump_json', lambda path, payload: (writes.append(path), original(path, payload)))
    for index in range(149):
        record(result, str(index))
    assert len(writes) == 2
    result._save_logical_usage()
    assert len(writes) == 3
    for index in range(149):
        record(result, str(index))
    result._save_logical_usage()
    assert len(writes) == 3
    restarted = evaluator(tmp_path)
    assert len(restarted._load_logical_usage_records()) == 149


def test_usage_time_checkpoint_and_failed_write_retry(tmp_path, monkeypatch):
    result = evaluator(tmp_path)
    clock = [0.0]
    monkeypatch.setattr(native.time, 'monotonic', lambda: clock[0])
    record(result, 'first')
    assert not result._logical_usage_path.exists()
    clock[0] = 11.0
    original = native.atomic_dump_json
    def fail(*args):
        raise OSError('disk unavailable')
    monkeypatch.setattr(native, 'atomic_dump_json', fail)
    with pytest.raises(OSError):
        record(result, 'second')
    assert result._logical_usage_dirty
    monkeypatch.setattr(native, 'atomic_dump_json', original)
    result._save_logical_usage()
    assert set(json.loads(result._logical_usage_path.read_text())['records']) == {'first', 'second'}


@pytest.mark.parametrize('error', [KeyboardInterrupt, RuntimeError])
def test_evaluation_flushes_usage_on_exit(tmp_path, error):
    result = evaluator(tmp_path)
    def run():
        record(result, 'completed')
        raise error('stop')
    result._evaluate = run
    with pytest.raises(error):
        result.evaluate()
    assert 'completed' in json.loads(result._logical_usage_path.read_text())['records']


def requests(result):
    return {str(i): {'query': SimpleNamespace(query_id=str(i)), 'context_id': 'ctx',
                    'reader_request_identity': result._reader_request_identity(str(i), 'evidence'),
                    'rendered_evidence_sha256': 'hash', 'prepared': {'question': str(i)}}
            for i in range(2)}


def test_reader_saves_partial_answers_and_resumes_only_missing(tmp_path):
    result = evaluator(tmp_path)
    pending = requests(result)
    calls = []
    def answer(item):
        calls.append(item['question'])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return LLMResponse('tea', input_tokens=3, output_tokens=1)
    with pytest.raises(KeyboardInterrupt):
        result._read_answers(SimpleNamespace(answer=answer), pending)
    assert set(json.loads(result._answers_path.read_text())['answers']) == {'0'}
    restarted = evaluator(tmp_path)
    restarted.resume = True
    replayed = []
    answers, _ = restarted._read_answers(SimpleNamespace(answer=lambda item: (
        replayed.append(item['question']) or LLMResponse('coffee', input_tokens=3, output_tokens=1))), pending)
    assert replayed == ['1']
    assert answers == {'0': 'tea', '1': 'coffee'}


def judged_results():
    results = [MetricResult(str(i), 'single_hop', 0.0, False, 'answer', 'reference', f'question {i}',
                            {'category': 4}) for i in range(2)]
    for result in results:
        result.context_id = 'ctx'
    return results


@pytest.mark.parametrize('votes', [1, 3])
def test_judge_interruption_preserves_verdicts_or_partial_votes(tmp_path, votes):
    result = evaluator(tmp_path)
    result.judge_config = JudgeConfig('openai', 'judge', votes=votes)
    result.results = judged_results()
    calls = []
    def answer(_prepared):
        calls.append(True)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return LLMResponse('{"is_correct": true}', input_tokens=4, output_tokens=2)
    result._judge = lambda: SimpleNamespace(prepare=lambda *args: {}, parse=CommonJudge.parse, answer=answer)
    with pytest.raises(KeyboardInterrupt):
        result._judge_results()
    if votes == 1:
        assert len(json.loads(result._judge_cache_path.read_text())) == 1
    else:
        assert len(json.loads((tmp_path / 'native_unified_judge_votes.json').read_text())['votes']) == 1
    restarted = evaluator(tmp_path)
    restarted.judge_config = result.judge_config
    restarted.results = judged_results()
    new_calls = []
    restarted._judge = lambda: SimpleNamespace(prepare=lambda *args: {}, parse=CommonJudge.parse,
        answer=lambda prepared: (new_calls.append(True) or LLMResponse('{"is_correct": true}', input_tokens=4, output_tokens=2)))
    restarted._judge_results()
    assert len(new_calls) == 2 * votes - 1
    assert all(item.details['common_judge']['is_correct'] for item in restarted.results)
    before, _ = restarted._logical_usage()
    restarted._judge_results()
    after, _ = restarted._logical_usage()
    assert len(new_calls) == 2 * votes - 1
    assert after == before


def test_answers_are_saved_before_usage_accounting(tmp_path):
    result = evaluator(tmp_path)
    result._save_retrieval = lambda pending: None
    pending = requests(result)
    def account(*args, **kwargs):
        assert len(json.loads(result._answers_path.read_text())['answers']) == 2
        raise KeyboardInterrupt
    result._record_logical_usage = account
    with pytest.raises(KeyboardInterrupt):
        result._finish_pending(SimpleNamespace(answer=lambda prepared: LLMResponse('tea')), pending)


def test_judge_verdict_is_flushed_if_accounting_is_interrupted(tmp_path):
    result = evaluator(tmp_path)
    result.results = judged_results()[:1]
    result._judge = lambda: SimpleNamespace(prepare=lambda *args: {}, parse=CommonJudge.parse,
                                          answer=lambda prepared: LLMResponse('{"is_correct": true}'))
    def account(*args, **kwargs):
        raise KeyboardInterrupt
    result._record_logical_usage = account
    with pytest.raises(KeyboardInterrupt):
        result._judge_results()
    assert len(json.loads(result._judge_cache_path.read_text())) == 1


def test_batch_judging_preserves_order_usage_and_replays(tmp_path):
    result = evaluator(tmp_path)
    result.results = judged_results()[:1]
    result.judge_config = JudgeConfig('openai', 'judge', votes=3)
    result.batch_api = True
    result._judge = lambda: SimpleNamespace(prepare=lambda *args: {}, parse=CommonJudge.parse)
    calls = []
    def batch(owner, pending, **kwargs):
        calls.append(True)
        return {key: SimpleNamespace(content=json.dumps({'is_correct': item['vote'] != 1}),
                                     input_tokens=4, output_tokens=2, duration_seconds=0.1, status=None)
                for key, item in reversed(list(pending.items()))}
    result._batch_stage = batch
    result._judge_results()
    votes = result.results[0].details['common_judge']['votes']
    assert [vote['is_correct'] for vote in votes] == [True, False, True]
    before, _ = result._logical_usage()
    result._judge_results()
    assert len(calls) == 1
    assert result._logical_usage()[0] == before


def test_judging_persistence_failure_is_not_swallowed(tmp_path, monkeypatch):
    result = evaluator(tmp_path)
    result.results = judged_results()
    result.CHECKPOINT_RECORDS = 1
    result._judge = lambda: SimpleNamespace(prepare=lambda *args: {}, parse=CommonJudge.parse,
        answer=lambda prepared: LLMResponse('{"is_correct": true}'))
    def fail(path, payload):
        raise OSError('disk unavailable')
    monkeypatch.setattr(native, 'atomic_dump_json', fail)
    with pytest.raises(OSError, match='disk unavailable'):
        result._judge_results()


def test_failed_judgments_keep_successes_without_logging_completion(tmp_path):
    result = evaluator(tmp_path)
    result.results = judged_results()
    messages = []
    result._log = messages.append
    calls = []
    def answer(prepared):
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError('provider unavailable')
        return LLMResponse('{"is_correct": false}')
    result._judge = lambda: SimpleNamespace(prepare=lambda *args: {}, parse=CommonJudge.parse, answer=answer)
    with pytest.raises(RuntimeError, match='every vote'):
        result._judge_results()
    assert len(json.loads(result._judge_cache_path.read_text())) == 1
    assert not any('completed and checkpointed' in message for message in messages)


def test_changed_judge_does_not_reuse_partial_votes(tmp_path):
    result = evaluator(tmp_path)
    result.judge_config = JudgeConfig('openai', 'judge', votes=3)
    result.results = judged_results()[:1]
    calls = []
    def answer(prepared):
        calls.append(True)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return LLMResponse('{"is_correct": true}')
    result._judge = lambda: SimpleNamespace(prepare=lambda *args: {}, parse=CommonJudge.parse, answer=answer)
    with pytest.raises(KeyboardInterrupt):
        result._judge_results()
    restarted = evaluator(tmp_path)
    restarted.judge_config = JudgeConfig('openai', 'different-judge', votes=3)
    restarted.results = judged_results()[:1]
    new_calls = []
    restarted._judge = lambda: SimpleNamespace(prepare=lambda *args: {}, parse=CommonJudge.parse,
        answer=lambda prepared: (new_calls.append(True) or LLMResponse('{"is_correct": false}')))
    restarted._judge_results()
    assert len(new_calls) == 3
    assert not restarted.results[0].details['common_judge']['is_correct']
