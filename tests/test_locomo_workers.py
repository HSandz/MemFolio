"""Offline LoCoMo worker propagation, semantic parity, and recovery coverage."""

import ast
import json
import re
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

import benchmarks.locomo.native_unified.evaluator as native
from benchmarks.locomo.dataset import LoCoMoSession
from benchmarks.locomo.native_unified.backends import MemFolioRetrievalBackend
from benchmarks.locomo.native_unified.canonical import canonical_conversation
from benchmarks.locomo.native_unified.judge import CommonJudge
from benchmarks.locomo.native_unified.types import NativeRetrievalResult, RetrievedEvidence
from methods.memfolio_agent import MemFolioAgent
from metrics.base import MetricResult
from src.config import DatasetConfig, MethodConfig
from utils.llm_client import LLMResponse, get_usage_tracker


@pytest.fixture
def evaluator(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "get_tokenizer", lambda **kwargs: SimpleNamespace(
        encoding_name="test", encode=lambda text: list(text), decode=lambda tokens: "".join(tokens),
    ))
    method = MethodConfig.from_dict({
        "method_name": "memfolio", "method_type": "agentic_memory",
        "query_model": {"provider": "openai", "name": "reader", "batch": True},
        "judge_model": {"provider": "openai", "name": "judge", "batch": True},
    })
    dataset = DatasetConfig(dataset_name="locomo", raw_config={
        "evaluation": {"locomo_protocol": "official_shared_reader"},
    })
    result = native.NativeUnifiedLoCoMoEvaluator(
        method, dataset, tmp_path, workers=3, query_workers=2, verbose=False,
    )
    result._build_identity_value = "build"
    get_usage_tracker().reset()
    return result


class Calls:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = self.maximum = 0
        self.questions = []

    def run(self, question, content=None):
        with self.lock:
            self.active += 1
            self.maximum = max(self.maximum, self.active)
            self.questions.append(question)
        try:
            time.sleep(0.03 if question == "q0" else 0.01)
            response = LLMResponse(content or question, input_tokens=int(question[-1]) + 1,
                                   output_tokens=1, model="fake")
            get_usage_tracker().record(response)
            return response
        finally:
            with self.lock:
                self.active -= 1


def unit():
    return SimpleNamespace(context_id="sample", queries_to_evaluate=[
        SimpleNamespace(query_id=f"q{i}", question=f"q{i}", category=4, query_type="single_hop")
        for i in range(4)
    ])


def retrieval_backend(calls):
    def retrieve(question):
        calls.run(question)
        return NativeRetrievalResult([
            RetrievedEvidence(question, source_turn_ids=["D1:1"], native_rank=1),
        ], {"question": question})

    return SimpleNamespace(retrieve=retrieve)


def test_worker_limits_reach_locomo_adapter_and_do_not_change_identity(evaluator, monkeypatch):
    managers = []
    with monkeypatch.context() as patch:
        patch.setattr(native, "AgentManager", lambda *args, **kwargs: managers.append(kwargs))
        patch.setattr(native, "create_backend", lambda *args: object())
        evaluator._backend()
    assert managers == [{"workers": 3}]
    identity = evaluator._retrieval_identity(), evaluator._progress_identity()
    evaluator.workers = evaluator.query_workers = 1
    assert identity == (evaluator._retrieval_identity(), evaluator._progress_identity())
    evaluator.batch_api, evaluator.batch_mode = True, "sequential"
    evaluator.query_workers = 4
    assert evaluator._query_worker_count() == 1


@pytest.mark.parametrize("path", ["generic", "compiler"])
def test_query_preparation_overlaps_and_preserves_evidence_order_and_usage(evaluator, path):
    serial = None
    for count in (1, 2):
        evaluator.query_workers = count
        evaluator._logical_usage_records = {}
        calls = Calls()
        backend = retrieval_backend(calls)
        compiler_calls = Calls()
        backend.agent = SimpleNamespace(_llm_client=SimpleNamespace(
            chat=lambda messages, **kwargs: compiler_calls.run(messages[0]["content"]),
        ))
        backend.prepare_query_compiler_gate = lambda question: {
            "prepared": None, "compiler": {"messages": [{"content": question}]},
        }
        backend.retrieve_from_query_compiler_gate = lambda question, gate, content: (
            backend.retrieve(question) if content == question else pytest.fail("wrong compiler plan")
        )
        evaluator._active_backend = backend
        pending = {}
        reader = SimpleNamespace(prepare=lambda question, evidence: (question, evidence))
        {
            "generic": evaluator._retrieve_unit,
            "compiler": evaluator._retrieve_memfolio_compiler_unit,
        }[path](backend, unit(), reader, pending)
        assert calls.maximum == count
        assert [item["query"].query_id for item in pending.values()] == ["q0", "q1", "q2", "q3"]
        evidence = [(item["prepared"], item["rendered_evidence_sha256"]) for item in pending.values()]
        if serial is None:
            serial = evidence
        assert evidence == serial
        records = list(evaluator._logical_usage_records.values())
        for record in records:
            assert record["usage"]["query_phase"]["input_tokens"] == int(record["query_id"][-1]) + 1
        assert len(records) == (4 if path == "generic" else 8)
        if path != "generic":
            assert compiler_calls.maximum == count


def pending_answers():
    return {f"r{i}": {
        "query": SimpleNamespace(query_id=f"q{i}"), "context_id": "sample",
        "prepared": f"q{i}", "reader_request_identity": f"identity{i}",
        "rendered_evidence_sha256": f"evidence{i}",
    } for i in range(4)}


def test_realtime_reader_saves_completed_peers_and_resumes_only_failure(evaluator):
    calls = Calls()

    def answer(question):
        if question == "q0":
            raise RuntimeError("failed reader")
        return calls.run(question)

    with pytest.raises(RuntimeError, match="failed reader"):
        evaluator._read_answers(SimpleNamespace(answer=answer), pending_answers())
    assert calls.maximum == 2
    saved = json.loads(evaluator._answers_path.read_text())["answers"]
    assert set(saved) == {"r1", "r2", "r3"}
    assert {record["usage"]["query_phase"]["input_tokens"] for record in saved.values()} == {2, 3, 4}
    evaluator.resume = True
    calls = Calls()
    responses, _ = evaluator._read_answers(SimpleNamespace(answer=calls.run), pending_answers())
    assert calls.questions == ["q0"]
    assert responses == {f"r{i}": f"q{i}" for i in range(4)}


def test_reader_uses_batch_transport_when_eligible(evaluator):
    evaluator.batch_api = True
    stages = []
    evaluator._batch_stage = lambda owner, pending, **kwargs: (
        stages.append(kwargs["operation"]) or {key: LLMResponse("answer") for key in pending}
    )
    responses, _ = evaluator._read_answers(SimpleNamespace(
        answer=lambda item: pytest.fail("batch reader dispatched real-time call"),
    ), pending_answers())
    assert stages == ["common_reader"]
    assert len(responses) == 4


def test_parallel_judge_preserves_partial_votes_and_retries_only_missing(evaluator):
    evaluator.judge_config = replace(evaluator.judge_config, votes=3)
    evaluator.results = [MetricResult(
        query_id="q1", query_type="single_hop", question="q1", expected_answer="answer",
        model_output="answer", score=1.0, is_correct=True, details={"category": 4},
    )]
    evaluator.results[0].context_id = "sample"
    calls = Calls()
    attempts = 0
    lock = threading.Lock()

    def answer(question):
        nonlocal attempts
        with lock:
            attempts += 1
            fail = attempts == 1
        return calls.run(question, "bad json" if fail else '{"is_correct": true}')

    evaluator._judge = lambda: SimpleNamespace(
        prepare=lambda question, *args: question, answer=answer, parse=CommonJudge.parse,
    )
    with pytest.raises(RuntimeError, match="every vote"):
        evaluator._judge_results()
    assert calls.maximum == 2
    partial = json.loads(evaluator._judge_cache_path.with_name("native_unified_judge_votes.json").read_text())
    assert len(partial["votes"]) == 2
    evaluator.resume = True
    calls = Calls()
    evaluator._judge = lambda: SimpleNamespace(
        prepare=lambda question, *args: question,
        answer=lambda question: calls.run(question, '{"is_correct": true}'), parse=CommonJudge.parse,
    )
    evaluator._judge_results()
    assert calls.questions == ["q1"]
    verdict = evaluator.results[0].details["common_judge"]
    assert verdict["score"] == 1
    assert len(verdict["votes"]) == 3
    assert all(usage["judge_phase"]["input_tokens"] == 2 for usage in verdict["vote_usage"])


def test_all_and_snapshot_query_stages_keep_answers_scores_and_evidence(evaluator, tmp_path, monkeypatch):
    evaluator.method_config = MethodConfig.from_dict({
        **evaluator.method_config.raw_config, "method_name": "memfolio", "method_type": "baseline",
    })
    (tmp_path / "locomo10.json").write_text(json.dumps([{
        "sample_id": "sample", "conversation": {
            "speaker_a": "Alice", "speaker_b": "Bob",
            "session_1_date_time": "9:00 AM on 01 January, 2024",
            "session_1": [{"dia_id": "D1:1", "speaker": "Alice", "text": "I live in Boston."}],
        },
        "qa": [{"question": f"q{i}", "answer": "Boston", "category": 4, "evidence": ["D1:1"]}
               for i in range(4)],
    }]))
    evaluator.dataset_config = replace(evaluator.dataset_config, data_root_dir=str(tmp_path))

    def roles(result):
        reader_calls, judge_calls = Calls(), Calls()
        result._reader = lambda: SimpleNamespace(
            prepare=lambda question, evidence: question,
            answer=lambda question: reader_calls.run(question, "Boston"),
        )
        result._judge = lambda: SimpleNamespace(
            prepare=lambda question, *args: question,
            answer=lambda question: judge_calls.run(question, '{"is_correct": true}'),
            parse=CommonJudge.parse,
        )
        return reader_calls, judge_calls

    # Actual MemFolio memory with synthetic input and injected clients.
    from methods.memfolio_agent import MemFolioAgent
    from benchmarks.locomo.native_unified.backends import MemFolioRetrievalBackend
    class FixtureEmbeddings:
        def embed_documents(self, texts): return [[1., 0.] for _ in texts]
        def embed_query(self, text): return [1., 0.]
    class FixtureLLM:
        def chat(self, *args, **kwargs):
            return LLMResponse(content='{"episode_summary":"Alice lives in Boston.","claims":[]}')
    def backend(self):
        return MemFolioRetrievalBackend(MemFolioAgent(
            llm_client=FixtureLLM(), memory_llm_client=FixtureLLM(),
            embedding_client=FixtureEmbeddings()), {})
    monkeypatch.setattr(native.NativeUnifiedLoCoMoEvaluator, "_backend", backend)

    calls = roles(evaluator)
    first = evaluator.evaluate()
    assert [counter.maximum for counter in calls] == [2, 2]
    for count in (1, 2):
        query_dir = tmp_path / f"query-{count}"
        query_dir.mkdir()
        query = native.NativeUnifiedLoCoMoEvaluator(
            evaluator.method_config, evaluator.dataset_config, query_dir,
            execution_stage="query", memory_source_run_dir=tmp_path,
            workers=3, query_workers=count, verbose=False,
        )
        calls = roles(query)
        report = query.evaluate()
        assert [counter.maximum for counter in calls] == [count, count]
        assert [(r["query_id"], r["model_output"], r["score"], r["details"]["rendered_evidence_sha256"])
                for r in report.detailed_results] == [
            (r["query_id"], r["model_output"], r["score"], r["details"]["rendered_evidence_sha256"])
            for r in first.detailed_results
        ]
        assert all(r["details"]["common_judge"]["score"] == 1 for r in report.detailed_results)


def test_memfolio_build_overlaps_preparation_and_preserves_serial_snapshot():
    sessions = [LoCoMoSession(
        session_id=i + 1, content="", date_time=f"9:00 AM on 0{i + 1} January, 2024",
        dialogues=[{"dia_id": f"D{i + 1}:1", "speaker": "Alice", "text": "Boston",
                    "blip_caption": "A city"}],
    ) for i in range(3)]
    conversation = canonical_conversation("sample", sessions, "Alice", "Bob")

    class Embedder:
        def embed_documents(self, texts):
            return [[float(len(text)), 1.0] for text in texts]

    exported = []
    for count in (1, 3):
        calls = Calls()

        class LLM:
            def chat(self, messages, **kwargs):
                prompt = messages[-1]["content"]
                ids = ast.literal_eval(re.search(r"Allowed source_turn_ids: (\[[^\n]*?\])", prompt)[1])
                calls.run("q0")
                return SimpleNamespace(content=json.dumps({"episode_summary": "Boston", "claims": [{
                    "subject": "speaker:alice", "predicate": "location", "value": "Boston",
                    "qualifiers": {}, "polarity": "positive", "modality": "asserted",
                    "persistence": "event", "source_turn_ids": ids, "confidence": 1.0,
                }]}))

        agent = MemFolioAgent(llm_client=LLM(), memory_llm_client=LLM(),
                                embedding_client=Embedder(), memfolio_workers=count)
        backend = MemFolioRetrievalBackend(agent, {})
        backend.build(conversation)
        assert calls.maximum == count
        exported.append(agent.export_memory_state("sample"))
    assert exported[0] == exported[1]
    assert [episode["source_session_id"] for episode in exported[1]["episodes"]] == ["1", "2", "3"]
