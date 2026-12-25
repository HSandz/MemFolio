import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.locomo.dataset import LoCoMoSession
from benchmarks.locomo.native_unified.base import validate_retrieval_inputs
from benchmarks.locomo.native_unified.budget import pack_evidence
from benchmarks.locomo.native_unified.backends import AdapterRetrievalBackend, MemFolioRetrievalBackend
from benchmarks.locomo.native_unified.registry import backend_capability, create_backend
from benchmarks.locomo.native_unified.evaluator import NativeUnifiedLoCoMoEvaluator, _native_query_usage, _provider_credentials, _stable_hash, _usage_stats_for_response
from benchmarks.locomo.native_unified.validation import validate_native_unified_run
from benchmarks.locomo.native_unified.reader import ReaderConfig
from benchmarks.locomo.native_unified.base import NativeMemoryBuildError, NativeRetrievalError
from benchmarks.locomo.native_unified.canonical import canonical_conversation
from benchmarks.locomo.native_unified.reader import prepare_reader_messages
from benchmarks.locomo.native_unified.judge import CommonJudge, JudgeConfig, judge_identity, prepare_judge_messages
from benchmarks.locomo.native_unified.renderer import render_evidence
from benchmarks.locomo.native_unified.types import NativeRetrievalResult, RetrievedEvidence
from main import format_evaluation_result_summary
from src.result import EvaluationReport, ResultCollector
from metrics.base import MetricResult
from utils.llm_client import LLMResponse, get_usage_tracker
from utils.vertex_batch import BatchChatRequest


def test_canonical_input_exposes_source_turns_but_not_qa_annotations():
    session = LoCoMoSession(session_id=1, content="Alice: A fact", date_time="10:00 AM on 01 January, 2024", dialogues=[
        {"dia_id": "D1:1", "speaker": "Alice", "text": "A fact", "blip_caption": "A photo"},
    ])
    conversation = canonical_conversation("sample", [session], "Alice", "Bob")
    assert conversation.turns[0].turn_id == "D1:1"
    assert conversation.turns[0].blip_caption == "A photo"
    assert not hasattr(conversation, "answer")
    assert not hasattr(conversation, "category")


@pytest.mark.parametrize("key", ["answer", "category", "evidence", "judge_output", "expected_answers"])
def test_native_retrieval_rejects_evaluator_only_values(key):
    with pytest.raises(ValueError, match="evaluator-only"):
        validate_retrieval_inputs({key: "leak"})


def test_renderer_is_method_neutral_and_reader_is_category_blind():
    rendered = render_evidence([RetrievedEvidence("hello", "note-1", "A-MEM Note", 1, visible_timestamp="today", visible_speaker="Alice")])
    messages = prepare_reader_messages("What happened?", rendered)
    assert "A-MEM" not in rendered
    assert "[Evidence 1]" in rendered
    assert "category" not in messages[0]["content"].lower()


def test_budget_preserves_native_order_and_caps_exactly():
    evidence = [RetrievedEvidence("one two", native_rank=1), RetrievedEvidence("three four", native_rank=2)]
    packed, used = pack_evidence(evidence, 3, lambda text: len(text.split()), lambda text, count: " ".join(text.split()[:count]))
    assert [item.native_rank for item in packed] == [1, 2]
    assert used == 3
    assert packed[1].text == "three"


def test_common_reader_preparation_is_transport_independent():
    realtime = prepare_reader_messages("Question?", "[Evidence 1]\nFact")
    batch = prepare_reader_messages("Question?", "[Evidence 1]\nFact")
    assert realtime == batch


def test_common_judge_identity_covers_all_judgment_inputs():
    config = JudgeConfig("openai", "judge", temperature=0.0, votes=3)
    first = judge_identity("Question?", "reference", "answer", config)
    assert first != judge_identity("Question changed?", "reference", "answer", config)
    assert first != judge_identity("Question?", "reference changed", "answer", config)
    assert first != judge_identity("Question?", "reference", "answer changed", config)
    assert "category" not in prepare_judge_messages("Question?", "reference", "answer")[0]["content"].lower()


def test_adapter_bridge_never_calls_method_final_answer_generation():
    class Adapter:
        def __init__(self):
            self.query_called = False

        def set_context_id(self, _context_id):
            pass

        def memorize(self, *_args, **_kwargs):
            pass

        def prepare_batch_query(self, question, **_kwargs):
            return {"retrieved_memories": [{"memory": question, "memory_id": "m1"}]}

        def query(self, *_args, **_kwargs):
            self.query_called = True
            raise AssertionError("native bridge must not generate an answer")

        def reset(self):
            pass

    conversation = canonical_conversation("sample", [], "Alice", "Bob")
    adapter = Adapter()
    backend = AdapterRetrievalBackend(adapter, {})
    backend.build(conversation)
    result = backend.retrieve("only retrieval")
    assert result.evidence[0].text == "only retrieval"
    assert adapter.query_called is False


def test_adapter_bridge_uses_structured_sessions_and_nested_provenance():
    class Adapter:
        def __init__(self):
            self.memorize_calls = []

        def set_context_id(self, _context_id):
            pass

        def memorize(self, _text, **kwargs):
            self.memorize_calls.append(kwargs)

        def retrieve_native_evidence(self, _question):
            return [{
                "memory": "A remembered fact",
                "all_provenance_evidence": [{"evidence": {
                    "source_session_id": "1",
                    "source_turn_ids": ["D1:1"],
                }}],
            }]

        def reset(self):
            pass

    sessions = [
        LoCoMoSession(session_id=1, content="", date_time="9:00 AM on 01 January, 2024", dialogues=[
            {"dia_id": "D1:1", "speaker": "Alice", "text": "A fact"},
        ]),
        LoCoMoSession(session_id=2, content="", date_time="9:00 AM on 02 January, 2024", dialogues=[
            {"dia_id": "D2:1", "speaker": "Bob", "text": "Another fact"},
        ]),
    ]
    adapter = Adapter()
    backend = AdapterRetrievalBackend(
        adapter, {},
    )
    backend.build(canonical_conversation("sample", sessions, "Alice", "Bob"))
    result = backend.retrieve("What happened?")

    assert [call["memory_sessions"][0]["session_id"] for call in adapter.memorize_calls] == ["1", "2"]
    assert adapter.memorize_calls[0]["memory_items"][0]["source_turn_id"] == "D1:1"
    assert adapter.memorize_calls[-1]["is_last_session"] is True
    assert result.evidence[0].source_turn_ids == ["D1:1"]
    assert result.evidence[0].source_session_ids == ["1"]
    assert result.evidence[0].visible_timestamp is None
    assert result.evidence[0].visible_speaker is None
    assert "Date:" not in render_evidence(result.evidence)
    assert result.evidence[0].source_turn_ids == ["D1:1"]


def test_adapter_bridge_uses_original_memory_when_memory_is_empty():
    class Adapter:
        def set_context_id(self, _context_id):
            pass

        def memorize(self, *_args, **_kwargs):
            pass

        def retrieve_native_evidence(self, _question):
            return [{"memory": "", "original_memory": "Visible fallback"}]

        def reset(self):
            pass

    backend = AdapterRetrievalBackend(Adapter(), {})
    backend.build(canonical_conversation("sample", [], "Alice", "Bob"))
    assert backend.retrieve("question").evidence[0].text == "Visible fallback"












def test_locomo_result_serialization_uses_mean_f1_when_generic_score_is_absent(tmp_path):
    report = EvaluationReport(
        "method", "model", "locomo", "start", "end", 1.0,
        {"total": 2, "mean_f1": 0.25, "queries_f1_ge_0_5": 1},
    )
    path = ResultCollector()._save_result_json(report, tmp_path, "run", {})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["score_summary"]["overall_avg_score"] == 0.25
    assert payload["score_summary"]["queries_f1_ge_0_5"] == 1


def test_cli_result_summary_uses_f1_for_every_f1_report():
    assert format_evaluation_result_summary({
        "mean_f1": 0.418, "f1_query_count": 1540,
        "queries_f1_ge_0_5": 665, "overall_accuracy": 0.0,
    }) == "Results: mean_f1=41.80% | F1 >= 0.5: 665/1540"


def test_common_judge_rejects_string_boolean():
    with pytest.raises(ValueError, match="boolean"):
        CommonJudge.parse('{"is_correct": "false"}')


def test_common_judge_accepts_one_fenced_verdict_with_surplus_brace():
    response = '```json\n{"is_correct": false, "reason": "Wrong answer"}}\n```'
    assert CommonJudge.parse(response) == {"is_correct": False, "reason": "Wrong answer"}


def test_common_judge_rejects_multiple_or_conflicting_verdicts():
    with pytest.raises(ValueError, match="content after"):
        CommonJudge.parse('{"is_correct": true}{"is_correct": false}')
    with pytest.raises(ValueError, match="content after"):
        CommonJudge.parse('{"is_correct": true} extra text')


def _method_owned_native_evaluator(tmp_path, monkeypatch, *, query_model=None, judge_model=None, raw_dataset=None):
    from src.config import DatasetConfig, MethodConfig
    monkeypatch.setattr(
        "benchmarks.locomo.native_unified.evaluator.get_tokenizer",
        lambda **_kwargs: SimpleNamespace(encoding_name="test", encode=lambda text: list(text), decode=lambda value: "".join(value)),
    )
    data = {
        "method_name": "memfolio", "method_type": "baseline",
        "query_model": query_model or {"provider": "openai", "name": "model-A", "max_tokens": 400, "max_completion_tokens": 32000, "batch": False, "local_cache": "read_only", "reasoning_effort": "high", "service_tier": "priority"},
        "judge_model": judge_model or {"provider": "openrouter", "name": "model-B", "max_tokens": 500, "local_cache": "read_write"},
    }
    dataset = DatasetConfig(dataset_name="locomo", raw_config=raw_dataset or {"evaluation": {"locomo_protocol": "official_shared_reader"}})
    return NativeUnifiedLoCoMoEvaluator(MethodConfig.from_dict(data), dataset, tmp_path)


def test_method_query_model_configures_locomo_common_reader(tmp_path, monkeypatch):
    evaluator = _method_owned_native_evaluator(tmp_path, monkeypatch)
    reader = evaluator.reader_config
    assert (reader.provider, reader.model) == ("openai", "model-A")
    assert (reader.max_tokens, reader.max_completion_tokens) == (400, 32000)
    assert (reader.local_cache, reader.batch) == ("read_only", False)
    assert (reader.reasoning_effort, reader.service_tier) == ("high", "priority")


def test_method_judge_model_uses_standard_resolver(tmp_path, monkeypatch):
    evaluator = _method_owned_native_evaluator(tmp_path, monkeypatch)
    assert (evaluator.judge_config.provider, evaluator.judge_config.model) == ("openrouter", "model-B")
    assert evaluator.judge_config.local_cache == "read_write"
    assert evaluator.judge_config.votes == 1


def test_method_owned_semantic_identities_respect_transport_settings(tmp_path, monkeypatch):
    first = _method_owned_native_evaluator(tmp_path / "first", monkeypatch)
    same = _method_owned_native_evaluator(
        tmp_path / "same", monkeypatch,
        query_model={"provider": "openai", "name": "model-A", "max_tokens": 400, "max_completion_tokens": 32000, "batch": True, "local_cache": "refresh", "reasoning_effort": "high", "service_tier": "priority"},
        judge_model={"provider": "openrouter", "name": "model-B", "max_tokens": 500, "batch": False, "local_cache": "off"},
    )
    changed_query = _method_owned_native_evaluator(
        tmp_path / "query", monkeypatch,
        query_model={"provider": "openai", "name": "model-C"},
    )
    changed_judge = _method_owned_native_evaluator(
        tmp_path / "judge", monkeypatch,
        judge_model={"provider": "openrouter", "name": "model-C"},
    )
    assert first._reader_identity() == same._reader_identity()
    assert first._judge_identity() == same._judge_identity()
    assert first._reader_identity() != changed_query._reader_identity()
    assert first._judge_identity() != changed_judge._judge_identity()
    assert first._progress_identity() == same._progress_identity()
    assert first._progress_identity() != changed_query._progress_identity()
    assert first._progress_identity() != changed_judge._progress_identity()


def test_native_unified_initializes_without_dataset_llm_roles(tmp_path, monkeypatch):
    evaluator = _method_owned_native_evaluator(tmp_path, monkeypatch, raw_dataset={"evaluation": {"locomo_protocol": "official_shared_reader"}})
    assert evaluator.reader_config.model == "model-A"
    assert evaluator.judge_config.model == "model-B"


def test_legacy_dataset_llm_roles_do_not_override_method_models(tmp_path, monkeypatch):
    evaluator = _method_owned_native_evaluator(tmp_path, monkeypatch, raw_dataset={
        "evaluation": {"locomo_protocol": "official_shared_reader"},
        "reader": {"provider": "local", "model": "legacy-reader"},
        "judge": {"provider": "local", "model": "legacy-judge", "enabled": False},
    })
    assert (evaluator.reader_config.provider, evaluator.reader_config.model) == ("openai", "model-A")
    assert (evaluator.judge_config.provider, evaluator.judge_config.model) == ("openrouter", "model-B")
    assert evaluator.judge_enabled is True


def test_generic_native_retrieval_llm_usage_is_recorded_once(tmp_path):
    from benchmarks.locomo.dataset import LoCoMoQuery

    tracker = get_usage_tracker()
    tracker.reset()
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator._logical_usage_path = tmp_path / "usage.json"
    evaluator._logical_usage_records = {}
    evaluator._logical_usage_unavailable = []
    evaluator._logical_retrieval_identity = lambda: "retrieval-identity"
    evaluator._active_queries = lambda _unit: [LoCoMoQuery(
        "q1", "Question?", "single_hop", ["answer"], category=4, evidence=["D1:1"],
    )]
    evaluator._evidence_budget = lambda *_args: 100
    evidence = RetrievedEvidence("fact", "memory-1", source_turn_ids=["D1:1"])
    evaluator._tokenizer = SimpleNamespace(encode=lambda text: list(text))
    evaluator._pack_for_reader = lambda *_args: ([evidence], len(evaluator._tokenizer.encode(render_evidence([evidence]))))
    evaluator.context_budget = 100
    evaluator._reader_request_identity = lambda *_args: "reader-request"
    evaluator._log = lambda *_args: None
    unit = SimpleNamespace(context_id="sample")

    class Backend:
        context_mode = "query_specific"

        def retrieve(self, _question):
            tracker.record(LLMResponse("result", input_tokens=7, output_tokens=5, latency=0, model="planner"))
            return NativeRetrievalResult([evidence], {})

    pending = {}
    evaluator._retrieve_unit(Backend(), unit, None, pending)
    assert len(evaluator._logical_usage_records) == 1
    usage = next(iter(evaluator._logical_usage_records.values()))["usage"]
    assert usage["query_phase"]["call_count"] == 1
    assert usage["query_phase"]["input_tokens"] == 7
    assert usage["query_phase"]["output_tokens"] == 5
    assert usage["operations"]["query"]["native_retrieval"]["call_count"] == 1


def test_memfolio_compiler_uses_batch_stage_when_outer_batch_is_active():
    from src.config import MethodConfig

    query = SimpleNamespace(query_id="q1", question="Question?", category=1)
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.method_config = MethodConfig.from_dict({
        "method_name": "memfolio", "method_type": "agentic_memory",
        "query_model": {"provider": "openrouter", "name": "query-model", "batch": True},
    })
    evaluator.batch_api = True
    evaluator.batch_mode = "combined"
    evaluator._active_queries = lambda _unit: [query]
    evaluator._log = lambda *_args: None
    evaluator._record_logical_usage = lambda *_args, **_kwargs: None
    evaluator._logical_retrieval_identity = lambda: "retrieval-id"
    evaluator._add_retrieved_query = lambda *_args, **_kwargs: None
    calls = []
    evaluator._batch_stage = lambda *_args, **kwargs: calls.append(kwargs["operation"]) or {
        next(iter(_args[1])): LLMResponse(
            "search plan", input_tokens=4, output_tokens=2, latency=0, model="query-model",
        ),
    }
    unit = SimpleNamespace(context_id="sample")

    class Backend:
        agent = SimpleNamespace(_llm_client=object())

        def prepare_query_compiler_gate(self, _question):
            return {"prepared": None, "compiler": {"messages": []}}

        def retrieve_from_query_compiler_gate(self, *_args):
            return NativeRetrievalResult([], {})

    evaluator._retrieve_memfolio_compiler_unit(Backend(), unit, None, {})
    assert calls == ["native_query_compiler"]


def test_rendered_budget_charges_headers_and_keeps_rank_order():
    evidence = [
        RetrievedEvidence("one two", native_rank=1, visible_timestamp="today", visible_speaker="Alice"),
        RetrievedEvidence("three four", native_rank=2, visible_timestamp="tomorrow", visible_speaker="Bob"),
    ]
    count = lambda text: len(text.split())
    packed, used = pack_evidence(evidence, 8, count, lambda text, n: " ".join(text.split()[:n]), render_evidence)
    assert [item.native_rank for item in packed] == [1]
    assert used == count(render_evidence(packed)) <= 8


def test_rendered_budget_partial_item_is_deterministic():
    evidence = [RetrievedEvidence("one two three four", native_rank=1, visible_timestamp="today", visible_speaker="Alice")]
    count = lambda text: len(text.split())
    first = pack_evidence(evidence, 8, count, lambda text, n: " ".join(text.split()[:n]), render_evidence)
    second = pack_evidence(evidence, 8, count, lambda text, n: " ".join(text.split()[:n]), render_evidence)
    assert first == second
    assert first[0][0].metadata["truncated"] is True
    assert count(render_evidence(first[0])) <= 8


def test_usage_phase_context_restores_and_batch_stage_does_not_choose_phase():
    tracker = get_usage_tracker()
    tracker.reset()
    tracker.set_phase("query")
    with tracker.phase("judge"):
        tracker.record(LLMResponse("ok", input_tokens=3, output_tokens=2, latency=0.0, model="model"))
    tracker.record(LLMResponse("ok", input_tokens=1, output_tokens=1, latency=0.0, model="model"))
    usage = tracker.get_stats()
    assert usage["judge_phase"]["total_tokens"] == 5
    assert usage["query_phase"]["total_tokens"] == 2
    request = BatchChatRequest("id", [], 0.0, 1, phase="native-unified-judge", accounting_phase="judge")
    assert request.phase == "native-unified-judge"
    assert request.accounting_phase == "judge"


def test_native_query_usage_includes_compiler_without_reader_duplication():
    tracker = get_usage_tracker()
    tracker.reset()
    with tracker.phase("query"), tracker.scope("native_query_compiler"):
        tracker.record(LLMResponse("plan", input_tokens=20, output_tokens=3, latency=0.0, model="compiler"))
    with tracker.phase("query"), tracker.scope("native_retrieval"):
        tracker.record(LLMResponse("rewrite", input_tokens=4, output_tokens=1, latency=0.0, model="retriever"))
    with tracker.phase("query"), tracker.scope("common_reader"):
        tracker.record(LLMResponse("answer", input_tokens=30, output_tokens=4, latency=0.0, model="reader"))
    usage = tracker.get_stats()
    assert _native_query_usage(usage)["total_tokens"] == 28
    assert usage["operations"]["query"]["common_reader"]["total_tokens"] == 34
    assert usage["query_phase"]["total_tokens"] == 62


def test_effective_reader_and_judge_provider_credentials_are_not_openai_defaults():
    api = SimpleNamespace(
        google_ai_studio_api_keys="gemini-key", openrouter_api_key="router-key",
        openrouter_base_url="https://router.example/v1", judge_api_key="judge-key",
        judge_api_keys="judge-gemini-key", judge_base_url="https://judge.example/v1",
        openai_api_key="openai-key", openai_base_url="https://openai.example/v1",
    )
    assert _provider_credentials("gemini", api) == ("gemini-key", None)
    assert _provider_credentials("openrouter", api) == ("router-key", "https://router.example/v1")
    assert _provider_credentials("gemini", api, judge=True) == ("judge-gemini-key", "https://judge.example/v1")
    assert _provider_credentials("openrouter", api, judge=True) == ("judge-key", "https://judge.example/v1")


def test_native_unified_result_headlines_survive_serialization(tmp_path):
    summary = {
        "total": 2, "mean_f1": 0.5, "official_f1_cat_1_4": 0.5,
        "f1_query_count": 1, "queries_f1_ge_0_5": 1, "fraction_f1_ge_0_5": 1.0,
        "llm_judge_accuracy_cat_1_4": 1.0, "llm_judge_correct_count_cat_1_4": 1,
        "llm_judge_query_count_cat_1_4": 1, "adversarial_abstention_accuracy": 0.0,
        "adversarial_query_count": 1, "evidence_recall_at_context_budget": 0.5,
        "evidence_recall_coverage_count": 1, "full_evidence_chain_recall": 0.0,
        "full_evidence_chain_coverage_count": 1, "mean_rendered_context_tokens": 11.0,
        "p50_rendered_context_tokens": 11, "p95_rendered_context_tokens": 11,
        "max_rendered_context_tokens": 11, "mean_native_retrieved_item_count": 2.0,
        "by_type": {"single_hop": {"mean_f1": 0.5}},
    }
    report = EvaluationReport("method", "model", "locomo", "start", "end", 1.0, summary, metadata={"locomo_protocol": "native_unified"})
    path = ResultCollector()._save_result_json(report, tmp_path, "run", {})
    score = json.loads(path.read_text(encoding="utf-8"))["score_summary"]
    assert score["llm_judge_query_count_cat_1_4"] == 1
    assert score["adversarial_query_count"] == 1
    assert score["mean_rendered_context_tokens"] == 11.0


def test_common_judge_deduplicates_identity_and_attaches_every_result(tmp_path):
    class Client:
        def __init__(self):
            self.calls = 0

        def chat(self, _messages):
            self.calls += 1
            return SimpleNamespace(content='{"is_correct": true, "reason": "same"}')

    client = Client()
    judge = SimpleNamespace(
        answer=lambda _prepared: client.chat([]),
        prepare=lambda *_args: {"messages": []}, parse=CommonJudge.parse,
    )
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.judge_config = JudgeConfig("openai", "judge", votes=1)
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.judge_adversarial = False
    evaluator.batch_api = False
    evaluator._judge_cache_path = tmp_path / "judge.json"
    evaluator._judge = lambda: judge
    evaluator.results = [
        MetricResult("one", "single_hop", 0.0, False, "answer", "reference", "question", {"category": 4}),
        MetricResult("two", "single_hop", 0.0, False, "answer", "reference", "question", {"category": 4}),
    ]
    evaluator._judge_results()
    assert client.calls == 1
    assert all(result.details["common_judge"]["is_correct"] for result in evaluator.results)
    evaluator._judge_results()
    assert client.calls == 1
    assert all(result.details["common_judge"]["cache_hit"] for result in evaluator.results)


def test_common_judge_leaves_category_five_unjudged_by_default(tmp_path):
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.judge_config = JudgeConfig("openai", "judge", votes=1)
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.judge_adversarial = False
    evaluator.batch_api = False
    evaluator._judge_cache_path = tmp_path / "judge.json"
    evaluator._judge = lambda: pytest.fail("category five must not construct a judge")
    evaluator.results = [MetricResult("five", "adversarial", 0.0, False, "answer", "reference", "question", {"category": 5})]
    evaluator._judge_results()
    assert "common_judge" not in evaluator.results[0].details


def test_common_judge_batch_attaches_deduplicated_verdicts(tmp_path):
    judge = SimpleNamespace(
        client=object(),
        prepare=lambda *_args: {"messages": [{"role": "user", "content": "judge"}]},
        parse=CommonJudge.parse,
    )
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.judge_config = JudgeConfig("gemini", "judge", votes=1)
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.judge_adversarial = False
    evaluator.batch_api = True
    evaluator._judge_cache_path = tmp_path / "judge.json"
    evaluator._judge = lambda: judge
    observed = {}
    def batch_stage(_owner, pending, **kwargs):
        observed.update(kwargs)
        return {
            request_id: SimpleNamespace(content='{"is_correct": true}', status="")
            for request_id in pending
        }
    evaluator._batch_stage = batch_stage
    evaluator.results = [
        MetricResult("one", "single_hop", 0.0, False, "answer", "reference", "question", {"category": 1}),
        MetricResult("two", "single_hop", 0.0, False, "answer", "reference", "question", {"category": 1}),
    ]

    evaluator._judge_results()

    assert observed["usage_phase"] == "judge"
    assert observed["operation"] == "common_judge"
    assert all(item.details["common_judge"]["is_correct"] for item in evaluator.results)




def test_adapter_snapshot_contract_restores_native_state(tmp_path):
    class SnapshotAdapter:
        def __init__(self):
            self.context_id = None
            self.records = []

        def set_context_id(self, context_id):
            self.context_id = context_id

        def memorize(self, _text, **_kwargs):
            self.records = [{
                "memory": "Alice visited Paris.", "memory_id": "note-1",
                "source_turn_ids": ["D1:1"], "source_session_ids": ["1"],
            }]
            return SimpleNamespace(success=True)

        @staticmethod
        def supports_memory_snapshots():
            return True

        def export_memory_state(self):
            return {"context_id": self.context_id, "records": self.records}

        def import_memory_state(self, state):
            self.context_id = state["context_id"]
            self.records = state["records"]

        def retrieve_native_evidence(self, _question):
            return self.records

        def reset(self):
            pass

    session = LoCoMoSession(session_id=1, content="", date_time="today", dialogues=[
        {"dia_id": "D1:1", "speaker": "Alice", "text": "Alice visited Paris."},
    ])
    conversation = canonical_conversation("sample", [session], "Alice", "Bob")
    writer = AdapterRetrievalBackend(SnapshotAdapter(), {})
    writer.build(conversation)
    snapshot = tmp_path / "native.json"
    writer.save_snapshot(snapshot)
    reader = AdapterRetrievalBackend(SnapshotAdapter(), {})
    assert reader.supports_snapshot is True
    reader.load_snapshot(snapshot)
    assert reader.retrieve("Where did Alice visit?").evidence[0].native_id == "note-1"


def test_query_stage_restores_snapshot_before_running_retrieval(tmp_path):
    class Backend:
        supports_snapshot = True

        def __init__(self):
            self.loaded = False
            self.reset_called = False

        def load_snapshot(self, path):
            assert path.is_file()
            self.loaded = True

        def reset(self):
            self.reset_called = True

    unit = SimpleNamespace(context_id="ctx", queries_to_evaluate=[])
    dataset = SimpleNamespace(
        get_evaluation_units=lambda: [unit], get_total_queries=lambda: 0,
    )
    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir()
    # The filename is the stable context-id hash used by the evaluator.
    from benchmarks.locomo.native_unified.evaluator import _stable_hash
    expected_path = snapshot_dir / f"{_stable_hash('ctx')[:16]}.json"
    expected_path.write_text("{}", encoding="utf-8")
    snapshot_record = {
        "context_id": "ctx", "path": str(expected_path.relative_to(tmp_path)),
        "sha256": hashlib.sha256(expected_path.read_bytes()).hexdigest(),
        "size_bytes": expected_path.stat().st_size, "sidecars": [],
        "snapshot_schema_version": 1,
    }
    manifest = tmp_path / "native_unified_memory_manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 2, "build_identity": "build", "method": "memfolio",
        "snapshots": [snapshot_record], "memory_artifact_sha256": _stable_hash([
            {"context_id": "ctx", "sha256": snapshot_record["sha256"], "sidecars": []}
        ]),
    }), encoding="utf-8")

    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.execution_stage = "query"
    evaluator.dry_run = False
    evaluator.resume = False
    evaluator.memory_source_run_dir = tmp_path
    evaluator._log = lambda _message: None
    evaluator._reader = lambda: None
    evaluator._dataset = lambda: dataset
    evaluator._build_identity = lambda _dataset: "build"
    evaluator._build_identity_value = None
    evaluator._snapshot_dir = snapshot_dir
    evaluator._snapshot_manifest = manifest
    evaluator._memory_source_dir = tmp_path
    evaluator.method_config = SimpleNamespace(method_name="memfolio")
    backend = Backend()
    evaluator._backend = lambda: backend
    evaluator._load_snapshot = lambda loaded_backend, _unit: loaded_backend.load_snapshot(expected_path) or {}
    observed = []
    evaluator._retrieve_unit = lambda loaded_backend, *_args: observed.append(loaded_backend.loaded)
    evaluator._save_retrieval = lambda _pending: None
    evaluator._save_answers = lambda _answers, _pending: None
    evaluator._save_logical_usage = lambda: None
    evaluator.judge_enabled = False
    evaluator._judge_results = lambda *_args, **_kwargs: pytest.fail("retrieval-only invoked common judge")
    evaluator._report = lambda *_args: "reported"

    assert evaluator.evaluate() == "reported"
    assert observed == [True]
    assert backend.reset_called is True


def test_query_stage_rejects_backend_without_faithful_snapshot(tmp_path):
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text("{}", encoding="utf-8")
    record = {"context_id": "ctx", "path": "snapshot.json", "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(), "size_bytes": snapshot.stat().st_size, "sidecars": [], "snapshot_schema_version": 1}
    (tmp_path / "native_unified_memory_manifest.json").write_text(json.dumps({
        "schema_version": 2, "build_identity": "build", "method": "unsnapshottable",
        "snapshots": [record], "memory_artifact_sha256": _stable_hash([{"context_id": "ctx", "sha256": record["sha256"], "sidecars": []}]),
    }), encoding="utf-8")
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.execution_stage = "query"
    evaluator.dry_run = False
    evaluator.resume = False
    evaluator.memory_source_run_dir = tmp_path
    evaluator._memory_source_dir = tmp_path
    evaluator._log = lambda _message: None
    evaluator._reader = lambda: None
    evaluator._dataset = lambda: SimpleNamespace(
        get_evaluation_units=lambda: [SimpleNamespace(context_id="ctx", queries_to_evaluate=[])],
    )
    evaluator._build_identity = lambda _dataset: "build"
    evaluator._build_identity_value = None
    evaluator._backend = lambda: SimpleNamespace(supports_snapshot=False)
    evaluator.method_config = SimpleNamespace(method_name="unsnapshottable")

    with pytest.raises(ValueError, match="does not support faithful memory snapshots"):
        evaluator.evaluate()


def test_build_usage_delta_preserves_service_tier_and_recomputes_rates(monkeypatch, tmp_path):
    import benchmarks.locomo.native_unified.evaluator as native

    tracker = get_usage_tracker()
    tracker.reset()

    class Backend:
        provenance = {}

        def build(self, _conversation):
            tracker.record(LLMResponse(
                "ok", input_tokens=10, output_tokens=5, latency=2.0,
                provider_cached_input_tokens=4, provider_service_tier="flex",
            ))
            return SimpleNamespace(memory_item_count=1, metadata={})

    monkeypatch.setattr(native, "backend_capability", lambda _config: {})
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.method_config = SimpleNamespace(method_name="memfolio", agent_params={})
    evaluator.dataset_config = None
    evaluator._build_identity_value = "build"
    evaluator.output_dir = tmp_path
    evaluator._logical_usage_path = tmp_path / "native_unified_logical_usage.json"
    evaluator.build_logs = []
    evaluator._unit_memory_digests = {}
    evaluator._log = lambda *_args: None
    unit = SimpleNamespace(
        context_id="ctx", unit_id="ctx", sessions_to_inject=[],
        metadata={"speaker_a": "A", "speaker_b": "B"},
    )

    evaluator._build_unit(Backend(), unit, save_snapshot=False)

    usage = evaluator.build_logs[0]["memorize_usage_delta"]
    assert usage["provider_service_tier_counts"] == {"flex": 1}
    assert usage["provider_cache_hit_rate"] == 1.0
    assert usage["avg_latency"] == 2.0


def test_logical_usage_ledger_is_durable_idempotent_and_keeps_unavailable(tmp_path):
    usage = {
        "memorize_phase": {},
        "query_phase": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10, "call_count": 1},
        "judge_phase": {}, "operations": {"query": {"common_reader": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10, "call_count": 1}}},
    }
    judge_usage = {
        "memorize_phase": {}, "query_phase": {},
        "judge_phase": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7, "call_count": 1},
        "operations": {"judge": {"common_judge": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7, "call_count": 1}}},
    }
    path = tmp_path / "native_unified_logical_usage.json"
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator._logical_usage_path = path
    evaluator._record_logical_usage("reader:req", identity="reader-id", phase="query", operation="common_reader", usage=usage, usage_available=True, context_id="ctx", query_id="q", request_id="req")
    evaluator._record_logical_usage("judge:verdict:0", identity="judge-id", phase="judge", operation="common_judge", usage=judge_usage, usage_available=True, context_ids=["ctx"], query_ids=["q"], request_id="vote")
    evaluator._record_logical_usage("legacy:reader", identity="legacy", phase="query", operation="common_reader", usage=None, usage_available=False, context_id="old", request_id="old")
    before, unavailable = evaluator._logical_usage()
    assert before["total"]["call_count"] == 2
    assert before["total"]["total_tokens"] == 17
    assert unavailable and unavailable[0]["usage_available"] is False
    evaluator._record_logical_usage("reader:req", identity="reader-id", phase="query", operation="common_reader", usage=usage, usage_available=True, context_id="ctx", query_id="q", request_id="req")

    evaluator._save_logical_usage()
    restarted = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    restarted._logical_usage_path = path
    after, unavailable_after = restarted._logical_usage()
    assert after == before
    assert after["total"]["call_count"] == 2
    assert unavailable_after == unavailable
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["records"]["reader:req"]["context_id"] == "ctx"
    assert persisted["records"]["legacy:reader"]["usage_available"] is False


def test_batch_response_usage_preserves_provider_cache_and_tier_fields():
    stats = _usage_stats_for_response(SimpleNamespace(
        input_tokens=10, output_tokens=4, duration_seconds=1.0,
        provider_cached_input_tokens=6, provider_cache_write_tokens=2,
        provider_service_tier="flex", visible_output_tokens=3, thinking_tokens=1,
    ), "query", "common_reader")
    usage = stats["query_phase"]
    assert usage["provider_cached_input_tokens"] == 6
    assert usage["provider_cache_write_tokens"] == 2
    assert usage["provider_cache_hit_count"] == 1
    assert usage["provider_service_tier_counts"] == {"flex": 1}
    assert usage["visible_output_tokens"] == 3
    assert usage["thinking_tokens"] == 1


def test_full_primary_headline_requires_all_samples_and_categories():
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.execute_categories = None
    units = [SimpleNamespace(queries_to_evaluate=[SimpleNamespace(category=c) for c in (1, 2, 3, 4)])]
    full = SimpleNamespace(_available_sample_count=10, _samples={str(i): {} for i in range(10)})
    subset = SimpleNamespace(_available_sample_count=10, _samples={"one": {}})
    category_subset = [SimpleNamespace(queries_to_evaluate=[SimpleNamespace(category=c) for c in (1, 2, 3)])]
    assert evaluator._full_primary_scope(full, units) is True
    assert evaluator._full_primary_scope(subset, units) is False
    assert evaluator._full_primary_scope(full, category_subset) is False
    evaluator.execute_categories = [1, 2, 3]
    assert evaluator._full_primary_scope(full, units) is False


def test_metric_variants_keep_official_score_canonical(monkeypatch):
    import metrics.locomo_metrics as locomo_metrics

    monkeypatch.setattr(locomo_metrics, "compute_legacy_medmemorybench_locomo_f1", lambda *_args, **_kwargs: 0.0)
    result = locomo_metrics.LoCoMoF1Metric().compute("q", "single_hop", "Paris", ["Paris"], category=4)
    assert result.score == result.details["f1_variants"]["official_locomo"] == 1.0
    assert result.details["f1_variants"]["legacy_medmemorybench"] == 0.0


def _write_integrity_manifest(run_dir, *, with_sidecar=True):
    snapshot = run_dir / "memory.json"
    snapshot.write_text("{}", encoding="utf-8")
    sidecars = []
    if with_sidecar:
        sidecar = run_dir / "embedding.faiss"
        sidecar.write_bytes(b"index")
        sidecars.append({"path": sidecar.name, "sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(), "size_bytes": sidecar.stat().st_size})
    record = {
        "context_id": "ctx", "path": snapshot.name,
        "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "size_bytes": snapshot.stat().st_size, "sidecars": sidecars,
        "snapshot_schema_version": 1,
    }
    artifact_hash = _stable_hash([{"context_id": "ctx", "sha256": record["sha256"], "sidecars": sidecars}])
    manifest = {"schema_version": 2, "build_identity": "build", "method": "memfolio", "snapshots": [record], "memory_artifact_sha256": artifact_hash}
    (run_dir / "native_unified_memory_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return snapshot, run_dir / "embedding.faiss"


def test_snapshot_manifest_integrity_detects_snapshot_and_sidecar_mutation(tmp_path):
    from benchmarks.locomo.native_unified.validation import validate_snapshot_manifest

    snapshot, sidecar = _write_integrity_manifest(tmp_path)
    assert validate_snapshot_manifest(tmp_path)["snapshot_count"] == 1
    snapshot.write_text("{\"mutated\": true}", encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot (size|hash) mismatch"):
        validate_snapshot_manifest(tmp_path)

    snapshot, sidecar = _write_integrity_manifest(tmp_path)
    sidecar.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="sidecar (size|hash) mismatch"):
        validate_snapshot_manifest(tmp_path)
    snapshot, sidecar = _write_integrity_manifest(tmp_path)
    sidecar.unlink()
    with pytest.raises(ValueError, match="sidecar is missing"):
        validate_snapshot_manifest(tmp_path)


def test_snapshot_manifest_accepts_numeric_thinking_usage(tmp_path):
    from benchmarks.locomo.native_unified.validation import validate_snapshot_manifest
    from utils.llm_client import TokenUsage

    _write_integrity_manifest(tmp_path)
    path = tmp_path / "native_unified_memory_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["snapshots"][0]["memorize_usage_delta"] = TokenUsage(
        thinking_tokens=17, provider_cache_write_tokens=19,
    ).to_dict()
    path.write_text(json.dumps(manifest))
    assert validate_snapshot_manifest(tmp_path)["snapshot_count"] == 1


def test_corrupt_snapshot_fails_before_reader_or_backend_calls(tmp_path):
    _snapshot, _sidecar = _write_integrity_manifest(tmp_path, with_sidecar=False)
    (tmp_path / "memory.json").write_text("changed", encoding="utf-8")
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.dry_run = False
    evaluator.execution_stage = "query"
    evaluator.resume = False
    evaluator._memory_source_dir = tmp_path
    evaluator.memory_source_run_dir = tmp_path
    evaluator._dataset = lambda: SimpleNamespace(get_evaluation_units=lambda: [])
    evaluator._build_identity = lambda _dataset: "build"
    evaluator._reader = lambda: pytest.fail("reader initialized before integrity validation")
    evaluator._backend = lambda: pytest.fail("backend initialized before integrity validation")
    with pytest.raises(ValueError, match="snapshot (size|hash) mismatch"):
        evaluator.evaluate()


def test_native_unified_retrieval_only_runs_retrieval_without_reader_or_judge(tmp_path, monkeypatch):
    import benchmarks.locomo.native_unified.evaluator as native
    monkeypatch.setattr(native, "backend_capability", lambda _config: {})
    _write_integrity_manifest(tmp_path, with_sidecar=False)
    query = SimpleNamespace(
        query_id="q1", query_type="single_hop", category=4,
        question="Where?", evidence=["turn-1"],
    )
    unit = SimpleNamespace(context_id="ctx", queries_to_evaluate=[query])
    dataset = SimpleNamespace(get_evaluation_units=lambda: [unit], get_total_queries=lambda: 1)

    class Backend:
        supports_snapshot = True
        def __init__(self): self.retrieval_calls = 0
        def retrieve(self, _question):
            self.retrieval_calls += 1
            return NativeRetrievalResult([RetrievedEvidence("Paris", "m1", "turn", 1, source_turn_ids=["turn-1"])])
        def reset(self): pass

    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.dry_run = False
    evaluator.execution_stage = "query"
    evaluator.resume = False
    evaluator.retrieval_only = True
    evaluator.batch_mode = "combined"
    evaluator.memory_source_run_dir = tmp_path
    evaluator._memory_source_dir = tmp_path
    evaluator._build_identity = lambda _dataset: "build"
    evaluator.method_config = SimpleNamespace(method_name="memfolio")
    evaluator._dataset = lambda: dataset
    evaluator._log = lambda *_args: None
    evaluator._reader = lambda: pytest.fail("retrieval-only initialized common reader")
    backend = Backend()
    evaluator._backend = lambda: backend
    evaluator._load_snapshot = lambda *_args: {"path": "memory.json"}
    evaluator._retrieve_unit = lambda _backend, _unit, _reader, pending: pending.update({
        "request": {"query": query, "context_id": "ctx", "evidence": backend.retrieve(query.question).evidence,
                    "rendered_context_tokens": 1, "native_retrieval_time_seconds": 0.0,
                    "native_retrieved_item_count": 1},
    })
    evaluator._retrieval_path = tmp_path / "retrieval.json"
    evaluator._save_retrieval = lambda _pending: None
    evaluator.collector = ResultCollector()
    evaluator.results = []
    evaluator.judge_enabled = False
    evaluator._report = lambda *_args: "reported"
    assert evaluator.evaluate() == "reported"
    assert backend.retrieval_calls == 1
    assert len(evaluator.results) == 1
    assert evaluator.results[0].score is None
    assert evaluator.results[0].model_output == ""
    assert evaluator.results[0].details["evaluation_status"] == "retrieval_only"


def test_query_stage_references_imported_memory_artifacts(tmp_path):
    source = tmp_path / "memory-run"
    source.mkdir()
    manifest = source / "native_unified_memory_manifest.json"
    build = source / "locomo_method_model_memory_build.json"
    manifest.write_text("{}", encoding="utf-8")
    build.write_text("{}", encoding="utf-8")
    output = tmp_path / "query-run"
    output.mkdir()
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.execution_stage = "query"
    evaluator.output_dir = output
    evaluator._memory_source_dir = source
    evaluator._snapshot_manifest = manifest

    references = evaluator._source_artifact_references()

    assert set(references) == {"source_memory_snapshot_manifest", "source_memory_build"}
    assert all((output / relative).is_file() for relative in references.values())


def test_adapter_provenance_never_becomes_visible_metadata():
    class Adapter:
        def set_context_id(self, _context_id):
            pass

        def memorize(self, *_args, **_kwargs):
            return SimpleNamespace(success=True)

        def retrieve_native_evidence(self, _question):
            return [{"memory": "Alice visited Paris.", "source_turn_ids": ["D1:1"]}]

        def reset(self):
            pass

    session = LoCoMoSession(session_id=1, content="", date_time="2023-01-01", dialogues=[
        {"dia_id": "D1:1", "speaker": "Alice", "text": "Alice visited Paris."},
    ])
    backend = AdapterRetrievalBackend(Adapter(), {})
    backend.build(canonical_conversation("sample", [session], "Alice", "Bob"))
    evidence = backend.retrieve("Where?").evidence
    rendered = render_evidence(evidence)
    assert "Date:" not in rendered
    assert "Speaker:" not in rendered
    assert evidence[0].source_turn_ids == ["D1:1"]


def test_explicit_native_visible_metadata_is_rendered():
    evidence = RetrievedEvidence("Alice visited Paris.", visible_timestamp="2023-01-01", visible_speaker="Alice")
    rendered = render_evidence([evidence])
    assert "Date: 2023-01-01" in rendered
    assert "Speaker: Alice" in rendered


def test_adapter_build_failure_stops_before_retrieval():
    class Adapter:
        def set_context_id(self, _context_id):
            pass

        def memorize(self, *_args, **_kwargs):
            return SimpleNamespace(success=False, action="provider failure")

        def reset(self):
            pass

    session = LoCoMoSession(session_id=1, content="", date_time="today", dialogues=[
        {"dia_id": "D1:1", "speaker": "Alice", "text": "Fact"},
    ])
    with pytest.raises(NativeMemoryBuildError, match="provider failure"):
        AdapterRetrievalBackend(Adapter(), {}).build(canonical_conversation("sample", [session], "Alice", "Bob"))


def test_adapter_dict_build_failure_stops_before_retrieval():
    class Adapter:
        def set_context_id(self, _context_id):
            pass

        def memorize(self, *_args, **_kwargs):
            return {"success": False, "error": "index write failed"}

        def reset(self):
            pass

    session = LoCoMoSession(session_id=1, content="", date_time="today", dialogues=[
        {"dia_id": "D1:1", "speaker": "Alice", "text": "Fact"},
    ])
    with pytest.raises(NativeMemoryBuildError, match="index write failed"):
        AdapterRetrievalBackend(Adapter(), {}).build(canonical_conversation("sample", [session], "Alice", "Bob"))






def test_adapter_retrieval_failure_is_not_converted_to_empty_evidence():
    class Adapter:
        def set_context_id(self, _context_id):
            pass

        def memorize(self, *_args, **_kwargs):
            return SimpleNamespace(success=True)

        def retrieve_native_evidence(self, _question):
            raise RuntimeError("provider unavailable")

        def reset(self):
            pass

    backend = AdapterRetrievalBackend(Adapter(), {})
    backend.build(canonical_conversation("sample", [], "Alice", "Bob"))
    with pytest.raises(NativeRetrievalError, match="Adapter"):
        backend.retrieve("question")


def test_common_judge_uses_strict_majority(tmp_path):
    class Client:
        values = iter((
            '{"is_correct": true}', '{"is_correct": false}', '{"is_correct": true}',
        ))

        def chat(self, _messages):
            return SimpleNamespace(content=next(self.values))

    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.judge_config = JudgeConfig("openai", "judge", votes=3)
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.judge_adversarial = False
    evaluator.batch_api = False
    evaluator._judge_cache_path = tmp_path / "judge.json"
    evaluator._judge = lambda: SimpleNamespace(
        answer=lambda _prepared: SimpleNamespace(content=next(Client.values)),
        prepare=lambda *_args: {"messages": []}, parse=CommonJudge.parse,
    )
    evaluator.results = [MetricResult("one", "single_hop", 0.0, False, "answer", "reference", "question", {"category": 1})]

    evaluator._judge_results()

    verdict = evaluator.results[0].details["common_judge"]
    assert verdict["is_correct"] is True
    assert [vote["is_correct"] for vote in verdict["votes"]] == [True, False, True]


def test_reader_answer_cache_validates_rendered_evidence(tmp_path):
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.reader_config = ReaderConfig("openai", "reader", 0.0, 10)
    evaluator._answers_path = tmp_path / "answers.json"
    first = "Alice likes tea"
    second = "Alice likes coffee"
    pending_a = {
        "request": {
            "reader_request_identity": evaluator._reader_request_identity("What does Alice like?", first),
            "rendered_evidence_sha256": hashlib.sha256(first.encode()).hexdigest(),
        }
    }
    evaluator._save_answers({"request": "tea"}, pending_a)
    assert evaluator._restore_answers(pending_a) == {"request": "tea"}
    pending_b = {
        "request": {
            "reader_request_identity": evaluator._reader_request_identity("What does Alice like?", second),
            "rendered_evidence_sha256": hashlib.sha256(second.encode()).hexdigest(),
        }
    }
    assert evaluator._restore_answers(pending_b) == {}


def test_identity_layers_invalidate_only_their_owned_configuration():
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator._build_identity_value = "build"
    evaluator.context_budget = 100
    evaluator._tokenizer_name = "cl100k_base"
    evaluator.method_config = SimpleNamespace(
        method_name="method", build_config={}, retrieval_config={}, agent_params={},
        memorize_model=SimpleNamespace(name="memory-a"), embedding=SimpleNamespace(model="embed-a"),
        model=SimpleNamespace(name="query-a"), query_model=None,
    )
    evaluator.reader_config = ReaderConfig("openai", "reader-a", 0.0, 10)
    evaluator.judge_config = JudgeConfig("openai", "judge-a", votes=1)
    first_build = evaluator._build_identity(SimpleNamespace(get_evaluation_units=lambda: []))
    base_retrieval = evaluator._retrieval_identity()
    base_reader = evaluator._reader_identity()
    base_judge = evaluator._judge_identity()
    evaluator.reader_config = ReaderConfig("openai", "reader-b", 0.0, 10)
    assert evaluator._retrieval_identity() == base_retrieval
    assert evaluator._reader_identity() != base_reader
    evaluator.method_config.retrieval_config = {"top_k": 2}
    assert evaluator._retrieval_identity() != base_retrieval
    assert evaluator._build_identity(SimpleNamespace(get_evaluation_units=lambda: [])) == first_build
    evaluator.method_config.memorize_model = SimpleNamespace(name="memory-b")
    assert evaluator._build_identity(SimpleNamespace(get_evaluation_units=lambda: [])) != first_build
    build_after_memory_model = evaluator._build_identity(SimpleNamespace(get_evaluation_units=lambda: []))
    evaluator.method_config.embedding = SimpleNamespace(model="embed-b")
    assert evaluator._build_identity(SimpleNamespace(get_evaluation_units=lambda: [])) != build_after_memory_model
    retrieval_after_embedding = evaluator._retrieval_identity()
    evaluator.method_config.model = SimpleNamespace(name="query-b")
    assert evaluator._retrieval_identity() != retrieval_after_embedding
    build_before_judge = evaluator._build_identity(SimpleNamespace(get_evaluation_units=lambda: []))
    retrieval_before_judge = evaluator._retrieval_identity()
    reader_before_judge = evaluator._reader_identity()
    evaluator.judge_config = JudgeConfig("openai", "judge-b", votes=1)
    assert evaluator._judge_identity() != base_judge
    assert evaluator._build_identity(SimpleNamespace(get_evaluation_units=lambda: [])) == build_before_judge
    assert evaluator._retrieval_identity() == retrieval_before_judge
    assert evaluator._reader_identity() == reader_before_judge




def test_memfolio_query_compiler_stops_at_native_retrieval_boundary():
    class CompilerClient:
        def chat(self, _messages, **_kwargs):
            get_usage_tracker().record(LLMResponse(
                '{"searches": []}', input_tokens=20, output_tokens=3,
                latency=0.0, model="compiler",
            ))
            return SimpleNamespace(content='{"searches": []}')

    class Agent:
        planner_mode = "query_compiler"
        _llm_client = CompilerClient()

        def prepare_query_compiler_gate(self, _question, **_kwargs):
            return {
                "prepared": None,
                "compiler": {"messages": [{"role": "user", "content": "plan"}], "temperature": 0.0, "max_tokens": 9},
                "telemetry": {"compilation_triggered": True},
            }

        def prepare_query_compiler_result(self, _question, content, **_kwargs):
            assert content == '{"searches": []}'
            return {"retrieved_memories": [{"memory": "native evidence", "memory_id": "m1"}]}

        def query(self, *_args, **_kwargs):
            raise AssertionError("MemFolio final answer generation must not run")

        def reset(self):
            pass

    tracker = get_usage_tracker()
    tracker.reset()
    backend = MemFolioRetrievalBackend(Agent(), {})
    backend.conversation = canonical_conversation("sample", [], "Alice", "Bob")
    with tracker.phase("query"), tracker.scope("native_retrieval"):
        result = backend.retrieve("Where?")

    assert [item.text for item in result.evidence] == ["native evidence"]
    usage = tracker.get_stats()
    assert usage["query_phase"]["total_tokens"] == 23
    assert usage["operations"]["query"]["native_query_compiler"]["total_tokens"] == 23


def test_memfolio_planner_off_stops_at_native_retrieval_boundary():
    class Agent:
        planner_mode = "off"

        @staticmethod
        def prepare_batch_query(question, **_kwargs):
            return {"retrieved_memories": [{
                "memory": f"native evidence for {question}", "memory_id": "state-1",
            }]}

        @staticmethod
        def query(*_args, **_kwargs):
            raise AssertionError("MemFolio final answer generation must not run")

        @staticmethod
        def reset():
            pass

    backend = MemFolioRetrievalBackend(Agent(), {})
    backend.conversation = canonical_conversation("sample", [], "Alice", "Bob")
    result = backend.retrieve("Where?")

    assert [item.text for item in result.evidence] == ["native evidence for Where?"]


def test_memfolio_iterative_mode_fails_closed_without_a_retrieval_boundary():
    backend = MemFolioRetrievalBackend(SimpleNamespace(planner_mode="iterative"), {})
    backend.conversation = canonical_conversation("sample", [], "Alice", "Bob")

    with pytest.raises(NativeRetrievalError, match="no verified retrieval-only boundary"):
        backend.retrieve("Where?")


def test_memfolio_compiler_batch_stage_precedes_native_retrieval():
    class Agent:
        planner_mode = "query_compiler"
        _llm_client = object()

    class Backend(MemFolioRetrievalBackend):
        def __init__(self):
            self.agent = Agent()
            self.gates = []
            self.finished = []

        def prepare_query_compiler_gate(self, question):
            self.gates.append(question)
            return {
                "prepared": None,
                "compiler": {
                    "messages": [{"role": "user", "content": question}],
                    "temperature": 0.0,
                    "max_tokens": 17,
                    "response_format": {"type": "json_object"},
                },
            }

        def retrieve_from_query_compiler_gate(self, question, _gate, content=None):
            self.finished.append((question, content))
            return NativeRetrievalResult([RetrievedEvidence(content, native_rank=1)])

    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.batch_api = True
    evaluator.method_config = SimpleNamespace(
        query_model=SimpleNamespace(provider="gemini", name="compiler", temperature=0.0, max_completion_tokens=99, batch=True),
        model=SimpleNamespace(provider="gemini", name="fallback", temperature=0.0, max_completion_tokens=99),
    )
    observed = {}

    def run_stage(_owner, prepared, **kwargs):
        observed.update(kwargs)
        observed["prepared"] = prepared
        return {request_id: SimpleNamespace(content=f"plan:{item['query'].question}", status="") for request_id, item in prepared.items()}

    captured = []
    evaluator._batch_stage = run_stage
    evaluator._add_retrieved_query = lambda unit, query, _reader, pending, retrieved, elapsed: captured.append((unit.context_id, query.query_id, retrieved.evidence[0].text, elapsed))
    unit = SimpleNamespace(
        context_id="ctx", queries_to_evaluate=[
            SimpleNamespace(query_id="q1", question="first"),
            SimpleNamespace(query_id="q2", question="second"),
        ],
    )
    backend = Backend()
    evaluator._retrieve_memfolio_compiler_unit(backend, unit, None, {})

    assert backend.gates == ["first", "second"]
    assert backend.finished == [("first", "plan:first"), ("second", "plan:second")]
    assert captured and all(row[3] >= 0.0 for row in captured)
    assert observed["stage"].startswith("native-unified-event-state-query-compiler-")
    assert observed["usage_phase"] == "query"
    assert observed["operation"] == "native_query_compiler"
    assert all(item["prepared"]["response_format"] == {"type": "json_object"} for item in observed["prepared"].values())

    observed.clear()
    evaluator.method_config.query_model.batch = False
    realtime_backend = Backend()
    realtime_backend.agent._llm_client = SimpleNamespace(chat=lambda messages, **kwargs: SimpleNamespace(
        content=f"plan:{messages[0]['content']}"
    ))
    evaluator._retrieve_memfolio_compiler_unit(realtime_backend, unit, None, {})
    assert observed == {}
    assert realtime_backend.finished == [("first", "plan:first"), ("second", "plan:second")]


def test_batch_stage_records_unavailable_per_request_latency_and_prepared_contract(tmp_path, monkeypatch):
    class Client:
        def __init__(self):
            self.requests = []

        def run_stage(self, _stage, requests):
            self.requests = requests
            return {request.request_id: SimpleNamespace(content="ok", status="", duration_seconds=None) for request in requests}

        @staticmethod
        def get_stage_summaries():
            return [{"stage": "native-unified-reader", "input_tokens": 7, "output_tokens": 3}]

    client = Client()
    monkeypatch.setattr(
        "benchmarks.locomo.native_unified.evaluator.create_batch_client",
        lambda *_args, **_kwargs: client,
    )
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.output_dir = tmp_path
    evaluator.batch_gcs_uri = None
    evaluator.batch_wait = True
    evaluator._batch_stages = []
    evaluator._log = lambda _message: None
    responses = evaluator._batch_stage(
        SimpleNamespace(client=object()),
        {"r1": {"prepared": {
            "messages": [{"role": "user", "content": "read"}],
            "temperature": 0.2, "max_tokens": 12,
            "response_format": {"type": "json_object"},
        }}},
        stage="native-unified-reader", usage_phase="query",
        operation="common_reader", prefix="reader",
        config={"provider": "gemini", "model": "reader", "temperature": 0.0, "max_tokens": 99},
    )

    assert responses["r1"].content == "ok"
    assert client.requests[0].temperature == 0.2
    assert client.requests[0].max_tokens == 12
    assert client.requests[0].response_format == {"type": "json_object"}
    assert client.requests[0].accounting_phase == "query"
    assert client.requests[0].operation == "common_reader"
    assert evaluator._batch_stages[0]["per_request_latency_unavailable_for_batch"] is True
    assert evaluator._batch_stages[0]["input_tokens"] == 7


def test_batch_stage_reports_success_failure_and_missing_counts_separately(tmp_path, monkeypatch):
    class Client:
        def run_stage(self, _stage, _requests):
            return {
                "ok": SimpleNamespace(content="ok", status="", duration_seconds=None),
                "failed": SimpleNamespace(content="", status="provider failed", duration_seconds=None),
            }

    monkeypatch.setattr(
        "benchmarks.locomo.native_unified.evaluator.create_batch_client",
        lambda *_args, **_kwargs: Client(),
    )
    evaluator = object.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.output_dir = tmp_path
    evaluator.batch_gcs_uri = None
    evaluator.batch_wait = True
    evaluator._batch_stages = []
    evaluator._log = lambda _message: None
    prepared = {
        request_id: {"prepared": {"messages": [{"role": "user", "content": request_id}]}}
        for request_id in ("ok", "failed", "missing")
    }
    evaluator._batch_stage(
        SimpleNamespace(client=object()), prepared,
        stage="native-unified-reader", usage_phase="query", operation="common_reader",
        prefix="reader", config={"provider": "gemini", "model": "reader", "temperature": 0.0, "max_tokens": 9},
    )
    summary = evaluator._batch_stages[0]
    assert (summary["successful_count"], summary["failed_count"], summary["missing_count"]) == (1, 1, 1)


def test_validator_checks_keyed_native_retrieval_context_budget(tmp_path):
    (tmp_path / "run_config.json").write_text(json.dumps({"execution": {"dry_run": True}}), encoding="utf-8")
    (tmp_path / "sample_result.json").write_text(json.dumps({
        "artifact_references": {},
        "evaluation_coverage": {"expected_query_count": 1, "executed_query_count": 1},
        "run_metadata": {
            "context_budget_tokens": 10,
            "llm_usage": {
                "total": {"total_tokens": 12},
                "memorize_phase": {"total_tokens": 2},
                "query_phase": {"total_tokens": 5},
                "judge_phase": {"total_tokens": 5},
            },
        },
    }), encoding="utf-8")
    retrieval_path = tmp_path / "native_unified_retrieval.json"
    retrieval_path.write_text(json.dumps({"records": {
        "request": {"rendered_context_tokens": 10},
    }}), encoding="utf-8")
    assert validate_native_unified_run(tmp_path)["executed_query_count"] == 1
    retrieval_path.write_text(json.dumps({"records": {
        "request": {"rendered_context_tokens": 11},
    }}), encoding="utf-8")
    with pytest.raises(ValueError, match="context budget"):
        validate_native_unified_run(tmp_path)
from benchmarks.locomo.native_unified.canonical import canonical_conversation
from benchmarks.locomo.native_unified.reader import normalize_answer, prepare_reader_messages
from benchmarks.locomo.dataset import LoCoMoSession


def test_shared_reader_is_category_blind_and_has_one_abstention_contract():
    content = prepare_reader_messages("When?", "[Evidence 1]\nDate: 2024-01-02")[0]["content"]
    assert "absolute date" in content
    assert "exactly No information available" in content
    assert "Short answer:" not in content
    assert "category" not in content.lower()


def test_answer_normalizer_removes_wrappers_only():
    assert normalize_answer('```text\n**"Paris"**\n```') == "Paris"
    assert normalize_answer("Short answer: Paris") == "Paris"
    assert normalize_answer("Paris, in spring") == "Paris, in spring"












def test_scored_artifact_without_reader_and_judge_is_rejected(tmp_path):
    (tmp_path / "sample_result.json").write_text(json.dumps({
        "artifact_references": {},
        "evaluation_coverage": {"expected_query_count": 1, "executed_query_count": 1},
        "run_metadata": {"context_budget_tokens": 8192, "backend_capability": {"native_unified_support": "supported"}},
    }), encoding="utf-8")
    (tmp_path / "native_unified_retrieval.json").write_text(json.dumps({"records": {
        "request": {"rendered_context_tokens": 5, "context_budget_tokens": 8192},
    }}), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks reader, query, or judge artifacts"):
        validate_native_unified_run(tmp_path)
