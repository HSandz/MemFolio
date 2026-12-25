"""Record-time regressions through the real LoCoMo MemFolio build boundary."""

import ast
import json
import re
from datetime import date
from types import SimpleNamespace

import pytest

from benchmarks.locomo.dataset import LoCoMoDataset
from benchmarks.locomo.native_unified import PROTOCOL_VERSION
from benchmarks.locomo.native_unified.backends import AdapterRetrievalBackend, MemFolioRetrievalBackend
from benchmarks.locomo.native_unified.canonical import canonical_conversation
from benchmarks.locomo.native_unified.evaluator import NativeUnifiedLoCoMoEvaluator, _stable_hash
from methods.memfolio.retrieval.engine import MemFolioRetriever
from methods.memfolio.temporal import TemporalQueryConstraint, episode_temporal_match
from methods.memfolio_agent import MemFolioAgent


RAW_DATES = ("1:56 pm on 8 May, 2023", "10:37 am on 27 June, 2023", "July 2023")
RECORD_TIMES = ("2023-05-08T13:56:00", "2023-06-27T10:37:00", None)


@pytest.fixture
def dataset(tmp_path):
    conversation = {"speaker_a": "Alice", "speaker_b": "Bob"}
    for index, (timestamp, city) in enumerate(zip(RAW_DATES, ("Boston", "Tokyo", "Madrid")), 1):
        conversation[f"session_{index}_date_time"] = timestamp
        conversation[f"session_{index}"] = [{
            "dia_id": f"D{index}:1", "speaker": "Alice", "text": f"I live in {city}.",
            "blip_caption": f"A photo of {city}.",
        }]
    (tmp_path / "locomo.json").write_text(json.dumps([
        {"sample_id": "sample", "conversation": conversation, "qa": []},
    ]), encoding="utf-8")
    result = LoCoMoDataset(tmp_path, {"data_file": "locomo.json"})
    result.load()
    return result


def _conversation(dataset):
    unit = next(dataset.get_evaluation_units())
    return canonical_conversation("sample", unit.sessions_to_inject, "Alice", "Bob")


class _Embedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, _text):
        return [1.0, 0.0]


class _MemoryLLM:
    def chat(self, messages, **_kwargs):
        if "Extract conversational memory" not in messages[0]["content"]:
            return SimpleNamespace(content=json.dumps({
                "operation": "NEW", "state_value_relation": "uncertain", "confidence": 1.0,
            }))
        prompt = messages[-1]["content"]
        ids = ast.literal_eval(re.search(r"Allowed source_turn_ids: (\[[^\n]*?\])", prompt)[1])
        city = next(city for city in ("Boston", "Tokyo", "Madrid") if city in prompt)
        return SimpleNamespace(content=json.dumps({
            "episode_summary": f"Alice lives in {city}.",
            "claims": [{
                "subject": "Alice", "predicate": "lives_in", "state_slot": "residence_location",
                "value": city, "persistence": "state", "source_turn_ids": ids,
            }],
        }))


def _agent(workers, compilation):
    llm = _MemoryLLM()
    return MemFolioAgent(
        llm_client=llm, memory_llm_client=llm, embedding_client=_Embedder(),
        memfolio_workers=workers, enable_state_compilation=compilation,
    )


def _assert_record_time_retrieval(agent):
    store = agent._store("sample")
    retriever = MemFolioRetriever(
        store, _Embedder(), retrieve_episodes=False, retrieve_turns=False,
    )
    selected, extra = retriever.retrieve("Where was Alice living as of 20 May, 2023?")
    assert [store.claims[item["id"]].value for item in selected] == ["Boston"]
    assert extra["temporal_future_state_filtered_count"] == 1
    episodes = list(store.episodes.values())
    constraint = TemporalQueryConstraint("exact_record_time", date(2023, 5, 8), intent="record_time")
    assert episode_temporal_match(episodes[0], constraint) is not None
    assert episode_temporal_match(episodes[1], constraint) is None
    assert episode_temporal_match(episodes[2], constraint) is None


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("compilation", [True, False])
def test_locomo_record_times_reach_memory_retrieval_and_snapshots(dataset, tmp_path, workers, compilation):
    conversation = _conversation(dataset)
    agent = _agent(workers, compilation)
    backend = MemFolioRetrievalBackend(agent, {})
    backend.build(conversation)
    state = agent.export_memory_state("sample")
    assert [item["recorded_at"] for item in state["episodes"]] == list(RECORD_TIMES)
    assert [item["recorded_at_raw"] for item in state["episodes"]] == list(RAW_DATES)
    assert [item["recorded_at"] for item in state["claims"]] == list(RECORD_TIMES)
    assert all(item["valid_from"] is None and item["valid_to"] is None for item in state["claims"])
    assert [item["turn_evidence"][0]["timestamp"] for item in state["episodes"]] == list(RECORD_TIMES)
    assert [item["turn_evidence"][0]["turn_id"] for item in state["episodes"]] == ["D1:1", "D2:1", "D3:1"]
    _assert_record_time_retrieval(agent)

    snapshot = tmp_path / "memory.json"
    backend.save_snapshot(snapshot)
    restored = _agent(workers, compilation)
    reader = MemFolioRetrievalBackend(restored, {})
    reader.bind_conversation(conversation)
    reader.load_snapshot(snapshot)
    restored_state = restored.export_memory_state("sample")
    for key in ("episodes", "claims", "state_operations"):
        assert restored_state[key] == state[key]
    _assert_record_time_retrieval(restored)


def test_record_time_projection_preserves_source_text_and_other_adapters(dataset):
    conversation = _conversation(dataset)
    turns = [turn for turn in conversation.turns if turn.session_id == "1"]
    projected = MemFolioRetrievalBackend(None, {})._structured_session(conversation, "1", turns)
    original = AdapterRetrievalBackend._structured_session(conversation, "1", turns)
    legacy = MemFolioRetrievalBackend(None, {}, normalize_time=False)
    assert legacy._structured_session(conversation, "1", turns) == original
    assert projected["date_time"] == original["date_time"] == RAW_DATES[0]
    assert original["timestamp"] == original["dialogues"][0]["timestamp"] == RAW_DATES[0]
    assert projected["timestamp"] == projected["dialogues"][0]["timestamp"] == RECORD_TIMES[0]
    assert projected["recorded_at_raw"] == projected["dialogues"][0]["recorded_at_raw"] == RAW_DATES[0]
    assert projected["dialogues"][0]["text"] == original["dialogues"][0]["text"]
    assert "A photo of Boston." in projected["dialogues"][0]["text"]

    class Adapter:
        def set_context_id(self, _context_id):
            pass

        def memorize(self, text, **kwargs):
            self.calls.append((text, kwargs))

    for backend_type, expected_times in (
        (AdapterRetrievalBackend, RAW_DATES), (MemFolioRetrievalBackend, RECORD_TIMES),
    ):
        adapter = Adapter()
        adapter.calls = []
        backend_type(adapter, {}).build(conversation)
        assert [kwargs["timestamp"] for _, kwargs in adapter.calls] == list(expected_times)
        assert [text.splitlines()[0] for text, _ in adapter.calls] == [f"DATE: {raw}" for raw in RAW_DATES]


def test_parallel_single_session_uses_normalized_record_time(dataset):
    conversation = _conversation(dataset)
    conversation = type(conversation)("sample", "Alice", "Bob", conversation.turns[:1])
    agent = _agent(3, True)
    MemFolioRetrievalBackend(agent, {}).build(conversation)
    episode = agent.export_memory_state("sample")["episodes"][0]
    assert episode["recorded_at"] == RECORD_TIMES[0]
    assert episode["recorded_at_raw"] == RAW_DATES[0]


def _identity_evaluator(method):
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator.method_config = SimpleNamespace(
        method_name=method, memorize_model=None, query_model=None, model={"name": "fake"},
    )
    evaluator._effective_build_params = lambda: {}
    evaluator._effective_embedding_params = lambda: {}
    return evaluator


@pytest.mark.parametrize("enabled", [True, False])
def test_timestamp_projection_controls_build_identity(dataset, enabled):
    evaluator = _identity_evaluator("memfolio")
    evaluator.method_config.raw_config = {"native_unified": {"record_time_normalization_enabled": enabled}}
    conversation = _conversation(dataset)
    legacy_identity = _stable_hash({
        "protocol": PROTOCOL_VERSION, "method": "event_state",
        "canonical_source": [{"context_id": "sample", "turns": [turn.__dict__ for turn in conversation.turns]}],
        "build_config": {}, "memorize_model": {"name": "fake"},
        "embedding": {}, "native_build_parameters": {},
    })
    current_identity = evaluator._build_identity(dataset)
    assert (current_identity != legacy_identity) == enabled


def test_old_memfolio_snapshot_is_rejected_before_loading(dataset, tmp_path):
    evaluator = _identity_evaluator("memfolio")
    evaluator._build_identity_value = evaluator._build_identity(dataset)
    evaluator._snapshot_manifest = tmp_path / "manifest.json"
    evaluator._snapshot_manifest.write_text(json.dumps({
        "schema_version": 2, "method": "memfolio", "build_identity": "old-raw-date-build",
    }), encoding="utf-8")
    backend = SimpleNamespace(load_snapshot=lambda _path: pytest.fail("incompatible snapshot was loaded"))
    with pytest.raises(ValueError, match="incompatible with current source/build configuration"):
        evaluator._load_snapshot(backend, next(dataset.get_evaluation_units()))
