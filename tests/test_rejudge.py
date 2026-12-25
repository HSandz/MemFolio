"""Offline tests for re-running MedMemoryBench LLM judges."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.medmemorybench import rejudge
from metrics import MetricResult
from src.config import APIConfig, ConfigLoader, MethodConfig
from utils.vertex_batch import BatchChatResponse, VertexBatchPending


class _FakeCalculator:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        type(self).last_kwargs = kwargs

    def get_metric_name(self, query_type):
        return "llm_judge" if query_type == "state_update" else "string_contain"

    def compute(self, **kwargs):
        self.calls.append(kwargs)
        metric_name = self.get_metric_name(kwargs["query_type"])
        details = {"metric": metric_name}
        if metric_name in {"llm_judge", "eem_judge", "llm_judge_mcd"}:
            details["judge_reason"] = "new judgement"
        return MetricResult(
            query_id=kwargs["query_id"],
            query_type=kwargs["query_type"],
            score=1.0,
            is_correct=True,
            model_output=kwargs["model_output"],
            expected_answer=kwargs["expected_answers"][0],
            question=kwargs["question"],
            details=details,
        )


class _FakeBatchCalculator(_FakeCalculator):
    def prepare_batch(self, **kwargs):
        return {
            "metric_name": "llm_judge",
            "prepared": {
                "query_id": kwargs["query_id"],
                "query_type": kwargs["query_type"],
                "model_output": kwargs["model_output"],
                "expected_answer": kwargs["expected_answers"][0],
                "question": kwargs["question"],
                "judge_payload": {
                    "prompt": f"Judge: {kwargs['model_output']}",
                    "max_tokens": 500,
                },
            },
        }

    def get_batch_judge_client(self, query_type):
        return SimpleNamespace(model="judge-model")

    def finalize_batch(self, prepared_metric, result_text):
        prepared = prepared_metric["prepared"]
        return MetricResult(
            query_id=prepared["query_id"],
            query_type=prepared["query_type"],
            score=1.0,
            is_correct=True,
            model_output=prepared["model_output"],
            expected_answer=prepared["expected_answer"],
            question=prepared["question"],
            details={"judge_reason": result_text, "metric": "llm_judge"},
        )


class _FakeBatchClient:
    calls = []

    @classmethod
    def from_gemini_client(cls, client, **kwargs):
        cls.calls.append(kwargs)
        return cls()

    def run_stage(self, stage, requests):
        return {
            request.request_id: BatchChatResponse(
                request_id=request.request_id,
                content="batch judgement",
            )
            for request in requests
        }


def _write_dataset(project_root):
    eval_dir = project_root / "data" / "test_medmemorybench" / "persona_1" / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "generated_dialogues.json").write_text(
        json.dumps({"sessions": []}), encoding="utf-8"
    )
    (eval_dir / "generated_queries.json").write_text(
        json.dumps({
            "queries": [
                {
                    "query_id": "same-id",
                    "question": "What changed?",
                    "query_type": "state_update",
                    "answers": [
                        {
                            "content": "The dose increased",
                            "is_correct": True,
                            "explanation": "The latest session increased it.",
                        }
                    ],
                    "metadata": {"source": "latest session"},
                },
                {
                    "query_id": "local-id",
                    "question": "What drug?",
                    "query_type": "entity_exact_match",
                    "answers": [{"content": "Drug A", "is_correct": True}],
                },
            ]
        }),
        encoding="utf-8",
    )
    config_dir = project_root / "configs" / "dataset_config"
    config_dir.mkdir(parents=True)
    (config_dir / "medmemorybench.yaml").write_text(
        """dataset_name: medmemorybench
language: en
data:
  root_dir: data/test_medmemorybench
evaluation:
  mode: independent
  inject_noise: false
query_types: []
""",
        encoding="utf-8",
    )


def _write_source(path):
    path.write_text(
        json.dumps({
            "method_name": "method",
            "model_name": "answer-model",
            "dataset_name": "medmemorybench",
            "summary": {"correct_count": 0},
            "queries": [
                {
                    "query_id": "same-id",
                    "query_type": "state_update",
                    "question": "What changed?",
                    "expected_answer": "The dose increased",
                    "model_output": "It was increased.",
                    "score": 0.0,
                    "is_correct": False,
                    "retrieved_memories": [{"text": "memory"}],
                    "retrieved_count": 1,
                    "query_time": 2.5,
                    "evaluation_details": {"judge_reason": "old judgement"},
                },
                {
                    "query_id": "local-id",
                    "query_type": "entity_exact_match",
                    "question": "What drug?",
                    "expected_answer": "Drug A",
                    "model_output": "Drug A",
                    "score": 1.0,
                    "is_correct": True,
                    "retrieved_memories": [],
                    "retrieved_count": 0,
                    "query_time": 1.0,
                    "evaluation_details": {"metric": "string_contain"},
                },
            ],
        }),
        encoding="utf-8",
    )


def test_rejudge_reuses_answers_and_writes_incremented_file(tmp_path, monkeypatch):
    _FakeCalculator.calls = []
    _write_dataset(tmp_path)
    source_path = tmp_path / "run_query_answer.json"
    _write_source(source_path)
    (tmp_path / "run_query_answer_rejudge_1.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(rejudge, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rejudge, "MetricsCalculator", _FakeCalculator)
    monkeypatch.setattr(
        rejudge,
        "get_api_config",
        lambda: SimpleNamespace(
            judge_model="new-judge",
            judge_api_key="key",
            judge_base_url="",
            get_judge_provider=lambda: "openai",
            get_judge_model=lambda: "new-judge",
        ),
    )

    output_path, output_data = rejudge.rejudge_medmemorybench(
        source_path,
        config_loader=ConfigLoader(project_root=tmp_path),
        verbose=False,
    )

    assert output_path.name == "run_query_answer_rejudge_2.json"
    assert output_data["queries"][0]["model_output"] == "It was increased."
    assert output_data["queries"][0]["evaluation_details"]["judge_reason"] == "new judgement"
    assert output_data["queries"][1]["evaluation_details"] == {"metric": "string_contain"}
    assert output_data["summary"]["paper_avg"] is None
    assert output_data["rejudge"]["rejudged_queries"] == 1
    assert output_data["rejudge"]["recomputed_local_metric_queries"] == 1
    assert "preserved_local_metric_queries" not in output_data["rejudge"]
    assert output_data["by_context"]["1"]["correct"] == 2
    assert _FakeCalculator.calls[0]["answers_data"][0]["explanation"].startswith("The latest")
    assert _FakeCalculator.calls[0]["metadata"] == {"source": "latest session"}
    assert _FakeCalculator.last_kwargs["judge_config"].name == "new-judge"
    assert output_data["rejudge"]["judge_override"] is False
    assert output_data["rejudge"]["source_judge_configuration"] is None


def test_rejudge_recomputes_current_eem_mq_and_publishes_paper_avg(tmp_path, monkeypatch):
    from benchmarks.medmemorybench.evaluator import MEDMEMORYBENCH_PAPER_QUERY_TYPES

    eval_dir = tmp_path / "data" / "test_medmemorybench" / "persona_1" / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "generated_dialogues.json").write_text(json.dumps({"sessions": []}), encoding="utf-8")
    query_rows = [
        {"query_id": "eem-good", "question": "Which medication?", "query_type": "entity_exact_match", "answers": [{"content": "Drug A", "is_correct": True}]},
        {"query_id": "eem-old-judge", "question": "Which medication?", "query_type": "entity_exact_match", "answers": [{"content": "Drug A", "is_correct": True}]},
        {"query_id": "mq-old-fix", "question": "Choose options.", "query_type": "multiple_choice", "answers": [{"content": "B. one", "is_correct": True}, {"content": "D. two", "is_correct": True}]},
    ]
    for query_type in MEDMEMORYBENCH_PAPER_QUERY_TYPES[1:]:
        if query_type != "multiple_choice":
            query_rows.append({"query_id": query_type, "question": "Answer?", "query_type": query_type, "answers": [{"content": "yes", "is_correct": True}]})
    (eval_dir / "generated_queries.json").write_text(json.dumps({"queries": query_rows}), encoding="utf-8")
    config_dir = tmp_path / "configs" / "dataset_config"
    config_dir.mkdir(parents=True)
    config_lines = [
        "dataset_name: medmemorybench", "language: en", "data:",
        "  root_dir: data/test_medmemorybench", "evaluation:",
        "  mode: independent", "  inject_noise: false", "query_types:",
    ]
    for query_type in MEDMEMORYBENCH_PAPER_QUERY_TYPES:
        metric = "option_match" if query_type == "multiple_choice" else "string_contain"
        config_lines.extend([f"  - name: {query_type}", f"    metric: {metric}"])
    (config_dir / "medmemorybench.yaml").write_text("\n".join(config_lines), encoding="utf-8")

    queries = []
    for row in query_rows:
        output = {"eem-good": "Drug A", "eem-old-judge": "Unrelated", "mq-old-fix": "B"}.get(row["query_id"], "yes")
        queries.append({
            "context_id": 1, "query_id": row["query_id"], "query_type": row["query_type"],
            "question": row["question"], "expected_answer": "old saved answer", "model_output": output,
            "score": 0.5 if row["query_id"] == "mq-old-fix" else 1.0, "is_correct": True,
            "retrieved_memories": [], "retrieved_count": 0, "query_time": 0.0,
            "evaluation_details": {"metric": "eem_judge" if row["query_type"] == "entity_exact_match" else "mq_fix"},
        })
    source_path = tmp_path / "run_query_answer.json"
    source_path.write_text(json.dumps({"dataset_name": "medmemorybench", "queries": queries}), encoding="utf-8")

    monkeypatch.setattr(rejudge, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rejudge, "get_api_config", lambda: APIConfig(judge_provider="openai", judge_model="unused"))
    _, output = rejudge.rejudge_medmemorybench(source_path, config_loader=ConfigLoader(project_root=tmp_path), verbose=False)

    by_id = {item["query_id"]: item for item in output["queries"]}
    assert by_id["eem-old-judge"]["score"] == 0
    assert by_id["eem-old-judge"]["is_correct"] is False
    assert by_id["eem-old-judge"]["evaluation_details"]["metric"] == "string_contain"
    assert by_id["mq-old-fix"]["score"] == 0
    assert by_id["mq-old-fix"]["is_correct"] is False
    assert by_id["mq-old-fix"]["evaluation_details"]["metric"] == "option_match"
    summary = output["summary"]
    assert summary["paper_avg"] == pytest.approx(sum(summary["by_type"][query_type]["accuracy"] for query_type in MEDMEMORYBENCH_PAPER_QUERY_TYPES) / 6)
    assert summary["overall_accuracy"] != summary["paper_avg"]


def test_rejudge_prefers_source_effective_judge_over_conflicting_environment(tmp_path, monkeypatch):
    _write_dataset(tmp_path)
    source_path = tmp_path / "run_query_answer.json"
    _write_source(source_path)
    (tmp_path / "run_config.json").write_text(json.dumps({"judge_configuration": {
        "provider": "openrouter", "model": "openai/gpt-5.1",
        "temperature": 0.0, "max_completion_tokens": 500,
        "mcd_max_completion_tokens": 2000, "client_max_completion_tokens": 10000,
        "reasoning_effort": "low", "service_tier": "flex",
        "openrouter": {"provider": {"only": ["openai"], "allow_fallbacks": False}},
    }}), encoding="utf-8")
    monkeypatch.setattr(rejudge, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rejudge, "MetricsCalculator", _FakeCalculator)
    monkeypatch.setattr(rejudge, "get_api_config", lambda: APIConfig(
        judge_provider="vertex", judge_model="gemini-old", judge_temperature=0.7,
        judge_reasoning_effort="high", openrouter_api_key="test-key"))
    _, output = rejudge.rejudge_medmemorybench(
        source_path, config_loader=ConfigLoader(project_root=tmp_path), verbose=False)
    judge = _FakeCalculator.last_kwargs["judge_config"]
    assert (judge.provider, judge.name, judge.service_tier, judge.temperature) == (
        "openrouter", "openai/gpt-5.1", "flex", 0.0)
    assert judge.openrouter_provider == {"only": ["openai"], "allow_fallbacks": False}
    assert output["rejudge"]["judge_configuration"]["service_tier"] == "flex"
    assert "test-key" not in json.dumps(output["rejudge"]["judge_configuration"])
    assert output["rejudge"]["judge_override"] is False
    assert output["rejudge"]["source_judge_configuration"]["model"] == "openai/gpt-5.1"


def _judge_override(name="judge-B", provider="openai"):
    # None of these non-judge settings may affect source answers or dataset.
    return MethodConfig.from_dict({
        "method_name": "unrelated_method", "method_type": "rag",
        "query_model": {"provider": "vertex", "name": "different-answer-model"},
        "judge_model": {"provider": provider, "name": name, "temperature": 0.0},
        "retrieval_config": {"top_k": 999},
        "embedding": {"model": "different-embedding"},
        "build_config": {"different_build": True},
        "dataset_overrides": {"data": {"root_dir": "must-not-be-loaded"}},
    })


@pytest.mark.parametrize("persisted", [False, True])
def test_rejudge_explicit_override_uses_only_judge_and_preserves_source(tmp_path, monkeypatch, persisted):
    _write_dataset(tmp_path)
    source_path = tmp_path / "run_query_answer.json"
    _write_source(source_path)
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    source_judge = None
    if persisted:
        source_judge = {"provider": "openai", "model": "judge-A",
                        "max_completion_tokens": 500, "temperature": 0.0}
        (tmp_path / "run_config.json").write_text(json.dumps({"judge_configuration": source_judge}))
    judges_called = []

    class OverrideCalculator(_FakeCalculator):
        def compute(self, **kwargs):
            if self.get_metric_name(kwargs["query_type"]) in rejudge.LLM_JUDGE_METRICS:
                judges_called.append(self.kwargs["judge_config"].name)
            return super().compute(**kwargs)

    monkeypatch.setattr(rejudge, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rejudge, "MetricsCalculator", OverrideCalculator)
    monkeypatch.setattr(rejudge, "get_api_config", lambda: APIConfig(judge_model="env-judge"))
    _, output = rejudge.rejudge_medmemorybench(
        source_path, config_loader=ConfigLoader(project_root=tmp_path), verbose=False,
        judge_method_config=_judge_override(),
    )
    assert judges_called == ["judge-B"]
    assert source_path.read_bytes() == source_bytes
    for key in ("method_name", "model_name", "dataset_name"):
        assert output[key] == source[key]
    for old, new in zip(source["queries"], output["queries"]):
        for key in ("query_id", "query_type", "question", "expected_answer", "model_output",
                    "retrieved_memories", "retrieved_count", "query_time"):
            assert new[key] == old[key]
    assert output["rejudge"]["judge_configuration"]["model"] == "judge-B"
    assert output["rejudge"]["source_judge_configuration"] == source_judge
    assert output["rejudge"]["judge_override"] is True


def test_rejudge_cli_method_means_only_judge_override(monkeypatch):
    import main
    from unittest.mock import Mock

    override = _judge_override()
    loader = Mock()
    loader.load_method_config.return_value = override
    run_rejudge = Mock(return_value=(Path("result_rejudge_1.json"), {"summary": {}}))
    monkeypatch.setattr(main, "ConfigLoader", lambda: loader)
    monkeypatch.setattr(main, "rejudge_medmemorybench", run_rejudge)
    monkeypatch.setattr(main.sys, "argv", ["main.py", "--rejudge", "source.json", "-m", "judge_b",
                                          "-d", "medmemorybench"])
    assert main.main() == 0
    loader.load_method_config.assert_called_once_with("judge_b")
    loader.load_dataset_config.assert_not_called()
    kwargs = run_rejudge.call_args.kwargs
    assert kwargs["judge_method_config"] is override
    assert kwargs["dataset_name"] == "medmemorybench"


def test_rejudge_cli_rejects_refresh_judge(monkeypatch, capsys):
    import main

    monkeypatch.setattr(main.sys, "argv", ["main.py", "--rejudge", "source.json", "-m", "judge_b",
                                          "--resume", "--refresh-judge"])
    with pytest.raises(SystemExit):
        main.parse_args()
    assert "--refresh-judge requires a scored MedMemoryBench evaluation" in capsys.readouterr().err


def test_rejudge_batch_flag_cannot_override_persisted_judge_disable(tmp_path, monkeypatch):
    _write_dataset(tmp_path)
    source_path = tmp_path / "run_query_answer.json"
    _write_source(source_path)
    (tmp_path / "run_config.json").write_text(json.dumps({"judge_configuration": {
        "provider": "openai", "model": "gpt-5.1", "batch": False,
        "temperature": 0.0, "max_completion_tokens": 500,
        "mcd_max_completion_tokens": 2000, "client_max_completion_tokens": 10000,
    }}), encoding="utf-8")
    monkeypatch.setattr(rejudge, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rejudge, "MetricsCalculator", _FakeCalculator)
    monkeypatch.setattr(rejudge, "get_api_config", lambda: APIConfig(
        judge_provider="openai", judge_model="gpt-5.1"))
    monkeypatch.setattr(rejudge, "create_batch_client", lambda *args, **kwargs: (
        pytest.fail("disabled judge must stay realtime")
    ))
    _, output = rejudge.rejudge_medmemorybench(
        source_path, config_loader=ConfigLoader(project_root=tmp_path),
        verbose=False, batch_api=True,
    )
    assert output["rejudge"]["batch_api"] is False
    assert output["rejudge"]["judge_configuration"]["batch"] is False


def test_rejudge_batch_resume_rejects_changed_effective_tier(tmp_path):
    source = tmp_path / "run_query_answer.json"
    state_path = tmp_path / "pending.json"
    state_path.write_text(json.dumps({
        "version": rejudge.BATCH_STATE_VERSION,
        "source_path": str(source), "source_hash": "source-hash",
        "judge_provider": "openrouter", "judge_model": "openai/gpt-5.1",
        "judge_temperature": 0.0, "judge_max_tokens": 500,
        "judge_mcd_max_tokens": 2000,
        "judge_configuration": {"service_tier": "default"},
    }))
    with pytest.raises(ValueError, match="does not match"):
        rejudge._load_batch_state(
            state_path, source_path=source, source_hash="source-hash",
            judge_provider="openrouter", judge_model="openai/gpt-5.1",
            judge_temperature=0.0, judge_max_tokens=500, judge_mcd_max_tokens=2000,
            judge_configuration={"service_tier": "flex"}, require_judge_configuration=True,
        )


def test_legacy_rejudge_state_without_batch_defaults_to_true(tmp_path):
    source = tmp_path / "run_query_answer.json"
    state_path = tmp_path / "pending.json"
    state_path.write_text(json.dumps({
        "version": rejudge.BATCH_STATE_VERSION,
        "source_path": str(source), "source_hash": "source-hash",
        "judge_provider": "openai", "judge_model": "gpt-5.1",
        "judge_temperature": 0.0, "judge_max_tokens": 500,
        "judge_mcd_max_tokens": 2000,
        "judge_configuration": {"service_tier": None},
    }))
    state = rejudge._load_batch_state(
        state_path, source_path=source, source_hash="source-hash",
        judge_provider="openai", judge_model="gpt-5.1",
        judge_temperature=0.0, judge_max_tokens=500,
        judge_mcd_max_tokens=2000,
        judge_configuration={"service_tier": None, "batch": True},
        require_judge_configuration=True,
    )
    assert "batch" not in state["judge_configuration"]


def test_batch_rejudge_uses_vertex_batch_and_preserves_query_order(tmp_path, monkeypatch):
    _write_dataset(tmp_path)
    source_path = tmp_path / "run_query_answer.json"
    _write_source(source_path)
    _FakeBatchClient.calls = []

    monkeypatch.setattr(rejudge, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rejudge, "MetricsCalculator", _FakeBatchCalculator)
    monkeypatch.setattr(rejudge, "VertexBatchClient", _FakeBatchClient)
    monkeypatch.setattr(
        rejudge,
        "get_api_config",
        lambda: SimpleNamespace(
            judge_model="judge-model",
            judge_api_key="",
            judge_base_url="",
            get_judge_provider=lambda: "vertex",
            get_judge_model=lambda: "judge-model",
        ),
    )

    output_path, output_data = rejudge.rejudge_medmemorybench(
        source_path,
        config_loader=ConfigLoader(project_root=tmp_path),
        verbose=False,
        batch_api=True,
        batch_gcs_uri="gs://private-bucket/rejudge",
        batch_wait=True,
    )

    assert output_path.name == "run_query_answer_rejudge_1.json"
    assert [query["query_id"] for query in output_data["queries"]] == ["same-id", "local-id"]
    assert output_data["queries"][0]["evaluation_details"]["judge_reason"] == "batch judgement"
    assert output_data["queries"][1]["evaluation_details"] == {"metric": "string_contain"}
    assert output_data["rejudge"]["batch_api"] is True
    assert output_data["rejudge"]["batch_requests"] == 1
    assert _FakeBatchClient.calls[0]["wait"] is True
    assert not rejudge._batch_state_path(source_path.resolve()).exists()


@pytest.mark.parametrize("override", [False, True])
def test_batch_rejudge_resume_reuses_state_and_manifest_scope(tmp_path, monkeypatch, override):
    _write_dataset(tmp_path)
    source_path = tmp_path / "run_query_answer.json"
    _write_source(source_path)
    calls = []

    class PendingBatchClient(_FakeBatchClient):
        @classmethod
        def from_gemini_client(cls, client, **kwargs):
            calls.append(kwargs)
            return cls()

        def run_stage(self, stage, requests):
            if len(calls) == 1:
                raise VertexBatchPending(stage, "jobs/one", calls[-1]["manifest_path"])
            return super().run_stage(stage, requests)

    monkeypatch.setattr(rejudge, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rejudge, "MetricsCalculator", _FakeBatchCalculator)
    monkeypatch.setattr(rejudge, "VertexBatchClient", PendingBatchClient)
    monkeypatch.setattr(
        rejudge,
        "get_api_config",
        lambda: SimpleNamespace(
            judge_model="judge-model",
            judge_api_key="",
            judge_base_url="",
            get_judge_provider=lambda: "vertex",
            get_judge_model=lambda: "judge-model",
        ),
    )
    judge_method = _judge_override("judge-B", "vertex") if override else None

    with pytest.raises(VertexBatchPending):
        rejudge.rejudge_medmemorybench(
            source_path,
            config_loader=ConfigLoader(project_root=tmp_path),
            verbose=False,
            batch_api=True,
            batch_gcs_uri="gs://private-bucket/rejudge",
            judge_method_config=judge_method,
        )

    state_path = rejudge._batch_state_path(source_path.resolve())
    state = json.loads(state_path.read_text())
    if override:
        state_bytes = state_path.read_bytes()
        with pytest.raises(ValueError, match="current judge configuration"):
            rejudge.rejudge_medmemorybench(
                source_path, config_loader=ConfigLoader(project_root=tmp_path), verbose=False,
                batch_api=True, batch_gcs_uri="gs://private-bucket/rejudge", resume=True,
                judge_method_config=_judge_override("judge-C", "vertex"),
            )
        assert state_path.read_bytes() == state_bytes
        assert len(calls) == 1  # No old-judge verdict was consumed.
    output_path, _ = rejudge.rejudge_medmemorybench(
        source_path,
        config_loader=ConfigLoader(project_root=tmp_path),
        verbose=False,
        batch_api=True,
        batch_gcs_uri="gs://private-bucket/rejudge",
        batch_wait=True,
        resume=True,
        judge_method_config=judge_method,
    )

    assert output_path == Path(state["output_path"])
    assert calls[0]["manifest_path"] == calls[1]["manifest_path"]
    assert not state_path.exists()


def test_rejudge_rejects_non_query_answer_file(tmp_path):
    source_path = tmp_path / "result.json"
    source_path.write_text(json.dumps({"dataset_name": "medmemorybench"}), encoding="utf-8")

    try:
        rejudge.rejudge_medmemorybench(source_path, verbose=False)
    except ValueError as exc:
        assert "queries list" in str(exc)
    else:
        raise AssertionError("Expected invalid rejudge input to fail")


def test_rejudge_hydrates_compact_batch_and_sidecar_retrieval(tmp_path):
    source_path = tmp_path / "run_query_answer.json"
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    manifest_path = batch_dir / "answers.json"
    manifest_path.write_text(json.dumps({
        "jobs": {
            "query-final": {
                "requests": [{
                    "request_id": "batch-request",
                    "metadata": {
                        "prepared_query": {
                            "retrieved_memories": [{"memory_id": "batch-memory"}],
                        }
                    },
                }]
            }
        }
    }), encoding="utf-8")
    records_path = tmp_path / "run_retrieval_records.json"
    records_path.write_text(json.dumps({
        "records": [{
            "query_id": "realtime-query",
            "retrieved_memories": [{"memory_id": "realtime-memory"}],
        }]
    }), encoding="utf-8")
    source_data = {
        "format": "medmemorybench.query_answers",
        "version": 2,
        "retrieval_records_path": records_path.name,
    }
    queries = [
        {
            "query_id": "batch-query",
            "retrieval_reference": {
                "source": "answer_batch_manifest",
                "manifest_path": "batch/answers.json",
                "request_id": "batch-request",
            },
        },
        {
            "query_id": "realtime-query",
            "retrieval_reference": {
                "source": "retrieval_records",
                "record_id": "realtime-query",
            },
        },
    ]

    rejudge._hydrate_retrieved_memories(source_path, source_data, queries)

    assert queries[0]["retrieved_memories"] == [{"memory_id": "batch-memory"}]
    assert queries[1]["retrieved_memories"] == [{"memory_id": "realtime-memory"}]


def test_rejudge_output_number_uses_original_stem(tmp_path):
    first_rejudge = tmp_path / "run_query_answer_rejudge_1.json"
    first_rejudge.write_text("{}", encoding="utf-8")

    output_path, run_number = rejudge._next_output_path(first_rejudge)

    assert output_path.name == "run_query_answer_rejudge_2.json"
    assert run_number == 2
