from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import main as cli
import src.evaluator as evaluator_module
from src.config import DatasetConfig, EmbeddingConfig, MethodConfig, ModelConfig, dataset_config_from_snapshot, method_config_from_snapshot
from src.evaluator import DATASET_EVALUATOR_REGISTRY, Evaluator, create_evaluator
from src.result import EvaluationReport, ResultCollector
from benchmarks.medmemorybench.checkpoint import (
    compute_memory_query_compatibility_hash,
    compute_config_hash,
    derive_legacy_build_config_hash,
    is_supported_memory_manifest,
    is_manifest_query_compatible,
    is_manifest_build_compatible,
)
from utils.vertex_batch import VertexBatchPending


def _configs(model_name: str = "test-model", temperature: float = 1.0):
    method = MethodConfig(
        method_name="memfolio",
        method_type="agentic_memory",
        model=ModelConfig(
            provider="openai",
            name=model_name,
            temperature=temperature,
            api_key="do-not-write-this-secret",
        ),
        raw_config={
            "method_name": "memfolio",
            "model": {
                "provider": "openai",
                "name": model_name,
                "temperature": temperature,
                "api_key": "do-not-write-this-secret",
            },
        },
    )
    dataset = DatasetConfig(
        dataset_name="run-layout-test",
        raw_config={"dataset_name": "run-layout-test"},
    )
    return method, dataset


def _fake_evaluate(**kwargs):
    report = EvaluationReport(
        method_name=kwargs["method_config"].method_name,
        model_name=kwargs["method_config"].model.name,
        dataset_name=kwargs["dataset_config"].dataset_name,
        start_time="2026-01-01T00:00:00",
        end_time="2026-01-01T00:00:01",
        duration_seconds=1.0,
        summary={"total": 0, "correct": 0, "overall_accuracy": 0.0},
        detailed_results=[],
        config={
            "method_config": kwargs["method_config"].raw_config,
            "dataset_config": kwargs["dataset_config"].raw_config,
        },
        metadata={"api_failures": []},
    )
    ResultCollector().save_reports(
        report,
        kwargs["output_dir"],
        [],
        use_method_subdir=not kwargs["run_scoped_output"],
    )
    return report


def _evaluator(
    tmp_path: Path,
    *,
    resume: bool = False,
    model_name: str = "test-model",
    temperature: float = 1.0,
    config_inference=None,
    execution_stage: str = "all",
    memory_run: str | None = None,
    memory_source_run_dir: Path | None = None,
):
    method, dataset = _configs(model_name, temperature)
    return Evaluator(
        method_config=method,
        dataset_config=dataset,
        output_dir=tmp_path,
        resume=resume,
        execution_stage=execution_stage,
        memory_run=memory_run,
        memory_source_run_dir=memory_source_run_dir,
        method_config_name="persona_1/memfolio",
        dataset_config_name="run-layout-test",
        method_config_path=tmp_path / "configs" / "method.yaml",
        dataset_config_path=tmp_path / "configs" / "dataset.yaml",
        config_inference=config_inference,
    )


def _write_memory_run(
    output_root: Path,
    run_id: str,
    *,
    experiment: str = "memfolio_test-model",
    status: str = "complete",
    method_config_name: str = "persona_1/memfolio",
    dataset_config_name: str = "medmemorybench",
    stored_method_name: str = "memfolio",
    manifest_method_name: str = "memfolio",
    stored_model_name: str = "test-model",
    manifest_model_name: str = "test-model",
    config_hash: str = "test-config-hash",
    write_run_config: bool = True,
    manifest_updates=None,
) -> Path:
    run_dir = output_root / experiment / run_id
    memory_dir = run_dir / "memory"
    memory_dir.mkdir(parents=True)
    manifest = {
        "format": "medmemorybench.memory_manifest",
        "version": 1,
        "status": status,
        "method_name": manifest_method_name,
        "model_name": manifest_model_name,
        "config_hash": config_hash,
    }
    if manifest_updates:
        manifest.update(manifest_updates)
    (memory_dir / "manifest.json").write_text(json.dumps(manifest))
    if write_run_config:
        (run_dir / "run_config.json").write_text(json.dumps({
            "format": "medmemorybench.run_config",
            "version": 1,
        "method_config_name": method_config_name,
        "dataset_config_name": dataset_config_name,
        "method_config": {
            "method_name": stored_method_name,
            "method_type": "agentic_memory",
            "model": {"provider": "openai", "name": stored_model_name},
            "agent_params": {},
            "raw_config": {
                "method_name": stored_method_name,
                "method_type": "agentic_memory",
                "model": {"provider": "openai", "name": stored_model_name},
            },
        },
        "dataset_config": {
            "dataset_name": dataset_config_name,
            "language": "en",
            "data_root_dir": "data",
            "data_files": {},
            "evaluation_mode": "independent",
            "persona_ids": [1],
            "max_personas": None,
            "max_sessions_per_persona": 1,
            "evaluation_interval": 10,
            "inject_noise": False,
            "query_types": [],
            "save_intermediate": True,
            "save_retrieved_context": True,
            "raw_config": {"dataset_name": dataset_config_name},
        },
    }))
    return run_dir


def test_imported_memory_provenance_uses_source_run_not_current_checkout(tmp_path: Path):
    source = _write_memory_run(tmp_path, "source-run", manifest_updates={
        "build_config_hash": "source-build-hash",
    })
    config = json.loads((source / "run_config.json").read_text())
    config["run_id"] = "source-run"
    config["source_revision"] = {
        "commit_sha": "source-commit", "branch": "source-branch", "dirty": True,
        "git_tracked_diff_sha256": "source-diff",
    }
    config["method_config"]["effective_agent"] = {"constructor_params": {
        "memfolio_semantic_version": "2.9", "embedding_model": "source-embedding",
    }}
    (source / "run_config.json").write_text(json.dumps(config))
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.memory_source_run_dir = source

    provenance = evaluator._memory_source_provenance()

    assert provenance["source_commit_sha"] == "source-commit"
    assert provenance["source_branch"] == "source-branch"
    assert provenance["memory_configuration_hash"] == "source-build-hash"
    assert provenance["embedding_model_identity"] == "source-embedding"
    assert provenance["memory_artifact_sha256"]
    assert provenance["canonical"] is True


def test_legacy_manifest_derives_build_hash_from_stored_run_config(tmp_path: Path):
    run_dir = _write_memory_run(
        tmp_path,
        "20260813_143538",
        config_hash="legacy-full-config-hash",
    )
    manifest_path = run_dir / "memory" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    run_config = json.loads((run_dir / "run_config.json").read_text())
    method = method_config_from_snapshot(run_config["method_config"])
    dataset = dataset_config_from_snapshot(run_config["dataset_config"])
    expected_hash = compute_config_hash(method, dataset)

    assert derive_legacy_build_config_hash(manifest, manifest_path) == expected_hash
    assert is_manifest_build_compatible(manifest, expected_hash, manifest_path)

    manifest["build_config_hash"] = "explicit-but-wrong"
    assert not is_manifest_build_compatible(manifest, expected_hash, manifest_path)


def test_query_compatibility_preserves_build_semantics_and_ignores_query_knobs():
    method, dataset = _configs(model_name="query-model")
    method.retrieval_config = {"evidence_count": 10}
    method.build_config = {"enable_state_compilation": True}
    baseline = compute_memory_query_compatibility_hash(method, dataset)
    method.model.name = "different-query-model"
    assert compute_memory_query_compatibility_hash(method, dataset) == baseline
    method.retrieval_config["evidence_count"] = 20
    assert compute_memory_query_compatibility_hash(method, dataset) == baseline
    method.build_config["enable_state_compilation"] = False
    assert compute_memory_query_compatibility_hash(method, dataset) != baseline


def test_query_compatibility_reconstructs_legacy_run_config(tmp_path: Path):
    source = _write_memory_run(
        tmp_path,
        "20260813_143539",
        manifest_updates={
            "retrieval_config_hash": "legacy-query-hash",
        },
    )
    manifest_path = source / "memory" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    run_config = json.loads((source / "run_config.json").read_text())
    stored_method = method_config_from_snapshot(run_config["method_config"])
    stored_dataset = dataset_config_from_snapshot(run_config["dataset_config"])

    assert is_manifest_query_compatible(
        manifest, stored_method, stored_dataset, manifest_path
    )


def test_query_reindex_compatibility_ignores_only_embedding_identity(tmp_path: Path):
    source = _write_memory_run(
        tmp_path,
        "20260813_143540",
        manifest_updates={"retrieval_config_hash": "query-hash"},
    )
    manifest_path = source / "memory" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    run_config_path = source / "run_config.json"
    run_config = json.loads(run_config_path.read_text())
    run_config["method_config"]["embedding"] = {
        "provider": "local",
        "model": "old-embedding",
        "model_path": None,
        "dim": 3,
        "api_key": None,
        "base_url": None,
    }
    run_config_path.write_text(json.dumps(run_config))

    stored_method = method_config_from_snapshot(run_config["method_config"])
    stored_dataset = dataset_config_from_snapshot(run_config["dataset_config"])
    query_method = method_config_from_snapshot(run_config["method_config"])
    query_method.embedding = EmbeddingConfig(
        provider="local",
        model="new-embedding",
        dim=2,
    )

    assert not is_manifest_query_compatible(
        manifest, query_method, stored_dataset, manifest_path
    )
    assert is_manifest_query_compatible(
        manifest,
        query_method,
        stored_dataset,
        manifest_path,
        allow_embedding_reindex=True,
    )

    incompatible_dataset = dataset_config_from_snapshot(run_config["dataset_config"])
    incompatible_dataset.language = "zh"
    assert not is_manifest_query_compatible(
        manifest,
        query_method,
        incompatible_dataset,
        manifest_path,
        allow_embedding_reindex=True,
    )


def test_query_resume_identity_ignores_build_knobs_in_query_layer(tmp_path: Path):
    evaluator = _evaluator(tmp_path, execution_stage="query")
    first = evaluator._resume_identity()
    evaluator.method_config.build_config["enable_state_compilation"] = False
    assert evaluator._resume_identity() == first

    evaluator.method_config.model.name = "new-query-model"
    assert evaluator._resume_identity() != first


def test_locomo_resume_identity_ignores_method_reader_judge_cache_policy(tmp_path: Path):
    def configured(local_cache):
        evaluator = _evaluator(tmp_path)
        evaluator.dataset_config_name = "locomo"
        evaluator.dataset_config.dataset_name = "locomo"
        evaluator.dataset_config.raw_config = {
            "dataset_name": "locomo",
            "evaluation": {"locomo_protocol": "official_shared_reader"},
        }
        evaluator.method_config.model.local_cache = local_cache
        evaluator.method_config.model.batch = local_cache
        evaluator.method_config.raw_config["model"]["local_cache"] = local_cache
        evaluator.method_config.raw_config["model"]["batch"] = local_cache
        evaluator.resolved_judge_model.local_cache = local_cache
        evaluator.resolved_judge_model.batch = local_cache
        return evaluator

    disabled = configured(False)
    enabled = configured(True)
    assert disabled._identity_hash(disabled._resume_identity()) == enabled._identity_hash(enabled._resume_identity())

    disabled_snapshot = disabled._run_config_payload("running")
    enabled_snapshot = enabled._run_config_payload("running")
    assert disabled_snapshot["native_unified"]["reader"]["local_cache"] is False
    assert disabled_snapshot["native_unified"]["effective_judge_configuration"]["local_cache"] is False
    assert enabled_snapshot["native_unified"]["reader"]["local_cache"] is True
    assert enabled_snapshot["native_unified"]["effective_judge_configuration"]["local_cache"] is True


def test_full_run_keeps_config_log_and_reports_in_one_timestamp_directory(
    tmp_path: Path,
    monkeypatch,
):
    monkeypatch.setitem(DATASET_EVALUATOR_REGISTRY, "run-layout-test", _fake_evaluate)
    evaluator = _evaluator(tmp_path)

    evaluator.run()

    assert evaluator.output_dir.parent == tmp_path / "memfolio_test-model"
    assert evaluator.output_dir.name[:8].isdigit()
    assert (evaluator.output_dir / "evaluation.log").exists()
    config_path = evaluator.output_dir / "run_config.json"
    assert config_path.exists()
    config = json.loads(config_path.read_text())
    assert config["status"] == "complete"
    assert config["execution"]["stage"] == "all"
    assert config["method_config"]["model"]["api_key"] == "<redacted>"
    assert config["method_config"]["raw_config"]["model"]["api_key"] == "<redacted>"
    assert config["config_sources"]["method"].endswith("configs/method.yaml")
    report_names = {path.name for path in evaluator.output_dir.glob("*.json")}
    assert any(name.endswith("_result.json") for name in report_names)
    assert any(name.endswith("_memory_build.json") for name in report_names)
    assert any(name.endswith("_query_answer.json") for name in report_names)
    assert not (evaluator.output_dir / "memfolio_test-model").exists()




def test_run_config_keeps_audit_configuration_without_report_copies(tmp_path: Path):
    evaluator = _evaluator(tmp_path)
    evaluator._write_run_config(
        status="complete",
        summary={"overall_accuracy": 1.0},
        score_summary={"overall_accuracy": 1.0},
        api_config={"openai_api_key": "<redacted>"},
        command=["python", "main.py"],
        output_dir="duplicate-path",
    )

    config = json.loads((evaluator.output_dir / "run_config.json").read_text())

    assert config["version"] == 2
    assert config["source_revision"].keys() == {
        "commit_sha", "dirty", "branch", "git_dirty_paths",
        "git_untracked_paths", "git_tracked_diff_sha256", "git_untracked_sha256",
    }
    tracked_diff_hash = config["source_revision"]["git_tracked_diff_sha256"]
    assert tracked_diff_hash is None or len(tracked_diff_hash) == 64
    assert "provider" in config["judge_configuration"]
    assert "summary" not in config
    assert "score_summary" not in config
    assert "api_config" not in config
    assert "command" not in config
    assert "output_dir" not in config


def test_git_provenance_separates_tracked_and_untracked_paths(monkeypatch):
    responses = {
        ("diff", "--no-ext-diff", "--binary", "HEAD"): "tracked diff\n",
        ("diff", "--name-only", "HEAD"): "methods/memfolio_agent.py\n",
        ("ls-files", "--others", "--exclude-standard"): "notes.txt\n",
        ("rev-parse", "HEAD"): "commit\n",
        ("branch", "--show-current"): "san\n",
    }

    def fake_run(command, **kwargs):
        return SimpleNamespace(stdout=responses[tuple(command[1:])])

    monkeypatch.setattr(evaluator_module.subprocess, "run", fake_run)
    metadata = Evaluator._git_metadata()
    assert metadata["git_dirty"] is True
    assert metadata["git_dirty_paths"] == ["methods/memfolio_agent.py"]
    assert metadata["git_untracked_paths"] == ["notes.txt"]
    assert len(metadata["git_tracked_diff_sha256"]) == 64


def test_dirty_source_patch_requires_opt_in_and_rejects_secret_like_content(tmp_path, monkeypatch):
    evaluator = _evaluator(tmp_path)
    monkeypatch.setattr(
        evaluator,
        "_git_metadata",
        lambda: {
            "git_commit_sha": "commit", "git_branch": "san", "git_dirty": True,
            "git_dirty_paths": ["config.py"], "git_untracked_paths": [],
            "git_tracked_diff_sha256": "a" * 64, "git_untracked_sha256": {},
            "git_tracked_diff_patch": "diff --git a/config.py b/config.py\n+API_KEY=secret-value\n",
        },
    )

    evaluator._write_run_config(status="pending")
    payload = json.loads((evaluator.output_dir / "run_config.json").read_text())
    assert payload["source_state"]["publication_reproducible"] is False
    assert not (evaluator.output_dir / "source_state.json").exists()

    monkeypatch.setenv("MEDMEMORYBENCH_SAVE_SOURCE_PATCH", "1")
    evaluator._write_run_config(status="pending")
    payload = json.loads((evaluator.output_dir / "run_config.json").read_text())
    assert payload["source_state"]["publication_reproducible"] is False
    assert not (evaluator.output_dir / "source_state.json").exists()


def test_resume_reuses_only_an_incomplete_exactly_matching_run(tmp_path: Path):
    first = _evaluator(tmp_path)
    first._write_run_config(status="pending")

    resumed = _evaluator(tmp_path, resume=True)
    changed = _evaluator(tmp_path, resume=True, temperature=0.25)

    assert resumed.output_dir == first.output_dir
    assert changed.output_dir != first.output_dir
    resumed_config = json.loads((resumed.output_dir / "run_config.json").read_text())
    assert resumed_config["started_at"] == first.run_started_at.isoformat()
    assert len(resumed_config["invocations"]) == 2


def test_completed_run_is_never_reused_by_resume(tmp_path: Path):
    first = _evaluator(tmp_path)
    first._write_run_config(status="complete")

    resumed = _evaluator(tmp_path, resume=True)

    assert resumed.output_dir != first.output_dir


def test_explicit_query_runs_are_nested_under_the_memory_run(tmp_path: Path):
    method, dataset = _configs()
    source_run = _write_memory_run(
        tmp_path,
        "20260814_093118",
        config_hash=compute_config_hash(method, dataset),
    )

    first = _evaluator(
        tmp_path,
        execution_stage="query",
        memory_run=source_run.name,
        memory_source_run_dir=source_run,
    )
    first._write_run_config(status="pending")
    resumed = _evaluator(
        tmp_path,
        resume=True,
        execution_stage="query",
        memory_run=source_run.name,
        memory_source_run_dir=source_run,
    )

    assert first.output_dir.parent == source_run / "query_runs"
    assert resumed.output_dir == first.output_dir
    config = json.loads((first.output_dir / "run_config.json").read_text())
    assert config["execution"]["memory_source_run_dir"] == str(source_run.resolve())


def test_explicit_query_accepts_full_building_locomo_v2_memory_manifest(tmp_path: Path):
    method = MethodConfig(
        method_name="memfolio",
        method_type="agentic_memory",
        model=ModelConfig(provider="openai", name="test-model"),
        raw_config={
            "method_name": "memfolio",
            "method_type": "agentic_memory",
            "model": {"provider": "openai", "name": "test-model"},
        },
    )
    dataset = DatasetConfig(
        dataset_name="locomo",
        raw_config={"dataset_name": "locomo"},
    )
    source_run = _write_memory_run(
        tmp_path,
        "20260905_182952",
        experiment="memfolio_test-model",
        stored_method_name="memfolio",
        manifest_method_name="memfolio",
        dataset_config_name="locomo",
        status="building",
        config_hash=compute_config_hash(method, dataset),
        manifest_updates={
            "format": "locomo.memfolio_memory_manifest",
            "version": 2,
        },
    )
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.memory_run = source_run.name
    evaluator.execution_stage = "query"
    evaluator.append = False
    evaluator.experiment_dir = tmp_path / "memfolio_test-model"
    evaluator.method_config = method
    evaluator.dataset_config = dataset

    resolved = evaluator._resolve_memory_source_run_dir(source_run)

    assert resolved == source_run.resolve()


def test_explicit_query_accepts_full_building_medmemorybench_memfolio_manifest(tmp_path: Path):
    method = MethodConfig(
        method_name="memfolio",
        method_type="agentic_memory",
        model=ModelConfig(provider="openai", name="test-model"),
        raw_config={
            "method_name": "memfolio",
            "method_type": "agentic_memory",
            "model": {"provider": "openai", "name": "test-model"},
        },
    )
    dataset = DatasetConfig(
        dataset_name="medmemorybench",
        raw_config={"dataset_name": "medmemorybench"},
    )
    source_run = _write_memory_run(
        tmp_path,
        "20260907_020000",
        experiment="memfolio_test-model",
        stored_method_name="memfolio",
        manifest_method_name="memfolio",
        dataset_config_name="medmemorybench",
        status="building",
        config_hash=compute_config_hash(method, dataset),
    )
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.memory_run = source_run.name
    evaluator.execution_stage = "query"
    evaluator.append = False
    evaluator.experiment_dir = tmp_path / "memfolio_test-model"
    evaluator.method_config = method
    evaluator.dataset_config = dataset

    resolved = evaluator._resolve_memory_source_run_dir(source_run)

    assert resolved == source_run.resolve()


def test_pending_batch_run_records_pending_status_for_resume(tmp_path: Path, monkeypatch):
    manifest_path = tmp_path / "batch" / "manifest.json"

    def pending_evaluate(**kwargs):
        raise VertexBatchPending("query-final", "projects/test/jobs/1", manifest_path)

    monkeypatch.setitem(
        DATASET_EVALUATOR_REGISTRY,
        "run-layout-test",
        pending_evaluate,
    )
    evaluator = _evaluator(tmp_path)

    with pytest.raises(VertexBatchPending):
        evaluator.run()

    config = json.loads((evaluator.output_dir / "run_config.json").read_text())
    assert config["status"] == "pending"
    assert config["batch_pending"] == {
        "stage": "query-final",
        "job_name": "projects/test/jobs/1",
        "manifest_path": str(manifest_path),
    }


def test_query_config_is_inferred_from_one_completed_memory_run(tmp_path: Path):
    run_dir = _write_memory_run(tmp_path, "20260813_143538")

    inferred = cli.infer_query_config_from_memory_run(
        tmp_path,
        "20260813_143538",
    )

    assert inferred["run_dir"] == run_dir
    assert inferred["method_config_name"] == "persona_1/memfolio"
    assert inferred["dataset_config_name"] == "medmemorybench"
    assert inferred["base_output_dir"] == tmp_path
    assert inferred["method_config_snapshot"]["raw_config"]["method_name"] == "memfolio"
    assert inferred["dataset_config_snapshot"]["raw_config"]["dataset_name"] == "medmemorybench"


def test_query_config_is_inferred_from_compact_v2_memory_run(tmp_path: Path):
    run_dir = _write_memory_run(tmp_path, "20260813_143538")
    config_path = run_dir / "run_config.json"
    config = json.loads(config_path.read_text())
    config.update({
        "version": 2,
        "source_revision": {"commit_sha": "test", "dirty": False, "branch": "main"},
        "judge_configuration": {"provider": "openai", "model": "test-model"},
    })
    config_path.write_text(json.dumps(config))

    inferred = cli.infer_query_config_from_memory_run(tmp_path, run_dir.name)

    assert inferred["run_dir"] == run_dir
    assert inferred["method_config_name"] == "persona_1/memfolio"


def test_query_config_is_inferred_from_completed_locomo_v2_memory_run(tmp_path: Path):
    run_dir = _write_memory_run(
        tmp_path,
        "20260905_182952",
        experiment="memfolio_test-model",
        method_config_name="memfolio_gpt4o_mini",
        dataset_config_name="locomo",
        stored_method_name="memfolio",
        manifest_method_name="memfolio",
        manifest_updates={
            "format": "locomo.memfolio_memory_manifest",
            "version": 2,
        },
    )

    inferred = cli.infer_query_config_from_memory_run(tmp_path, run_dir.name)

    assert inferred["run_dir"] == run_dir
    assert inferred["memory_manifest"]["version"] == 2


def test_query_config_inference_accepts_building_locomo_memfolio_source(tmp_path: Path):
    run_dir = _write_memory_run(
        tmp_path,
        "20260905_182953",
        experiment="memfolio_test-model",
        method_config_name="memfolio_gpt4o_mini",
        dataset_config_name="locomo_full",
        stored_method_name="memfolio",
        manifest_method_name="memfolio",
        status="building",
        manifest_updates={
            "format": "locomo.memfolio_memory_manifest",
            "version": 2,
        },
    )

    inferred = cli.infer_query_config_from_memory_run(
        tmp_path,
        run_dir.name,
        allow_memfolio_query_building=True,
    )

    assert inferred["run_dir"] == run_dir
    assert inferred["memory_manifest"]["status"] == "building"


def test_query_config_inference_accepts_building_medmemorybench_memfolio_source(tmp_path: Path):
    run_dir = _write_memory_run(
        tmp_path,
        "20260907_020001",
        experiment="memfolio_test-model",
        method_config_name="memfolio_gpt4o_mini",
        dataset_config_name="medmemorybench",
        stored_method_name="memfolio",
        manifest_method_name="memfolio",
        status="building",
    )

    inferred = cli.infer_query_config_from_memory_run(
        tmp_path,
        run_dir.name,
        allow_memfolio_query_building=True,
    )

    assert inferred["run_dir"] == run_dir
    assert inferred["memory_manifest"]["status"] == "building"


@pytest.mark.parametrize(
    ("manifest_format", "version", "expected"),
    [
        ("medmemorybench.memory_manifest", 1, True),
        ("medmemorybench.memory_manifest", 2, False),
        ("locomo.memfolio_memory_manifest", 1, True),
        ("locomo.memfolio_memory_manifest", 2, True),
        ("locomo.memfolio_memory_manifest", 3, False),
    ],
)
def test_supported_memory_manifest_versions(manifest_format, version, expected):
    assert is_supported_memory_manifest({
        "format": manifest_format,
        "version": version,
    }) is expected


def test_explicit_query_uses_run_snapshot_without_loading_current_yaml(tmp_path: Path):
    method, dataset = _configs()
    dataset.dataset_name = "medmemorybench"
    dataset.raw_config = {"dataset_name": "medmemorybench"}
    source_run = _write_memory_run(
        tmp_path,
        "20260813_143538",
        config_hash=compute_config_hash(method, dataset),
    )

    class ExplodingLoader:
        method_config_dir = tmp_path / "configs" / "method_config"
        dataset_config_dir = tmp_path / "configs" / "dataset_config"

        def load_method_config(self, _name):
            raise AssertionError("query must not load the current method YAML")

        def load_dataset_config(self, _name):
            raise AssertionError("query must not load the current dataset YAML")

    evaluator = create_evaluator(
        method_config_name="persona_1/memfolio",
        dataset_name="medmemorybench",
        config_loader=ExplodingLoader(),
        method_config=method,
        dataset_config=dataset,
        output_dir=tmp_path,
        execution_stage="query",
        memory_run=source_run.name,
        memory_source_run_dir=source_run,
    )

    assert evaluator.method_config is method
    assert evaluator.dataset_config is dataset


def test_append_create_evaluator_uses_the_source_snapshot_and_nested_output(
    tmp_path: Path,
):
    method, dataset = _configs()
    dataset.dataset_name = "medmemorybench"
    dataset.raw_config = {"dataset_name": "medmemorybench"}
    source_run = _write_memory_run(
        tmp_path,
        "20260813_143538",
        status="building",
        config_hash=compute_config_hash(method, dataset),
    )

    evaluator = create_evaluator(
        method_config_name="persona_1/memfolio",
        dataset_name="medmemorybench",
        method_config=method,
        dataset_config=dataset,
        output_dir=tmp_path,
        execution_stage="memory",
        memory_run=source_run.name,
        append=True,
        append_persona=1,
        append_unit=0,
        memory_source_run_dir=source_run,
    )

    assert evaluator.append is True
    assert evaluator.append_persona == 1
    assert evaluator.append_unit == 0
    assert evaluator.output_dir.parent == source_run / "query_runs"


def test_memory_run_accepts_underscore_cli_alias(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--stage", "query", "--memory_run", "20260813_143538"],
    )

    args = cli.parse_args()

    assert args.memory_run == "20260813_143538"


def test_query_workers_cli_default_and_validation(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])
    assert cli.parse_args().query_workers == 5

    monkeypatch.setattr(sys, "argv", ["main.py", "--query-workers", "0"])
    with pytest.raises(SystemExit):
        cli.parse_args()


def test_batch_wait_defaults_to_true_and_can_be_disabled(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])
    assert cli.parse_args().batch_wait is True

    monkeypatch.setattr(sys, "argv", ["main.py", "--no-batch-wait"])
    assert cli.parse_args().batch_wait is False


@pytest.mark.parametrize("stage", ["memory", "all"])
def test_append_cli_accepts_stage_and_target(monkeypatch, stage):
    argv = [
        "main.py",
        "--append",
        "--memory-run",
        "20260813_143538",
        "--persona",
        "4",
        "--unit",
        "12",
    ]
    if stage != "all":
        argv.extend(["--stage", stage])
    monkeypatch.setattr(sys, "argv", argv)

    args = cli.parse_args()

    assert args.append is True
    assert args.stage == stage
    assert args.persona == 4
    assert args.unit == 12


def test_append_cli_rejects_dry_run(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--append",
            "--dry-run",
            "--memory-run",
            "20260813_143538",
            "--persona",
            "1",
            "--unit",
            "0",
        ],
    )

    with pytest.raises(SystemExit):
        cli.parse_args()


def test_append_config_inference_accepts_building_source_and_forwards_target(
    tmp_path: Path,
    monkeypatch,
):
    source_run = _write_memory_run(tmp_path, "20260813_143538", status="building")
    captured = {}

    class FakeEvaluator:
        output_dir = source_run / "query_runs" / "new-append-run"

        @staticmethod
        def run():
            return SimpleNamespace(
                summary={"correct": 0, "total": 0, "overall_accuracy": 0.0}
            )

    def fake_create_evaluator(**kwargs):
        captured.update(kwargs)
        return FakeEvaluator()

    monkeypatch.setattr(cli, "create_evaluator", fake_create_evaluator)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--append",
            "--stage",
            "memory",
            "--memory-run",
            "20260813_143538",
            "--persona",
            "1",
            "--unit",
            "3",
            "-o",
            str(tmp_path),
        ],
    )

    assert cli.main() == 0
    assert captured["append"] is True
    assert captured["append_persona"] == 1
    assert captured["append_unit"] == 3
    assert captured["execution_stage"] == "memory"
    assert captured["memory_source_run_dir"] == source_run
    assert captured["config_inference"]["source_memory_status"] == "building"


def test_all_stage_append_runs_queries_when_exact_target_exists(
    tmp_path: Path,
    monkeypatch,
):
    source_run = _write_memory_run(
        tmp_path,
        "20260813_143538",
        manifest_updates={
            "snapshots": [{
                "context_id": 1,
                "unit_id": 7,
                "path": "persona_1_unit_7.json",
            }],
        },
    )
    payload = {
        "format": "medmemorybench.memory_snapshot",
        "version": 1,
        "build_id": None,
        "context_id": 1,
        "unit_id": 7,
        "memory_state": {},
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    import hashlib
    payload["integrity_hash"] = hashlib.sha256(encoded).hexdigest()
    (source_run / "memory" / "persona_1_unit_7.json").write_text(
        json.dumps(payload)
    )

    captured = {}
    evaluations = []

    class FakeEvaluator:
        output_dir = source_run / "query_runs" / "new-append-run"

        @staticmethod
        def run():
            evaluations.append("run")
            return SimpleNamespace(
                summary={"correct": 0, "total": 0, "overall_accuracy": 0.0}
            )

    def fake_create_evaluator(**kwargs):
        captured.update(kwargs)
        return FakeEvaluator()

    monkeypatch.setattr(cli, "create_evaluator", fake_create_evaluator)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--append",
            "--memory-run",
            source_run.name,
            "--persona",
            "1",
            "--unit",
            "7",
            "-o",
            str(tmp_path),
        ],
    )

    assert cli.main() == 0
    assert captured["append"] is True
    assert captured["execution_stage"] == "all"
    assert evaluations == ["run"]

def test_append_corrupt_exact_target_does_not_return_false_success(
    tmp_path: Path,
    monkeypatch,
):
    source_run = _write_memory_run(
        tmp_path,
        "20260813_143538",
        manifest_updates={
            "snapshots": [{
                "context_id": 1,
                "unit_id": 7,
                "path": "persona_1_unit_7.json",
            }],
        },
    )
    (source_run / "memory" / "persona_1_unit_7.json").write_text("{}")
    created = []

    class FakeEvaluator:
        output_dir = source_run / "query_runs" / "append"

        @staticmethod
        def run():
            return SimpleNamespace(
                summary={"correct": 0, "total": 0, "overall_accuracy": 0.0}
            )

    monkeypatch.setattr(
        cli,
        "create_evaluator",
        lambda **kwargs: created.append(kwargs) or FakeEvaluator(),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--append",
            "--memory-run",
            source_run.name,
            "--persona",
            "1",
            "--unit",
            "7",
            "-o",
            str(tmp_path),
        ],
    )

    assert cli.main() == 0
    assert len(created) == 1


def test_append_does_not_treat_a_later_unit_as_the_requested_target():
    manifest = {
        "snapshots": [{
            "context_id": 1,
            "unit_id": 8,
            "path": "persona_1_unit_8.json",
        }],
    }

    assert cli.append_target_already_processed(manifest, 1, 7) is False
    assert cli.append_target_already_processed(manifest, 1, 8) is True


def test_nested_append_memory_run_infers_original_output_root(tmp_path: Path):
    source_run = _write_memory_run(tmp_path, "20260813_143538")
    child_run = source_run / "query_runs" / "20260813_143539"
    child_memory = child_run / "memory"
    child_memory.mkdir(parents=True)
    child_manifest = json.loads(
        (source_run / "memory" / "manifest.json").read_text()
    )
    child_manifest.update({
        "status": "complete",
        "build_id": "child-build",
        "unit_ids": [0],
        "snapshots": [],
    })
    (child_memory / "manifest.json").write_text(json.dumps(child_manifest))
    child_config = json.loads((source_run / "run_config.json").read_text())
    child_config["run_id"] = child_run.name
    child_config["output_dir"] = str(child_run)
    child_run.joinpath("run_config.json").write_text(json.dumps(child_config))

    inferred = cli.infer_query_config_from_memory_run(tmp_path, child_run.name)

    assert inferred["run_dir"] == child_run
    assert inferred["base_output_dir"] == tmp_path


@pytest.mark.parametrize(
    ("fixture_kwargs", "expected_message"),
    [
        ({"status": "building"}, "not 'complete'"),
        ({"write_run_config": False}, "missing run_config.json"),
        (
            {
                "stored_method_name": "other",
                "manifest_method_name": "memfolio",
            },
            "method identity disagrees",
        ),
        (
            {
                "stored_model_name": "other-model",
                "manifest_model_name": "test-model",
            },
            "model identity disagrees",
        ),
    ],
)
def test_query_config_inference_rejects_invalid_memory_sources(
    tmp_path: Path,
    fixture_kwargs,
    expected_message: str,
):
    _write_memory_run(tmp_path, "20260813_143538", **fixture_kwargs)

    with pytest.raises(FileNotFoundError, match=expected_message):
        cli.infer_query_config_from_memory_run(tmp_path, "20260813_143538")


def test_query_config_inference_rejects_duplicate_run_ids(tmp_path: Path):
    _write_memory_run(tmp_path, "20260813_143538", experiment="experiment-one")
    _write_memory_run(tmp_path, "20260813_143538", experiment="experiment-two")

    with pytest.raises(ValueError, match="Use a narrower -o/--output-dir"):
        cli.infer_query_config_from_memory_run(tmp_path, "20260813_143538")


def test_main_uses_inferred_method_dataset_and_output_root(tmp_path: Path, monkeypatch):
    source_run = _write_memory_run(tmp_path, "20260813_143538")
    captured = {}

    class FakeEvaluator:
        output_dir = source_run / "query_runs" / "new-query-run"

        @staticmethod
        def run():
            return SimpleNamespace(
                summary={"correct": 0, "total": 0, "overall_accuracy": 0.0}
            )

    def fake_create_evaluator(**kwargs):
        captured.update(kwargs)
        return FakeEvaluator()

    monkeypatch.setattr(cli, "create_evaluator", fake_create_evaluator)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--stage",
            "query",
            "--memory-run",
            "20260813_143538",
            "-o",
            str(tmp_path),
        ],
    )

    assert cli.main() == 0
    assert captured["method_config_name"] == "persona_1/memfolio"
    assert captured["dataset_name"] == "medmemorybench"
    assert captured["output_dir"] == tmp_path
    assert captured["config_inference"]["source_run_dir"] == str(source_run)
    assert captured["memory_source_run_dir"] == source_run


def test_main_rejects_explicit_dataset_config_for_a_different_memory_corpus(tmp_path: Path, monkeypatch):
    source_run = _write_memory_run(tmp_path, "20260813_143538")
    captured = {}

    class FakeEvaluator:
        output_dir = source_run / "query_runs" / "explicit-dataset-run"

        @staticmethod
        def run():
            return SimpleNamespace(
                summary={"correct": 0, "total": 0, "overall_accuracy": 0.0}
            )

    monkeypatch.setattr(cli, "create_evaluator", lambda **kwargs: captured.update(kwargs) or FakeEvaluator())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py", "--stage", "query", "-d", "medmemorybench",
            "--memory-run", "20260813_143538", "-o", str(tmp_path),
        ],
    )

    assert cli.main() == 1
    assert captured == {}


def test_query_stage_accepts_an_explicit_method_config_file(
    tmp_path: Path,
    monkeypatch,
):
    source_run = _write_memory_run(tmp_path, "20260813_143538")
    captured = {}

    class FakeEvaluator:
        output_dir = source_run / "query_runs" / "explicit-query-run"

        @staticmethod
        def run():
            return SimpleNamespace(
                summary={"correct": 0, "total": 0, "overall_accuracy": 0.0}
            )

    def fake_create_evaluator(**kwargs):
        captured.update(kwargs)
        return FakeEvaluator()

    method_path = "configs/method_config/persona_1/memfolio_gpt4o_mini.yaml"
    monkeypatch.setattr(cli, "create_evaluator", fake_create_evaluator)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--stage",
            "query",
            "-m",
            method_path,
            "--memory-run",
            "20260813_143538",
            "-o",
            str(tmp_path),
        ],
    )

    assert cli.main() == 0
    assert captured["method_config_name"] == method_path
    assert captured["method_config"] is None
    assert captured["dataset_config"] is not None


def test_main_rejects_supplied_method_that_disagrees_with_memory_run(
    tmp_path: Path,
    monkeypatch,
):
    _write_memory_run(tmp_path, "20260813_143538")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "-m",
            "persona_1/wrong_method",
            "--stage",
            "query",
            "--memory-run",
            "20260813_143538",
            "-o",
            str(tmp_path),
        ],
    )

    assert cli.main() == 1


def test_run_config_records_inferred_configuration_source(tmp_path: Path):
    inference = {
        "source_run_id": "20260813_143538",
        "source_run_dir": str(tmp_path / "memfolio_test-model" / "20260813_143538"),
        "source_config_hash": "test-config-hash",
    }

    evaluator = _evaluator(tmp_path, config_inference=inference)

    config = json.loads((evaluator.output_dir / "run_config.json").read_text())
    assert config["config_inference"] == inference
