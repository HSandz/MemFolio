"""Focused deterministic tests for MemFolio checkpoint boundaries."""

import hashlib
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.base import EvaluationUnit
from benchmarks.medmemorybench.checkpoint import MedMemoryBenchCheckpointManager
from benchmarks.medmemorybench.dataset import MedQuery, MedSession
from benchmarks.medmemorybench.evaluator import MedMemoryBenchEvaluator
from methods.base import MemoryBuildResult
from methods.memfolio.compiler import (
    empty_candidate_gate_telemetry,
    record_candidate_gate_decision,
)
from methods.memfolio.schemas import Episode, TurnEvidence
from methods.memfolio.store import MemFolioStore
from metrics import MetricsAggregator
from metrics.base import MetricResult
from src.agent import AgentManager
from src.result import ResultCollector
from utils.llm_client import LLMAPIError, LLMResponse, get_usage_tracker


def _unit(index: int, uid: str | None = None) -> EvaluationUnit:
    source_uid = uid or f"src_p1_r{index}"
    session = MedSession(
        session_id=index,
        content=f"source content {index}",
        metadata={
            "messages": [
                {"speaker": "Patient", "role": "user", "content": f"fact {index}"}
            ]
        },
        source_uid=source_uid,
        persona_id=1,
        original_index=index,
    )
    return EvaluationUnit(
        unit_id=index,
        context_id=1,
        sessions_to_inject=[session],
        queries_to_evaluate=[],
    )


def _store_for_uids(uids: list[str], context_id: int = 1) -> MemFolioStore:
    """Build deterministic MemFolio state without provider or embedding calls."""
    store = MemFolioStore(context_id)
    for index, uid in enumerate(uids):
        episode_id = MemFolioStore.stable_id("E", [context_id, uid])
        store.add_episode(
            Episode(
                episode_id=episode_id,
                context_id=context_id,
                source_session_id=uid,
                source_session_index=index,
                source_event_id=f"event-{uid}",
                recorded_at=f"2026-01-{index + 1:02d}",
                participants=["Patient"],
                conversation_scope="primary_user",
                raw_text=f"raw {uid}",
                summary=f"summary {uid}",
                turn_evidence=[
                    TurnEvidence(
                        turn_id=f"turn-{uid}",
                        speaker="Patient",
                        role="user",
                        text=f"fact {uid}",
                        source_session_id=uid,
                        source_session_index=index,
                        source_event_id=f"event-{uid}",
                    )
                ],
            ),
            embedding=[float(index + 1), float(index + 2)],
            turn_embeddings=[[float(index + 3), float(index + 4)]],
        )
    return store


class _SnapshotAgent:
    def __init__(self, store: MemFolioStore):
        self.store = store

    def export_memory_state(self, context_id=None):
        return self.store.export()

    def export_memory_binary_artifacts(self, context_id=None):
        return self.store.export_embedding_artifacts()


class _StagedSnapshotAgent(_SnapshotAgent):
    def __init__(self, store: MemFolioStore, *, fail_uid=None):
        super().__init__(store)
        self.fail_uid = fail_uid
        self.commit_order = []
        self.import_order = []

    def supports_memory_snapshots(self):
        return True

    def supports_staged_memory(self):
        return True

    def import_memory_state(self, state, context_id=None):
        self.import_order.append(context_id)
        self.store = MemFolioStore.from_export(state)

    def prepare_memory_sessions(self, **kwargs):
        grouped = {}
        for item in kwargs["memory_items"]:
            grouped.setdefault(item["source_session_id"], item)
        return [
            SimpleNamespace(session={
                "source_session_id": uid,
                "source_session_index": item["source_session_index"],
                "text": item.get("text", item.get("content", "")),
            })
            for uid, item in grouped.items()
        ]

    def commit_prepared_memory(self, prepared, **kwargs):
        uid = prepared[0].session["source_session_id"]
        self.commit_order.append(uid)
        if uid == self.fail_uid:
            raise RuntimeError("injected commit failure")
        current_uids = [episode.source_session_id for episode in self.store.episodes.values()]
        self.store = _store_for_uids([*current_uids, uid])
        tracker = get_usage_tracker()
        tracker.set_phase("memorize")
        tracker.record(LLMResponse("memory", input_tokens=5, output_tokens=2))
        return MemoryBuildResult(success=True, method="memfolio", time_cost=0.1)


def _patch_snapshot_config(monkeypatch):
    import benchmarks.medmemorybench.evaluator as evaluator_module

    monkeypatch.setattr(
        evaluator_module,
        "compute_query_config_hash",
        lambda *args, **kwargs: "query-hash",
    )
    monkeypatch.setattr(
        evaluator_module,
        "compute_memory_query_compatibility_hash",
        lambda *args, **kwargs: "query-compatibility",
    )
    monkeypatch.setattr(
        evaluator_module,
        "is_manifest_build_compatible",
        lambda *args, **kwargs: True,
    )


def _snapshot_evaluator(
    tmp_path: Path,
    units: list[EvaluationUnit],
    store: MemFolioStore,
    *,
    run_dir: Path | None = None,
) -> MedMemoryBenchEvaluator:
    run_dir = run_dir or (tmp_path / "memory")
    run_dir.mkdir(parents=True, exist_ok=True)
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(
        method_name="memfolio",
        model=SimpleNamespace(name="deterministic-fake"),
        raw_config={},
        build_config={},
        retrieval_config={},
    )
    evaluator.dataset_config = SimpleNamespace(
        dataset_name="medmemorybench",
        evaluation_mode="independent",
        raw_config={},
    )
    evaluator.execution_stage = "all"
    evaluator.output_dir = tmp_path
    evaluator.run_scoped_output = False
    evaluator._memory_snapshot_run_dir = run_dir
    evaluator._memory_snapshot_manifest = {
        "format": "medmemorybench.memory_manifest",
        "version": 1,
        "build_id": "build-test",
        "run_name": run_dir.name,
        "status": "building",
        "method_name": "memfolio",
        "model_name": "deterministic-fake",
        "config_hash": "build-hash",
        "build_config_hash": "build-hash",
        "retrieval_compatibility_hash": "query-compatibility",
        "unit_ids": [unit.unit_id for unit in units],
        "snapshots": [],
    }
    evaluator._evaluation_units = units
    evaluator.agent_manager = _SnapshotAgent(store)
    evaluator._memory_build_logs = []
    evaluator._source_memory_build_logs = []
    evaluator._batch_config_hash = lambda: "build-hash"
    evaluator._method_feature_configuration = lambda: {"method_name": "memfolio"}
    evaluator._log = lambda *args, **kwargs: None
    return evaluator


def _write_one_snapshot(
    evaluator: MedMemoryBenchEvaluator,
    unit: EvaluationUnit,
) -> Path:
    return evaluator._write_memory_snapshot(
        unit,
        memory_build_time=0.25,
        memory_build_metrics={
            "wall_time_seconds": 0.25,
            "usage": {
                "memorize_phase": {"input_tokens": 3, "output_tokens": 1},
                "operations": {"memorize": {"memfolio.extract": {
                    "input_tokens": 3,
                    "output_tokens": 1,
                    "total_tokens": 4,
                }}},
            },
        },
        memory_build_telemetry={"unit_id": unit.unit_id, "context_id": unit.context_id},
    )


def test_candidate_gate_metrics_persist_in_snapshot_build_metrics(
    tmp_path: Path, monkeypatch,
):
    _patch_snapshot_config(monkeypatch)
    unit = _unit(0)
    evaluator = _snapshot_evaluator(
        tmp_path, [unit], _store_for_uids([unit.sessions_to_inject[0].source_uid]),
    )
    evaluator._write_memory_snapshot_manifest()
    candidate_gate = empty_candidate_gate_telemetry()
    record_candidate_gate_decision(candidate_gate, {
        "exact_slot_match_present": False,
        "eligible_candidate_count": 1,
        "selected_candidate_count": 1,
        "top_slot_similarity": 0.61,
        "top_full_claim_similarity": 0.72,
        "top_candidate_slot_similarity": 0.61,
        "top_candidate_full_claim_similarity": 0.72,
        "second_candidate_slot_similarity": None,
        "second_candidate_full_claim_similarity": None,
        "slot_similarity_margin": None,
        "slot_shared_token_count": 1,
        "slot_token_jaccard": 0.5,
        "slot_token_containment": 1.0,
        "classifier_called": True,
        "final_operation": "NEW",
        "same_state_dimension": False,
        "state_value_relation": "uncertain",
        "candidate_no_match": False,
    })
    build_metrics = {
        "wall_time_seconds": 0.25,
        "usage": {},
        "candidate_gate_telemetry": candidate_gate,
    }
    build_log = {
        "unit_id": unit.unit_id,
        "context_id": unit.context_id,
        "build_metrics": build_metrics,
    }

    snapshot_path = evaluator._write_memory_snapshot(
        unit,
        memory_build_time=0.25,
        memory_build_metrics=build_metrics,
        memory_build_telemetry=build_log,
    )
    payload = json.loads(snapshot_path.read_text(encoding="utf-8"))

    snapshot_metrics = payload["memory_build_metrics"]["candidate_gate_telemetry"]
    snapshot_log_metrics = payload["memory_build_telemetry"]["build_metrics"]["candidate_gate_telemetry"]
    assert snapshot_metrics["schema_version"] == 2
    assert snapshot_metrics["query_count"] == 1
    assert snapshot_metrics["samples"][0]["top_slot_similarity"] == 0.61
    assert snapshot_metrics["samples"][0]["top_candidate_full_claim_similarity"] == 0.72
    assert snapshot_metrics["feature_cells"][0]["jaccard_bin"] == "[0.50,0.75)"
    assert snapshot_metrics["decision_class_counts"][
        "obvious_different_dimension_new"
    ] == 1
    assert snapshot_log_metrics["query_count"] == 1
    assert snapshot_log_metrics["samples"] == []


def _three_memory_units() -> list[EvaluationUnit]:
    return [
        EvaluationUnit(
            unit_id=unit_id,
            context_id=1,
            sessions_to_inject=[
                _unit(index, f"uid-{letter}").sessions_to_inject[0]
                for index, letter in ((unit_id * 2, chr(97 + unit_id * 2)),
                                      (unit_id * 2 + 1, chr(98 + unit_id * 2)))
            ],
            queries_to_evaluate=[],
        )
        for unit_id in range(3)
    ]


@pytest.mark.parametrize(
    ("batch_api", "provider", "planner_mode", "model_batch", "expected"),
    [
        (False, "openrouter", "off", True, True),
        (True, "openrouter", "iterative", True, True),
        (True, "openrouter", "query_compiler", True, False),
        (True, "openai", "off", True, False),
        (True, "openai", "off", False, True),
    ],
)
def test_memfolio_query_commit_policy_tracks_actual_transport_capability(
    batch_api, provider, planner_mode, model_batch, expected
):
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(
        method_name="memfolio",
        model=SimpleNamespace(provider=provider),
        retrieval_config={"planner_mode": planner_mode},
    )
    evaluator.batch_api = batch_api
    evaluator.query_batch_enabled = batch_api and model_batch

    assert evaluator._uses_final_result_query_checkpoint() is expected


def _build_evaluator(
    tmp_path: Path,
    root: Path,
    units: list[EvaluationUnit],
    checkpoint: MedMemoryBenchCheckpointManager,
    *,
    fail_uid=None,
    resume=False,
) -> MedMemoryBenchEvaluator:
    evaluator = _snapshot_evaluator(
        tmp_path, units, MemFolioStore(1), run_dir=root / "memory"
    )
    evaluator.agent_manager = _StagedSnapshotAgent(
        MemFolioStore(1), fail_uid=fail_uid
    )
    evaluator._checkpoint_manager = checkpoint
    evaluator.execution_stage = "memory"
    evaluator.dry_run = False
    evaluator.resume = resume
    evaluator.force_resume = False
    evaluator._validate_unit_source_integrity = lambda unit: {}
    evaluator.prompt_manager = SimpleNamespace(
        format_memorize=lambda **kwargs: kwargs["context"]
    )
    evaluator._start_memory_progress = lambda total: None
    evaluator._advance_memory_progress = lambda: None
    evaluator._finish_memory_progress = lambda: None
    evaluator.aggregator = MetricsAggregator()
    evaluator._method_feature_configuration = lambda: {
        "schema_version": 4,
        "method_name": "memfolio",
        "combination_id": "episode_archive+claim_extraction+state_compilation+bitemporal_state+provenance",
        "features": {
            "episode_archive": True,
            "claim_extraction": True,
            "state_compilation": True,
            "bitemporal_state": True,
            "provenance": True,
        },
        "enabled_features": [
            "episode_archive", "claim_extraction", "state_compilation",
            "bitemporal_state", "provenance",
        ],
    }
    return evaluator


def test_memfolio_clean_units_commit_cumulative_validated_snapshots(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    units = [_unit(0), _unit(1), _unit(2)]
    evaluator = _snapshot_evaluator(
        tmp_path, units, _store_for_uids(["src_p1_r0"])
    )
    evaluator._write_memory_snapshot_manifest()
    cumulative_uids = []
    for expected_count, unit in enumerate(units, start=1):
        cumulative_uids.append(unit.sessions_to_inject[0].source_uid)
        evaluator.agent_manager.store = _store_for_uids(cumulative_uids)
        _write_one_snapshot(evaluator, unit)
        payload = evaluator._read_memory_snapshot(unit)
        assert payload is not None
        restored = MemFolioStore.from_export(payload["memory_state"])
        assert len(restored.episodes) == expected_count
        assert payload["memory_state_sha256"] == (
            evaluator._memory_snapshot_manifest["snapshots"][unit.unit_id][
                "memory_state_sha256"
            ]
        )
        # Reading the complete MemFolio export validates every sidecar and
        # checks its row IDs against the restored episode/turn index.
        assert set(restored.episode_embeddings) == set(restored.episodes)
        assert set(restored.turn_embeddings) == set(restored.turn_metadata)


def test_memfolio_orphan_snapshot_is_ignored_after_unit_crash(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    units = [_unit(0), _unit(1)]
    evaluator = _snapshot_evaluator(tmp_path, units, _store_for_uids(["src_p1_r0"]))
    evaluator._write_memory_snapshot_manifest()
    _write_one_snapshot(evaluator, units[0])
    evaluator.agent_manager.store = _store_for_uids(
        ["src_p1_r0", "src_p1_r1"]
    )
    evaluator._write_memory_snapshot_manifest = lambda: (_ for _ in ()).throw(
        RuntimeError("crash before manifest publication")
    )
    with pytest.raises(RuntimeError, match="before manifest publication"):
        _write_one_snapshot(evaluator, units[1])
    orphan_path = evaluator._memory_snapshot_path(units[1])
    assert orphan_path.is_file()

    resumed = _snapshot_evaluator(
        tmp_path,
        units,
        MemFolioStore(1),
        run_dir=evaluator._memory_snapshot_run_dir,
    )
    resumed._memory_snapshot_manifest = json.loads(
        resumed._memory_snapshot_manifest_path().read_text(encoding="utf-8")
    )
    assert resumed._read_memory_snapshot(units[0]) is not None
    assert resumed._read_memory_snapshot(units[1]) is None
    assert [item["unit_id"] for item in resumed._memory_snapshot_manifest["snapshots"]] == [0]


def test_memfolio_manifest_record_is_the_commit_and_resume_reuses_it(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    unit = _unit(0)
    evaluator = _snapshot_evaluator(tmp_path, [unit], _store_for_uids(["src_p1_r0"]))
    evaluator._write_memory_snapshot_manifest()
    original_publish = evaluator._write_memory_snapshot_manifest

    def publish_then_crash():
        original_publish()
        raise RuntimeError("crash after manifest commit")

    evaluator._write_memory_snapshot_manifest = publish_then_crash
    with pytest.raises(RuntimeError, match="after manifest commit"):
        _write_one_snapshot(evaluator, unit)

    resumed = _snapshot_evaluator(
        tmp_path, [unit], MemFolioStore(1), run_dir=evaluator._memory_snapshot_run_dir
    )
    resumed._memory_snapshot_manifest = json.loads(
        resumed._memory_snapshot_manifest_path().read_text(encoding="utf-8")
    )
    payload = resumed._read_memory_snapshot(unit)
    assert payload is not None
    assert len(MemFolioStore.from_export(payload["memory_state"]).episodes) == 1
    assert len(resumed._memory_snapshot_manifest["snapshots"]) == 1


def test_memfolio_semantic_hash_ignores_telemetry_and_snapshot_path():
    store = _store_for_uids(["src_p1_r0"])
    state = store.export()
    for index, (name, descriptor) in enumerate(state["embedding_artifacts"].items()):
        descriptor.update({
            "storage": "npy",
            "path": f"embeddings-{index}.npy",
            "sha256": hashlib.sha256(f"artifact-{index}".encode()).hexdigest(),
        })
    first = {
        "memory_state": state,
        "memory_build_time": 1.0,
        "memory_build_telemetry": {"wall_time_seconds": 1.0},
        "memory_size": {"bytes": 100},
    }
    second = json.loads(json.dumps(first, default=lambda value: value.tolist()))
    second["memory_build_time"] = 999.0
    second["memory_build_telemetry"] = {"wall_time_seconds": 999.0, "usage": {}}
    second["memory_size"] = {"bytes": 9999}
    second["memory_state"]["embedding_artifacts"]["episode_embeddings"]["path"] = "elsewhere.npy"
    assert MedMemoryBenchEvaluator._snapshot_semantic_hash(first) == (
        MedMemoryBenchEvaluator._snapshot_semantic_hash(second)
    )


@pytest.mark.parametrize("corruption", ["sidecar", "manifest_hash"])
def test_memfolio_snapshot_rejects_corrupt_sidecar_or_manifest_hash(
    tmp_path: Path, monkeypatch, corruption: str
):
    _patch_snapshot_config(monkeypatch)
    unit = _unit(0)
    evaluator = _snapshot_evaluator(tmp_path, [unit], _store_for_uids(["src_p1_r0"]))
    evaluator._write_memory_snapshot_manifest()
    snapshot = _write_one_snapshot(evaluator, unit)
    manifest = evaluator._memory_snapshot_manifest
    if corruption == "sidecar":
        sidecar = next(snapshot.parent.glob(f"{snapshot.stem}.episode_embeddings.*.npy"))
        sidecar.write_bytes(sidecar.read_bytes() + b"corrupt")
    else:
        manifest["snapshots"][0]["memory_state_sha256"] = "0" * 64
        evaluator._write_memory_snapshot_manifest()
    resumed = _snapshot_evaluator(
        tmp_path, [unit], MemFolioStore(1), run_dir=evaluator._memory_snapshot_run_dir
    )
    resumed._memory_snapshot_manifest = json.loads(
        resumed._memory_snapshot_manifest_path().read_text(encoding="utf-8")
    )
    resumed.resume = True
    resumed.dry_run = False
    resumed.agent_manager = _StagedSnapshotAgent(MemFolioStore(1))
    with pytest.raises(ValueError):
        resumed._restore_completed_unit_for_resume(unit)
    assert resumed.agent_manager.import_order == []


def test_memfolio_complete_manifest_is_accepted_and_completion_is_idempotent(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    unit = _unit(0)
    run_dir = tmp_path / "memory"
    evaluator = _snapshot_evaluator(tmp_path, [unit], _store_for_uids(["src_p1_r0"]))
    evaluator.run_scoped_output = True
    evaluator._memory_snapshot_root = lambda: run_dir
    evaluator._write_memory_snapshot_manifest()
    _write_one_snapshot(evaluator, unit)
    evaluator._memory_snapshot_manifest["status"] = "complete"
    evaluator._memory_snapshot_manifest["completed_at"] = "frozen-time"
    evaluator._write_memory_snapshot_manifest()
    before = evaluator._memory_snapshot_manifest_path().read_bytes()

    evaluator._complete_memory_snapshot_manifest()
    assert evaluator._memory_snapshot_manifest_path().read_bytes() == before
    resumed = _snapshot_evaluator(
        tmp_path, [unit], MemFolioStore(1), run_dir=run_dir
    )
    resumed.run_scoped_output = True
    resumed._memory_snapshot_root = lambda: run_dir
    selected = resumed._select_memory_snapshot_run(
        require_complete=False,
        resume_current=True,
    )
    assert selected == run_dir
    assert resumed._memory_snapshot_manifest["status"] == "complete"


def test_memfolio_complete_manifest_reuses_memory_for_query_and_report(
    tmp_path: Path, monkeypatch
):
    from datetime import datetime

    _patch_snapshot_config(monkeypatch)
    query = MedQuery(
        query_id="q1", question="What happened?", query_type="exact",
        expected_answers=["the answer"],
    )
    unit = _unit(0)
    unit.queries_to_evaluate = [query]
    run_root = tmp_path / "complete-run"
    run_dir = run_root / "memory"
    source = _snapshot_evaluator(tmp_path, [unit], _store_for_uids(["src_p1_r0"]), run_dir=run_dir)
    source.run_scoped_output = True
    source._memory_snapshot_root = lambda: run_dir
    source._write_memory_snapshot_manifest()
    _write_one_snapshot(source, unit)
    source._memory_snapshot_manifest["status"] = "complete"
    source._write_memory_snapshot_manifest()

    checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", run_root, memfolio_unit_atomic=True
    )
    checkpoint.create(1, 1, "independent")
    resumed = _build_evaluator(tmp_path, run_root, [unit], checkpoint, resume=True)
    resumed.run_scoped_output = True
    resumed._memory_snapshot_root = lambda: run_dir
    assert resumed._select_memory_snapshot_run(
        require_complete=False, resume_current=True
    ) == run_dir
    assert resumed._memory_snapshot_manifest["status"] == "complete"
    resumed.execution_stage = "all"
    resumed.result_collector = ResultCollector()
    resumed.prompt_protocol = "type_aware"
    resumed.retrieval_only = False
    resumed._api_failures = []
    resumed._api_failure_duration_seconds = 0.0
    resumed._embedding_reindex_records = []
    resumed.dataset_config.evaluation_interval = 1
    resumed._evaluate_unit_queries = lambda _unit, total_memory_time: [
        MetricResult(
            query.query_id, query.query_type, 1.0, True,
            "the answer", "the answer", question=query.question,
        )
    ]

    results = resumed._evaluate_unit_with_checkpoint(unit)
    assert resumed.agent_manager.commit_order == []
    assert resumed.agent_manager.import_order == [1]
    assert [result.query_id for result in results] == ["q1"]
    resumed.aggregator.add_result(results[0])
    resumed.result_collector.add_result(results[0], 1)
    resumed._build_metrics_report = lambda: {
        "memory_size": {}, "feature_configuration": {},
    }
    resumed._stage_usage_report = lambda _usage: {}
    resumed._retry_failure_duration = lambda _usage: 0.0
    report = resumed._build_report(datetime.now(), datetime.now(), 0.0)
    assert report.metadata["evaluation_coverage"]["executed_queries"] == 1
    assert report.metadata["evaluation_coverage"]["omitted_queries"] == 0


def test_memfolio_partial_unit_failure_aborts_without_committing_usage(
    tmp_path: Path,
):
    manager = MedMemoryBenchCheckpointManager(
        "memfolio",
        "fake",
        tmp_path,
        memfolio_unit_atomic=True,
    )
    manager.create(1, 1, "independent")
    first_session = _unit(1, "uid-a").sessions_to_inject[0]
    second_session = _unit(2, "uid-b").sessions_to_inject[0]
    failure_unit = EvaluationUnit(
        unit_id=1,
        context_id=1,
        sessions_to_inject=[first_session, second_session],
        queries_to_evaluate=[],
    )
    next_unit = _unit(3, "uid-c")
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(method_name="memfolio")
    evaluator.dry_run = False
    evaluator._checkpoint_manager = manager
    evaluator._memory_build_logs = []
    evaluator._log = lambda *args, **kwargs: None
    evaluator._validate_unit_source_integrity = lambda unit: {}
    evaluator._restore_completed_unit_for_resume = lambda unit: None
    evaluator._start_memory_progress = lambda total: None
    evaluator._advance_memory_progress = lambda: None
    evaluator._finish_memory_progress = lambda: None
    commits = []

    class _StagedManager:
        def supports_staged_memory(self):
            return True

        def prepare_memory_sessions(self, **kwargs):
            return [
                SimpleNamespace(session={
                    "source_session_id": session.source_uid,
                    "source_session_index": index,
                    "text": session.content,
                })
                for index, session in enumerate(failure_unit.sessions_to_inject)
            ]

        def commit_prepared_memory(self, prepared, **kwargs):
            uid = prepared[0].session["source_session_id"]
            commits.append(uid)
            if len(commits) == 2:
                raise RuntimeError("injected mid-unit failure")
            get_usage_tracker().set_phase("memorize")
            get_usage_tracker().record(LLMResponse("ok", input_tokens=5, output_tokens=2))
            return MemoryBuildResult(success=True, method="memfolio", time_cost=0.1)

    evaluator.agent_manager = _StagedManager()
    evaluator.prompt_manager = SimpleNamespace(format_memorize=lambda **kwargs: kwargs["context"])
    visited = []
    try:
        for unit in [failure_unit, next_unit]:
            visited.append(unit.unit_id)
            evaluator._evaluate_unit_with_checkpoint(unit)
    except RuntimeError as error:
        assert "failed before snapshot commit" in str(error)
    else:
        pytest.fail("the failed MemFolio unit should abort the run")

    assert visited == [1]
    assert commits == ["uid-a", "uid-b"]
    assert manager.get_completed_memory_builds() == []
    assert manager.get_usage_ledger() == []


def test_memfolio_resume_rebuilds_failed_unit_from_last_committed_snapshot(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    units = _three_memory_units()
    for unit in units:
        unit.queries_to_evaluate = [
            SimpleNamespace(
                query_id=f"q{unit.unit_id}", query_type="exact",
                question=f"question-{unit.unit_id}", metadata={},
            )
        ]

    interrupted_root = tmp_path / "interrupted"
    checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", interrupted_root, memfolio_unit_atomic=True
    )
    checkpoint.create(1, 3, "independent")
    first = _build_evaluator(
        tmp_path, interrupted_root, units, checkpoint, fail_uid="uid-d"
    )
    first._api_failures = []
    first._api_failure_duration_seconds = 0.0
    first._api_failure_lock = threading.Lock()
    first._write_memory_snapshot_manifest()
    get_usage_tracker().reset()
    visited_before_failure = []
    with pytest.raises(RuntimeError, match="failed before snapshot commit"):
        for unit in units:
            visited_before_failure.append(unit.unit_id)
            first._evaluate_unit_with_checkpoint(unit)
    first._record_api_failure(
        "memory_build",
        {"error_type": "InjectedBuildError", "error_message": "transient failure"},
        failure_duration_seconds=0.2,
        query_id="q1",
        affected_query_ids=["q1"],
        context_id=1,
        unit_id=1,
    )

    assert visited_before_failure == [0, 1]
    assert first.agent_manager.commit_order == ["uid-a", "uid-b", "uid-c", "uid-d"]
    assert [item["unit_id"] for item in first._memory_snapshot_manifest["snapshots"]] == [0]
    partial_uids = {
        episode.source_session_id
        for episode in first.agent_manager.store.episodes.values()
    }
    assert partial_uids == {"uid-a", "uid-b", "uid-c"}

    assert not first._memory_snapshot_path(units[2]).exists()
    resumed_checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", interrupted_root, memfolio_unit_atomic=True
    )
    assert resumed_checkpoint.load() is not None
    resumed = _build_evaluator(
        tmp_path, interrupted_root, units, resumed_checkpoint, resume=True
    )
    resumed._memory_snapshot_manifest = json.loads(
        resumed._memory_snapshot_manifest_path().read_text(encoding="utf-8")
    )

    # Replaying the committed prefix restores unit 0 first; units 1 and 2 then
    # resume from that state and inject every remaining source exactly once.
    get_usage_tracker().reset()
    for unit in units:
        resumed._evaluate_unit_with_checkpoint(unit)
    assert resumed.agent_manager.commit_order == ["uid-c", "uid-d", "uid-e", "uid-f"]
    final_payload = resumed._read_memory_snapshot(units[2])
    assert final_payload is not None
    restored_uids = {
        episode.source_session_id
        for episode in MemFolioStore.from_export(
            final_payload["memory_state"]
        ).episodes.values()
    }
    assert restored_uids == {"uid-a", "uid-b", "uid-c", "uid-d", "uid-e", "uid-f"}

    clean_root = tmp_path / "clean"
    clean_checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", clean_root, memfolio_unit_atomic=True
    )
    clean_checkpoint.create(1, 0, "independent")
    clean = _build_evaluator(tmp_path, clean_root, units, clean_checkpoint)
    clean._write_memory_snapshot_manifest()
    get_usage_tracker().reset()
    for unit in units:
        clean._evaluate_unit_with_checkpoint(unit)
    clean_payload = clean._read_memory_snapshot(units[2])
    assert clean_payload is not None
    assert final_payload["memory_state_sha256"] == clean_payload["memory_state_sha256"]
    assert len(resumed_checkpoint.get_completed_memory_builds()) == 3
    assert len(clean_checkpoint.get_completed_memory_builds()) == 3
    resumed_tokens = resumed._memfolio_committed_usage()["memorize_phase"]["input_tokens"]
    clean_tokens = clean._memfolio_committed_usage()["memorize_phase"]["input_tokens"]
    assert resumed_tokens == clean_tokens == 30

    resumed.execution_stage = "all"
    resumed.result_collector = ResultCollector()
    resumed.prompt_protocol = "type_aware"
    resumed.retrieval_only = False
    resumed._api_failures = resumed_checkpoint.get_api_failures()
    resumed._api_failure_duration_seconds = 0.2
    resumed._embedding_reindex_records = []
    resumed.dataset_config.evaluation_interval = 1
    resumed._build_metrics_report = lambda: {
        "memory_size": {}, "feature_configuration": {},
    }
    resumed._stage_usage_report = lambda _usage: {}
    resumed._retry_failure_duration = lambda _usage: 0.0
    for unit in units:
        result = MetricResult(
            f"q{unit.unit_id}", "exact", 1.0, True,
            "answer", "answer", question=f"question-{unit.unit_id}",
        )
        resumed.aggregator.add_result(result)
        resumed.result_collector.add_result(result, 1)
    report = resumed._build_report(datetime.now(), datetime.now(), 0.0)
    coverage = report.metadata["evaluation_coverage"]
    assert coverage["expected_queries"] == 3
    assert coverage["executed_queries"] == 3
    assert coverage["scored_queries"] == 3
    assert coverage["unscored_queries"] == 0
    assert coverage["api_failed_queries"] == 0
    assert coverage["complete"] is True
    assert len(report.metadata["operational_api_failures"]) == 1
    assert not any(
        row["operation_id"].startswith("failure:")
        for row in resumed_checkpoint.get_usage_ledger()
    )


@pytest.mark.parametrize("boundary", ["before_manifest", "after_manifest"])
def test_memfolio_snapshot_commit_crash_recovers_and_continues(
    tmp_path: Path, monkeypatch, boundary: str
):
    _patch_snapshot_config(monkeypatch)
    units = _three_memory_units()
    run_root = tmp_path / boundary
    checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", run_root, memfolio_unit_atomic=True
    )
    checkpoint.create(1, 0, "independent")
    first = _build_evaluator(tmp_path, run_root, units, checkpoint)
    first._write_memory_snapshot_manifest()
    publish_manifest = first._write_memory_snapshot_manifest

    def crash_at_unit_one_manifest():
        unit_ids = {
            record.get("unit_id")
            for record in first._memory_snapshot_manifest["snapshots"]
        }
        if 1 in unit_ids:
            if boundary == "after_manifest":
                publish_manifest()
            raise RuntimeError(f"injected crash {boundary}")
        publish_manifest()

    first._write_memory_snapshot_manifest = crash_at_unit_one_manifest
    visited = []
    get_usage_tracker().reset()
    with pytest.raises(RuntimeError, match=f"injected crash {boundary}"):
        for unit in units:
            visited.append(unit.unit_id)
            first._evaluate_unit_with_checkpoint(unit)
    assert visited == [0, 1]
    assert first._memory_snapshot_path(units[2]).exists() is False

    disk_manifest = json.loads(
        (run_root / "memory" / "manifest.json").read_text(encoding="utf-8")
    )
    committed_ids = [record["unit_id"] for record in disk_manifest["snapshots"]]
    assert committed_ids == ([0] if boundary == "before_manifest" else [0, 1])

    resumed_checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", run_root, memfolio_unit_atomic=True
    )
    assert resumed_checkpoint.load() is not None
    resumed = _build_evaluator(
        tmp_path, run_root, units, resumed_checkpoint, resume=True
    )
    resumed._memory_snapshot_manifest = disk_manifest
    if boundary == "before_manifest":
        assert resumed._read_memory_snapshot(units[1]) is None
    else:
        assert resumed._read_memory_snapshot(units[1]) is not None
    get_usage_tracker().reset()
    for unit in units:
        resumed._evaluate_unit_with_checkpoint(unit)
    assert resumed.agent_manager.commit_order == (
        ["uid-c", "uid-d", "uid-e", "uid-f"]
        if boundary == "before_manifest"
        else ["uid-e", "uid-f"]
    )
    resumed._complete_memory_snapshot_manifest()
    assert resumed._memory_snapshot_manifest["status"] == "complete"


class _QueryAgent:
    def __init__(self, *, fail_prepare: bool = False):
        self.prepares = 0
        self.answers = 0
        self.fail_prepare = fail_prepare

    def prepare_query(self, **kwargs):
        self.prepares += 1
        if self.fail_prepare:
            raise LLMAPIError("terminal preparation failure")
        tracker = get_usage_tracker()
        tracker.set_phase("query")
        tracker.record(LLMResponse("plan", input_tokens=7, output_tokens=2))
        return {"messages": [{"role": "user", "content": kwargs["message"]}]}

    def answer_prepared_query(self, staged_query):
        self.answers += 1
        tracker = get_usage_tracker()
        tracker.set_phase("query")
        tracker.record(LLMResponse("answer", input_tokens=11, output_tokens=4))
        return {
            "output": "the answer",
            "query_time": 0.5,
            "retrieved_memories": [{"memory_id": "m1", "memory": "evidence"}],
            "retrieved_count": 1,
        }


class _QueryMetrics:
    def __init__(self, *, fail_once: bool = False):
        self.fail_once = fail_once

    def compute(self, **kwargs):
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("interrupted before result commit")
        get_usage_tracker().record(LLMResponse("judge", input_tokens=3, output_tokens=1))
        return MetricResult(
            query_id=kwargs["query_id"],
            query_type=kwargs["query_type"],
            score=1.0,
            is_correct=True,
            model_output=kwargs["model_output"],
            expected_answer=", ".join(kwargs["expected_answers"]),
            question=kwargs["question"],
            details={},
        )


def _query_evaluator(
    tmp_path: Path,
    *,
    agent=None,
    metrics=None,
    query_ids=None,
    checkpoint_manager=None,
):
    query_ids = list(query_ids or ["q1"])
    queries = [
        MedQuery(
            query_id=query_id,
            question=f"What happened in {query_id}?",
            query_type="exact",
            expected_answers=["the answer"],
        )
        for query_id in query_ids
    ]
    unit = EvaluationUnit(
        unit_id=0,
        context_id=1,
        sessions_to_inject=[],
        queries_to_evaluate=queries,
    )
    manager = checkpoint_manager or MedMemoryBenchCheckpointManager(
        "memfolio", "fake", tmp_path,
        memfolio_unit_atomic=True, result_journal_only=True,
    )
    if checkpoint_manager is None:
        manager.create(1, len(queries), "independent")
    manager.set_query_order([unit])
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.method_config = SimpleNamespace(
        method_name="memfolio",
        model=SimpleNamespace(provider="fake", name="fake"),
    )
    evaluator.batch_api = False
    evaluator.dry_run = False
    evaluator.retrieval_only = False
    evaluator._checkpoint_manager = manager
    evaluator.agent_manager = agent or _QueryAgent()
    evaluator.metrics_calculator = metrics or _QueryMetrics()
    evaluator._format_query_prompt = lambda **kwargs: kwargs["question"]
    evaluator._answer_query_kwargs = lambda query: {}
    evaluator._query_artifact_references = lambda **kwargs: {}
    evaluator._session_retrieval_quality = lambda *args, **kwargs: None
    evaluator._log = lambda *args, **kwargs: None
    evaluator._api_failures = []
    evaluator._api_failure_duration_seconds = 0.0
    evaluator._api_failure_lock = threading.Lock()
    evaluator._evaluation_units = [unit]
    evaluator.aggregator = MetricsAggregator()
    evaluator.result_collector = ResultCollector()
    evaluator._source_memory_build_logs = []
    evaluator._memory_build_logs = []
    return evaluator, manager, evaluator.agent_manager, queries[0], unit


def test_memfolio_realtime_query_reruns_before_result_commit_and_reuses_after(
    tmp_path: Path,
):
    get_usage_tracker().reset()
    evaluator, manager, agent, query, unit = _query_evaluator(
        tmp_path, metrics=_QueryMetrics(fail_once=True)
    )
    with pytest.raises(RuntimeError, match="before result commit"):
        evaluator._evaluate_query_staged(query, 1, unit_id=0)
    assert manager.get_query_states() == {}
    assert manager.get_completed_results() == {}
    assert manager.get_usage_ledger() == []
    assert not manager.query_state_path.exists()

    resumed_manager = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", tmp_path,
        memfolio_unit_atomic=True,
        result_journal_only=True,
    )
    assert resumed_manager.load() is not None
    evaluator._checkpoint_manager = resumed_manager
    result = evaluator._evaluate_query_staged(query, 1, unit_id=0)
    resumed_manager.mark_query_completed("q1", result.to_dict(), persona_id=1)
    assert (agent.prepares, agent.answers) == (2, 2)

    after_commit = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", tmp_path,
        memfolio_unit_atomic=True,
        result_journal_only=True,
    )
    assert after_commit.load() is not None
    assert after_commit.is_query_completed("q1", persona_id=1)
    prior_call_counts = (agent.prepares, agent.answers)
    if not after_commit.is_query_completed("q1", persona_id=1):
        evaluator._evaluate_query_staged(query, 1, unit_id=0)
    assert (agent.prepares, agent.answers) == prior_call_counts
    assert after_commit.get_query_states() == {}
    assert after_commit.get_usage_ledger() == []
    assert not after_commit.query_state_path.exists()
    rows = [
        json.loads(line)
        for line in after_commit.result_journal_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1


def test_memfolio_repeated_resume_matches_clean_query_results_and_usage(
    tmp_path: Path,
):
    query_ids = ["q1", "q2", "q3"]

    def run_pass(root: Path, *, manager=None, query_limit=None):
        get_usage_tracker().reset()
        evaluator, checkpoint, agent, _, unit = _query_evaluator(
            root,
            query_ids=query_ids,
            checkpoint_manager=manager,
        )
        evaluator._load_checkpoint_results()
        pending = [
            query for query in unit.queries_to_evaluate
            if not checkpoint.is_query_completed(query.query_id, persona_id=1)
        ]
        for query in pending[:query_limit]:
            result = evaluator._evaluate_query_staged(query, 1, unit_id=0)
            checkpoint.mark_query_completed(
                query.query_id, result.to_dict(), persona_id=1
            )
            evaluator.aggregator.add_result(result)
            evaluator.result_collector.add_result(result, 1)
        return evaluator, checkpoint, agent

    clean, clean_checkpoint, _ = run_pass(tmp_path / "clean")
    resumed_root = tmp_path / "repeated-resume"
    first, _, first_agent = run_pass(resumed_root, query_limit=1)
    assert first_agent.answers == 1

    second_manager = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", resumed_root,
        memfolio_unit_atomic=True, result_journal_only=True,
    )
    assert second_manager.load() is not None
    second, _, second_agent = run_pass(
        resumed_root, manager=second_manager, query_limit=1
    )
    assert second_agent.answers == 1

    third_manager = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", resumed_root,
        memfolio_unit_atomic=True, result_journal_only=True,
    )
    assert third_manager.load() is not None
    final, final_checkpoint, final_agent = run_pass(
        resumed_root, manager=third_manager
    )
    assert final_agent.answers == 1
    assert [result.query_id for result in final.aggregator.results] == query_ids
    final_results = final_checkpoint.get_completed_results()[1]
    clean_results = clean_checkpoint.get_completed_results()[1]

    def without_timing(value):
        if isinstance(value, dict):
            return {
                key: without_timing(item)
                for key, item in value.items()
                if key not in {"wall_time", "total_latency", "avg_latency"}
            }
        if isinstance(value, list):
            return [without_timing(item) for item in value]
        return value

    def differences(left, right, prefix=""):
        if isinstance(left, dict) and isinstance(right, dict):
            return [
                difference
                for key in left.keys() | right.keys()
                for difference in differences(
                    left.get(key), right.get(key), f"{prefix}.{key}"
                )
            ]
        if left != right:
            return [(prefix, left, right)]
        return []

    for final_result, clean_result in zip(final_results, clean_results):
        assert not differences(
            without_timing(final_result), without_timing(clean_result)
        )
    assert without_timing(final._memfolio_committed_usage()) == without_timing(
        clean._memfolio_committed_usage()
    )
    assert final._memfolio_committed_usage()["total"]["input_tokens"] == 63
    assert final_checkpoint.get_usage_ledger() == []


def test_memfolio_repeated_memory_and_query_resume_matches_clean_run(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    monkeypatch.setattr(time, "perf_counter", lambda: 0.0)
    query_ids = ["q1", "q2"]
    units = _three_memory_units()
    units[2].queries_to_evaluate = [
        MedQuery(
            query_id=query_id,
            question=f"What happened in {query_id}?",
            query_type="exact",
            expected_answers=["the answer"],
        )
        for query_id in query_ids
    ]

    def new_checkpoint(root: Path, *, create: bool = False):
        manager = MedMemoryBenchCheckpointManager(
            "memfolio",
            "fake",
            root,
            memfolio_unit_atomic=True,
            result_journal_only=True,
        )
        if create:
            manager.create(1, len(query_ids), "independent")
        else:
            assert manager.load() is not None
        manager.set_query_order(units)
        return manager

    def memory_evaluator(root, manager, *, fail_uid=None, resume=False):
        evaluator = _build_evaluator(
            tmp_path,
            root,
            units,
            manager,
            fail_uid=fail_uid,
            resume=resume,
        )
        if resume:
            evaluator._memory_snapshot_manifest = json.loads(
                (root / "memory" / "manifest.json").read_text(encoding="utf-8")
            )
        else:
            evaluator._write_memory_snapshot_manifest()
        return evaluator

    def build_units(evaluator):
        for unit in units:
            evaluator._evaluate_unit_with_checkpoint(unit)

    interrupted_root = tmp_path / "repeated-memory-query-resume"
    first_manager = new_checkpoint(interrupted_root, create=True)
    first = memory_evaluator(
        interrupted_root, first_manager, fail_uid="uid-d"
    )
    get_usage_tracker().reset()
    with pytest.raises(RuntimeError, match="failed before snapshot commit"):
        build_units(first)
    assert [item["unit_id"] for item in first._memory_snapshot_manifest["snapshots"]] == [0]

    second_manager = new_checkpoint(interrupted_root)
    second = memory_evaluator(
        interrupted_root,
        second_manager,
        fail_uid="uid-f",
        resume=True,
    )
    get_usage_tracker().reset()
    with pytest.raises(RuntimeError, match="failed before snapshot commit"):
        build_units(second)
    assert [item["unit_id"] for item in second._memory_snapshot_manifest["snapshots"]] == [0, 1]
    assert second.agent_manager.commit_order == [
        "uid-c", "uid-d", "uid-e", "uid-f"
    ]

    third_manager = new_checkpoint(interrupted_root)
    third = memory_evaluator(interrupted_root, third_manager, resume=True)
    get_usage_tracker().reset()
    build_units(third)
    third._complete_memory_snapshot_manifest()
    resumed_memory = third._read_memory_snapshot(units[2])
    assert resumed_memory is not None
    assert third.agent_manager.commit_order == ["uid-e", "uid-f"]

    class _FailSecondQueryMetrics(_QueryMetrics):
        def __init__(self):
            super().__init__()
            self.fail_q2 = True

        def compute(self, **kwargs):
            if kwargs["query_id"] == "q2" and self.fail_q2:
                self.fail_q2 = False
                raise RuntimeError("injected crash before q2 result commit")
            return super().compute(**kwargs)

    def query_evaluator(root, manager, *, metrics):
        evaluator, _, agent, _, unit = _query_evaluator(
            root,
            query_ids=query_ids,
            agent=_QueryAgent(),
            metrics=metrics,
            checkpoint_manager=manager,
        )
        manager.set_query_order(units)
        evaluator._load_checkpoint_results()
        return evaluator, agent, unit.queries_to_evaluate

    def evaluate_pending(evaluator, manager, queries):
        for query in queries:
            if manager.is_query_completed(query.query_id, persona_id=1):
                continue
            result = evaluator._evaluate_query_staged(
                query,
                1,
                unit_id=2,
            )
            manager.mark_query_completed(
                query.query_id,
                result.to_dict(),
                persona_id=1,
            )
            evaluator.aggregator.add_result(result)
            evaluator.result_collector.add_result(result, 1)

    get_usage_tracker().reset()
    before_query_manager = new_checkpoint(interrupted_root)
    before_query, first_query_agent, pending_queries = query_evaluator(
        interrupted_root,
        before_query_manager,
        metrics=_FailSecondQueryMetrics(),
    )
    with pytest.raises(RuntimeError, match="before q2 result commit"):
        evaluate_pending(before_query, before_query_manager, pending_queries)
    assert before_query_manager.is_query_completed("q1", persona_id=1)
    assert not before_query_manager.is_query_completed("q2", persona_id=1)
    assert not before_query_manager.query_state_path.exists()
    assert before_query_manager.get_usage_ledger() == []
    assert first_query_agent.answers == 2

    resumed_query_manager = new_checkpoint(interrupted_root)
    resumed_query, resumed_query_agent, pending_queries = query_evaluator(
        interrupted_root,
        resumed_query_manager,
        metrics=_QueryMetrics(),
    )
    evaluate_pending(resumed_query, resumed_query_manager, pending_queries)
    resumed_query_manager.flush_query_progress(force=True)
    assert resumed_query_agent.answers == 1
    assert [item.query_id for item in resumed_query.aggregator.results] == query_ids

    clean_root = tmp_path / "clean-memory-query-run"
    clean_manager = new_checkpoint(clean_root, create=True)
    clean = memory_evaluator(clean_root, clean_manager)
    get_usage_tracker().reset()
    build_units(clean)
    clean._complete_memory_snapshot_manifest()
    clean_memory = clean._read_memory_snapshot(units[2])
    assert clean_memory is not None
    assert resumed_memory["memory_state_sha256"] == clean_memory["memory_state_sha256"]
    assert MemFolioStore.from_export(resumed_memory["memory_state"]).export() == (
        MemFolioStore.from_export(clean_memory["memory_state"]).export()
    )

    clean_query, _, clean_queries = query_evaluator(
        clean_root,
        clean_manager,
        metrics=_QueryMetrics(),
    )
    evaluate_pending(clean_query, clean_manager, clean_queries)
    clean_manager.flush_query_progress(force=True)
    clean_results = clean_manager.get_completed_results()[1]
    resumed_results = resumed_query_manager.get_completed_results()[1]
    assert resumed_results == clean_results
    assert resumed_query._memfolio_committed_usage() == (
        clean_query._memfolio_committed_usage()
    )
    assert resumed_query_manager.get_usage_ledger() == []


def test_memfolio_failed_result_fsync_does_not_save_compact_completion(
    tmp_path: Path,
):
    manager = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", tmp_path,
        memfolio_unit_atomic=True,
        result_journal_only=True,
    )
    manager.create(1, 1, "independent")
    result = MetricResult("q1", "exact", None, None, "", "answer").to_dict()
    manager._append_result_journal = lambda: (_ for _ in ()).throw(
        OSError("injected result journal fsync failure")
    )
    with pytest.raises(OSError, match="fsync failure"):
        manager.mark_query_completed("q1", result, persona_id=1)
    assert manager._checkpoint.completed_results == {}

    # Evaluator error handling saves runtime metadata even when query commit
    # failed; that save must not promote the uncommitted result.
    with pytest.raises(OSError, match="fsync failure"):
        manager.set_accumulated_runtime(1.0)
    resumed = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", tmp_path,
        memfolio_unit_atomic=True,
        result_journal_only=True,
    )
    assert resumed.load() is not None
    assert not resumed.is_query_completed("q1", persona_id=1)
    assert resumed.get_completed_results() == {}


def test_memfolio_crash_after_result_journal_fsync_recovers_exactly_once(
    tmp_path: Path,
):
    manager = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", tmp_path,
        memfolio_unit_atomic=True,
        result_journal_only=True,
    )
    manager.create(1, 1, "independent")
    result = MetricResult(
        "q1", "exact", 1.0, True, "answer", "answer",
        details={"execution_usage": {"answer": {"input_tokens": 7}}},
    ).to_dict()
    append_and_crash = manager._append_result_journal

    def crash_after_durable_append():
        append_and_crash()
        raise RuntimeError("crash after result journal fsync")

    manager._append_result_journal = crash_after_durable_append
    with pytest.raises(RuntimeError, match="after result journal fsync"):
        manager.mark_query_completed("q1", result, persona_id=1)
    assert manager._checkpoint.completed_query_count == 0
    assert len(manager.result_journal_path.read_text().splitlines()) == 1

    resumed = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", tmp_path,
        memfolio_unit_atomic=True,
        result_journal_only=True,
    )
    assert resumed.load() is not None
    assert resumed.is_query_completed("q1", persona_id=1)
    assert resumed.get_completed_results()[1] == [result]
    resumed.mark_query_completed("q1", result, persona_id=1)
    assert len(resumed.result_journal_path.read_text().splitlines()) == 1


def test_memfolio_terminal_query_failure_is_committed_unscored_result(
    tmp_path: Path, monkeypatch
):
    get_usage_tracker().reset()
    evaluator, manager, _, query, _ = _query_evaluator(
        tmp_path, agent=_QueryAgent(fail_prepare=True)
    )
    result = evaluator._evaluate_query_staged(query, 1, unit_id=0)
    assert result.score is None
    assert result.is_correct is None
    assert result.details["evaluation_status"] == "failed"
    assert result.details["failure"]["stage"] == "preparation"
    manager.mark_query_completed("q1", result.to_dict(), persona_id=1)
    restored = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", tmp_path,
        memfolio_unit_atomic=True,
        result_journal_only=True,
    )
    assert restored.load() is not None
    assert restored.is_query_completed("q1", persona_id=1)
    assert restored.get_completed_results()[1][0]["details"]["evaluation_status"] == "failed"

    evaluator.aggregator.add_result(result)
    evaluator.result_collector.add_result(result, 1)
    evaluator.dataset_config = SimpleNamespace(
        dataset_name="medmemorybench",
        evaluation_mode="independent",
        evaluation_interval=1,
        raw_config={},
    )
    evaluator.method_config.raw_config = {}
    evaluator.execution_stage = "all"
    evaluator.prompt_protocol = "type_aware"
    evaluator._embedding_reindex_records = []
    evaluator._summarize_memory_builds = lambda: {}
    evaluator._build_metrics_report = lambda: {
        "memory_size": {}, "feature_configuration": {}, "totals": {},
    }
    evaluator._ledger_usage_report = lambda: {}
    evaluator._memfolio_committed_usage = lambda: {}
    evaluator._stage_usage_report = lambda _usage: {}
    evaluator._retry_failure_duration = lambda _usage: 0.0
    api_config = SimpleNamespace(
        get_judge_provider=lambda: "fake",
        get_judge_model=lambda: "fake",
        judge_temperature=0.0,
        judge_reasoning_effort=None,
        judge_client_max_tokens=100,
        judge_max_tokens=100,
        judge_mcd_max_tokens=100,
    )
    monkeypatch.setattr(
        "benchmarks.medmemorybench.evaluator.get_api_config",
        lambda: api_config,
    )
    report = evaluator._build_report(datetime.now(), datetime.now(), 0.0)
    coverage = report.metadata["evaluation_coverage"]
    assert coverage["expected_queries"] == 1
    assert coverage["executed_queries"] == 1
    assert coverage["scored_queries"] == 0
    assert coverage["unscored_queries"] == 1
    assert coverage["failed_queries"] == 1
    assert coverage["complete"] is False


def test_memfolio_terminal_judge_failure_is_committed_with_answer_usage(
    tmp_path: Path,
):
    get_usage_tracker().reset()

    class _FailedJudge:
        def compute(self, **kwargs):
            raise LLMAPIError("terminal judge failure")

    evaluator, manager, _, query, _ = _query_evaluator(
        tmp_path, metrics=_FailedJudge()
    )
    result = evaluator._evaluate_query_staged(query, 1, unit_id=0)
    assert result.model_output == "the answer"
    assert result.score is None and result.is_correct is None
    assert result.details["evaluation_status"] == "failed"
    assert result.details["failure"]["stage"] == "judge"
    assert result.details["execution_usage"]["answer"]["query_phase"]["input_tokens"] == 11
    manager.mark_query_completed("q1", result.to_dict(), persona_id=1)
    assert manager.is_query_completed("q1", persona_id=1)
    assert manager.get_query_states() == {}


def _batch_query_evaluator(tmp_path: Path, *, prepare_error=None, answer_status=""):
    evaluator, manager, _, query, unit = _query_evaluator(tmp_path)
    evaluator.method_config.model.temperature = 0.0
    evaluator.method_config.model.max_tokens = 128
    evaluator.method_config.model.max_completion_tokens = 128

    class BatchClient:
        def __init__(self):
            self.calls = []

        def get_saved_requests(self, _stage):
            return []

        def run_stage(self, stage, requests):
            self.calls.append((stage, requests))
            return {
                request.request_id: SimpleNamespace(
                    content="the answer",
                    status=answer_status,
                    input_tokens=8,
                    output_tokens=2,
                )
                for request in requests
            }

    class BatchAgent:
        def prepare_batch_query(self, message, **_kwargs):
            if prepare_error is not None:
                raise prepare_error
            return {
                "messages": [{"role": "user", "content": message}],
                "retrieved_memories": [{"memory_id": "m1"}],
                "retrieved_count": 1,
            }

        def finalize_batch_query(self, prepared, content, **_kwargs):
            return SimpleNamespace(
                output=content,
                query_time=0.25,
                retrieved_memories=prepared["retrieved_memories"],
                retrieved_count=prepared["retrieved_count"],
            )

    batch_client = BatchClient()
    evaluator.batch_api = True
    evaluator.query_workers = 1
    evaluator.agent_manager = BatchAgent()
    evaluator._batch_client = batch_client
    evaluator._get_batch_client = lambda: batch_client
    evaluator._query_unit_batch_stage = lambda *args, **kwargs: "query-unit-1-0"
    evaluator._query_batch_request_identity = lambda *args, **kwargs: ("request-q1", None)
    evaluator._run_api_call = lambda operation, *args, **kwargs: operation(*args, **kwargs)
    evaluator._score_agent_response = lambda *args, **kwargs: MetricResult(
        "q1", "exact", 1.0, True, "the answer", "the answer"
    )
    evaluator._query_artifact_references = lambda **_kwargs: {}
    evaluator._deferred_judges = []
    evaluator._pending_batch_queries = []
    return evaluator, manager, batch_client, query, unit


def test_memfolio_batch_preparation_failure_returns_committable_result(
    tmp_path: Path,
):
    evaluator, manager, batch_client, query, unit = _batch_query_evaluator(
        tmp_path, prepare_error=LLMAPIError("terminal batch preparation failure")
    )

    results = evaluator._evaluate_batch_queries(unit, memory_time_per_query=0.5)

    assert len(results) == 1
    assert results[0].query_id == query.query_id
    assert results[0].score is None
    assert results[0].details["evaluation_status"] == "failed"
    assert results[0].details["failure"]["stage"] == "query_preparation"
    assert batch_client.calls == []
    manager.mark_query_completed(query.query_id, results[0].to_dict(), persona_id=1)
    assert manager.is_query_completed(query.query_id, persona_id=1)


def test_memfolio_batch_answer_failure_returns_committable_result(
    tmp_path: Path,
):
    evaluator, manager, batch_client, query, unit = _batch_query_evaluator(
        tmp_path, answer_status="terminal answer failure"
    )

    results = evaluator._evaluate_batch_queries(unit, memory_time_per_query=0.5)

    assert len(results) == 1
    assert results[0].score is None
    assert results[0].details["evaluation_status"] == "failed"
    assert results[0].details["failure"]["stage"] == "answer_batch"
    assert results[0].details["execution_usage"]["answer"]["failed_attempts"] == 1
    assert len(batch_client.calls) == 1
    manager.mark_query_completed(query.query_id, results[0].to_dict(), persona_id=1)
    assert manager.is_query_completed(query.query_id, persona_id=1)


def test_memfolio_batch_judge_failure_returns_committable_result(
    tmp_path: Path,
):
    evaluator, manager, _, query, unit = _batch_query_evaluator(tmp_path)
    evaluator._score_agent_response = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        LLMAPIError("terminal batch judge failure")
    )

    results = evaluator._evaluate_batch_queries(unit, memory_time_per_query=0.5)

    assert len(results) == 1
    assert results[0].score is None
    assert results[0].model_output == "the answer"
    assert results[0].details["evaluation_status"] == "failed"
    assert results[0].details["failure"]["stage"] == "judge"
    assert results[0].details["execution_usage"]["answer"]["input_tokens"] == 8
    manager.mark_query_completed(query.query_id, results[0].to_dict(), persona_id=1)
    assert manager.is_query_completed(query.query_id, persona_id=1)


def test_memfolio_combined_batch_preparation_failure_is_committed_unscored(
    tmp_path: Path,
):
    evaluator, manager, batch_client, query, unit = _batch_query_evaluator(
        tmp_path, prepare_error=LLMAPIError("terminal combined preparation failure")
    )
    evaluator._record_api_failure = lambda *args, **kwargs: None

    evaluator._prepare_combined_batch_queries(unit, memory_time_per_query=0.5)
    finalized = evaluator._complete_combined_batch_queries()

    assert len(finalized) == 1
    result = finalized[0]["result"]
    assert finalized[0]["persona_id"] == 1
    assert result.query_id == query.query_id
    assert result.score is None
    assert result.details["failure"]["stage"] == "query_preparation"
    assert batch_client.calls == []
    manager.mark_query_completed(query.query_id, result.to_dict(), persona_id=1)
    assert manager.is_query_completed(query.query_id, persona_id=1)


def test_memfolio_retrieval_only_query_commits_usage_with_final_result(
    tmp_path: Path,
):
    get_usage_tracker().reset()
    evaluator, manager, _, query, _ = _query_evaluator(tmp_path)
    evaluator.retrieval_only = True

    class _RetrievalAgent:
        def retrieve_query(self, **kwargs):
            tracker = get_usage_tracker()
            tracker.set_phase("query")
            tracker.record(LLMResponse("retrieval", input_tokens=9, output_tokens=0))
            return {
                "retrieved_memories": [{"memory_id": "m1", "memory": "evidence"}],
                "retrieved_count": 1,
                "query_time": 0.2,
                "extra": {},
            }

    evaluator.agent_manager = _RetrievalAgent()
    result = evaluator._evaluate_retrieval_only(query, 1, unit_id=0)
    assert result.details["evaluation_status"] == "retrieval_only"
    assert result.details["execution_usage"]["query_retrieval"]["query_phase"]["input_tokens"] == 9
    manager.mark_query_completed("q1", result.to_dict(), persona_id=1)
    assert manager.get_query_states() == {}
    assert manager.get_usage_ledger() == []
    assert manager.is_query_completed("q1", persona_id=1)


def test_memfolio_report_usage_comes_from_committed_unit_and_results(
    tmp_path: Path,
):
    get_usage_tracker().reset()
    evaluator, _, agent, query, _ = _query_evaluator(tmp_path)
    result = evaluator._evaluate_query_staged(query, 1, unit_id=0)
    evaluator.aggregator = MetricsAggregator()
    evaluator.aggregator.add_result(result)
    evaluator._source_memory_build_logs = [{
        "context_id": 1,
        "unit_id": 0,
        "build_metrics": {
            "usage": {
                "memorize_phase": {"input_tokens": 5, "output_tokens": 1},
                "operations": {"memorize": {"memfolio.extract": {
                    "input_tokens": 5, "output_tokens": 1,
                }}},
            }
        },
    }]
    # This failed attempt is process-local and has no committed result row.
    get_usage_tracker().record(LLMResponse("uncommitted", input_tokens=999))
    usage = evaluator._memfolio_committed_usage()
    assert usage["memorize_phase"]["input_tokens"] == 5
    assert usage["query_phase"]["input_tokens"] == 18
    assert usage["judge_phase"]["input_tokens"] == 3
    assert usage["total"]["input_tokens"] == 26
    assert usage["total"]["input_tokens"] != 1025
    assert (agent.prepares, agent.answers) == (1, 1)


def test_memfolio_final_order_is_rebuilt_from_dataset_order():
    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator._evaluation_units = [
        EvaluationUnit(
            unit_id=0,
            context_id=1,
            sessions_to_inject=[],
            queries_to_evaluate=[
                SimpleNamespace(query_id=f"q{index}") for index in range(1, 6)
            ],
        )
    ]
    evaluator.aggregator = MetricsAggregator()
    evaluator.result_collector = ResultCollector()
    for query_id in ["q3", "q1", "q5", "q2", "q4"]:
        result = MetricResult(query_id, "exact", 1.0, True, "a", "a")
        evaluator.aggregator.add_result(result)
        evaluator.result_collector.add_result(result, 1)
    evaluator._canonicalize_final_result_order()
    assert [item.query_id for item in evaluator.aggregator.results] == [
        "q1", "q2", "q3", "q4", "q5"
    ]
    assert [item.query_id for item in evaluator.result_collector.get_all_results()] == [
        "q1", "q2", "q3", "q4", "q5"
    ]


def test_memfolio_parallel_result_order_survives_interrupted_resume(
    tmp_path: Path,
):
    from concurrent.futures import ThreadPoolExecutor

    unit = EvaluationUnit(
        unit_id=0,
        context_id=1,
        sessions_to_inject=[],
        queries_to_evaluate=[SimpleNamespace(query_id=f"q{index}") for index in range(1, 5)],
    )
    units = [unit]

    def new_manager(root: Path):
        manager = MedMemoryBenchCheckpointManager(
            "memfolio", "fake", root,
            memfolio_unit_atomic=True,
            result_journal_only=True,
        )
        if not manager.exists():
            manager.create(1, 4, "independent")
        else:
            assert manager.load() is not None
        manager.set_query_order(units)
        return manager

    def write_in_forced_order(manager, query_ids):
        gates = {query_id: threading.Event() for query_id in query_ids}

        def commit(query_id):
            assert gates[query_id].wait(timeout=5)
            manager.mark_query_completed(
                query_id,
                MetricResult(query_id, "exact", 1.0, True, query_id, query_id).to_dict(),
                persona_id=1,
            )

        with ThreadPoolExecutor(max_workers=len(query_ids)) as executor:
            futures = {
                query_id: executor.submit(commit, query_id)
                for query_id in query_ids
            }
            for query_id in query_ids:
                gates[query_id].set()
                futures[query_id].result()

    def restored_order(manager):
        evaluator = object.__new__(MedMemoryBenchEvaluator)
        evaluator._checkpoint_manager = manager
        evaluator._evaluation_units = units
        evaluator.method_config = SimpleNamespace(method_name="memfolio")
        evaluator.aggregator = MetricsAggregator()
        evaluator.result_collector = ResultCollector()
        evaluator._api_failures = []
        evaluator._api_failure_duration_seconds = 0.0
        evaluator._load_checkpoint_results()
        return [item.query_id for item in evaluator.aggregator.results]

    resumed_root = tmp_path / "resumed"
    first = new_manager(resumed_root)
    write_in_forced_order(first, ["q3", "q1"])
    first_rows = [
        json.loads(line)
        for line in first.result_journal_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["result"]["query_id"] for row in first_rows] == ["q3", "q1"]
    resumed = new_manager(resumed_root)
    write_in_forced_order(resumed, ["q4", "q2"])
    assert restored_order(resumed) == ["q1", "q2", "q3", "q4"]

    clean = new_manager(tmp_path / "clean")
    write_in_forced_order(clean, ["q1", "q2", "q3", "q4"])
    assert restored_order(clean) == restored_order(resumed)


def test_memfolio_realtime_queries_commit_as_futures_finish_and_resume_canonically(
    tmp_path: Path,
):
    queries = [SimpleNamespace(query_id=f"q{index}") for index in range(1, 4)]
    unit = EvaluationUnit(
        unit_id=0,
        context_id=1,
        sessions_to_inject=[],
        queries_to_evaluate=queries,
    )

    def new_manager():
        manager = MedMemoryBenchCheckpointManager(
            "memfolio", "fake", tmp_path,
            memfolio_unit_atomic=True,
            result_journal_only=True,
        )
        if manager.exists():
            assert manager.load() is not None
        else:
            manager.create(1, len(queries), "independent")
        manager.set_query_order([unit])
        return manager

    manager = new_manager()
    q3_committed = threading.Event()
    original_mark = manager.mark_query_completed

    def mark_and_signal(query_id, result_dict, persona_id=None):
        original_mark(query_id, result_dict, persona_id=persona_id)
        if query_id == "q3":
            q3_committed.set()

    manager.mark_query_completed = mark_and_signal
    started = threading.Barrier(3)
    first_calls = []

    def interrupted_query(query, context_id, **kwargs):
        first_calls.append(query.query_id)
        started.wait(timeout=5)
        if query.query_id == "q3":
            return MetricResult("q3", "exact", 1.0, True, "a", "a")
        assert q3_committed.wait(timeout=5)
        if query.query_id == "q2":
            raise RuntimeError("simulated interruption")
        return MetricResult("q1", "exact", 1.0, True, "a", "a")

    evaluator = object.__new__(MedMemoryBenchEvaluator)
    evaluator.query_workers = 3
    evaluator._checkpoint_manager = manager
    evaluator._log = lambda *args, **kwargs: None
    evaluator._supports_staged_queries = lambda: False
    evaluator._advance_query_progress = lambda *args, **kwargs: None
    evaluator._evaluate_query = interrupted_query
    with pytest.raises(RuntimeError, match="simulated interruption"):
        evaluator._evaluate_realtime_queries(
            queries,
            context_id=1,
            memory_time_per_query=0.0,
            unit_id=0,
            commit_completed_queries=True,
        )
    assert set(first_calls) == {"q1", "q2", "q3"}

    resumed = new_manager()
    assert resumed.is_query_completed("q1", persona_id=1)
    assert resumed.is_query_completed("q3", persona_id=1)
    assert not resumed.is_query_completed("q2", persona_id=1)
    remaining = [
        query for query in queries
        if not resumed.is_query_completed(query.query_id, persona_id=1)
    ]
    retry_calls = []

    def retry_query(query, context_id, **kwargs):
        retry_calls.append(query.query_id)
        return MetricResult(query.query_id, "exact", 1.0, True, "a", "a")

    evaluator._checkpoint_manager = resumed
    evaluator._evaluate_query = retry_query
    evaluator._evaluate_realtime_queries(
        remaining,
        context_id=1,
        memory_time_per_query=0.0,
        unit_id=0,
        commit_completed_queries=True,
    )
    assert retry_calls == ["q2"]

    restored = object.__new__(MedMemoryBenchEvaluator)
    restored._checkpoint_manager = resumed
    restored._evaluation_units = [unit]
    restored._get_evaluation_units = lambda: [unit]
    restored._uses_final_result_query_checkpoint = lambda: True
    restored.method_config = SimpleNamespace(method_name="memfolio")
    restored.aggregator = MetricsAggregator()
    restored.result_collector = ResultCollector()
    restored._api_failures = []
    restored._api_failure_duration_seconds = 0.0
    restored._source_memory_build_logs = []
    restored._resumed_usage = {}
    restored._load_checkpoint_results()
    assert [result.query_id for result in restored.aggregator.results] == [
        "q1", "q2", "q3"
    ]


def test_memfolio_append_copies_only_valid_prefix_and_preserves_source(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    units = [_unit(0), _unit(1), _unit(2)]
    source_root = tmp_path / "source"
    source_memory = source_root / "memory"
    source = _snapshot_evaluator(
        tmp_path, units, _store_for_uids(["src_p1_r0"]), run_dir=source_memory
    )
    source._memory_snapshot_manifest["build_id"] = "source-build"
    source._memory_snapshot_manifest["unit_ids"] = [0, 1, 2]
    source._write_memory_snapshot_manifest()
    source_snapshot_paths = []
    cumulative = []
    for unit in units:
        cumulative.append(unit.sessions_to_inject[0].source_uid)
        source.agent_manager.store = _store_for_uids(cumulative)
        source_snapshot_paths.append(_write_one_snapshot(source, unit))
    source._memory_snapshot_manifest["status"] = "complete"
    source._write_memory_snapshot_manifest()
    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_memory.iterdir()
        if path.is_file()
    }

    child_memory = tmp_path / "child" / "memory"
    child = _snapshot_evaluator(
        tmp_path, units, MemFolioStore(1), run_dir=child_memory
    )
    child._memory_snapshot_manifest["build_id"] = "child-build"
    child._memory_snapshot_manifest["unit_ids"] = [0, 1]
    child._memory_snapshot_manifest["append"] = {
        "source_run_id": "source",
        "source_build_id": "source-build",
        "target_index": 1,
    }
    child.memory_source_run_dir = source_root
    child._append_source_manifest = json.loads(
        (source_memory / "manifest.json").read_text(encoding="utf-8")
    )
    child._append_source_snapshot_records = {
        (1, item["unit_id"]): item
        for item in child._append_source_manifest["snapshots"]
    }
    child._append_target_index = 1
    child._copy_append_source_snapshots()

    assert [item["unit_id"] for item in child._memory_snapshot_manifest["snapshots"]] == [0, 1]
    assert not child._memory_snapshot_path(units[2]).exists()
    child_payload = child._read_memory_snapshot(units[1])
    source_payload = source._read_memory_snapshot(units[1])
    assert child_payload is not None and source_payload is not None
    assert child_payload["memory_state_sha256"] == source_payload["memory_state_sha256"]
    assert MemFolioStore.from_export(child_payload["memory_state"]).export() == (
        MemFolioStore.from_export(source_payload["memory_state"]).export()
    )
    after = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_memory.iterdir()
        if path.is_file()
    }
    assert after == before


def test_memfolio_append_from_partial_source_copies_only_committed_units(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    units = [_unit(0), _unit(1), _unit(2)]
    source_root = tmp_path / "partial-source"
    source_memory = source_root / "memory"
    source = _snapshot_evaluator(
        tmp_path, units, _store_for_uids(["src_p1_r0"]), run_dir=source_memory
    )
    source._memory_snapshot_manifest["build_id"] = "partial-source-build"
    source._memory_snapshot_manifest["unit_ids"] = [0, 1, 2]
    source._write_memory_snapshot_manifest()
    source.agent_manager.store = _store_for_uids(["src_p1_r0"])
    _write_one_snapshot(source, units[0])
    source.agent_manager.store = _store_for_uids(["src_p1_r0", "src_p1_r1"])
    _write_one_snapshot(source, units[1])
    assert source._memory_snapshot_manifest["status"] == "building"

    child = _snapshot_evaluator(
        tmp_path,
        units,
        MemFolioStore(1),
        run_dir=tmp_path / "partial-child" / "memory",
    )
    child.append = True
    child.append_persona = 1
    child.append_unit = 2
    child.memory_source_run_dir = source_root
    child._memory_snapshot_manifest["build_id"] = "partial-child-build"
    child._memory_snapshot_manifest["unit_ids"] = [0, 1, 2]
    child._memory_snapshot_manifest["append"] = {"target_index": 2}
    child._prepare_append_plan()
    assert child._append_target_index == 2
    assert child._append_target_reached is False
    child._copy_append_source_snapshots()
    assert [item["unit_id"] for item in child._memory_snapshot_manifest["snapshots"]] == [0, 1]
    assert not child._memory_snapshot_path(units[2]).exists()


def test_memfolio_append_partial_source_with_orphan_matches_clean_target(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    units = _three_memory_units()
    source_root = tmp_path / "source-run"
    source_root.mkdir()
    source_checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", source_root, memfolio_unit_atomic=True
    )
    source_checkpoint.create(1, 0, "independent")
    source = _build_evaluator(tmp_path, source_root, units, source_checkpoint)
    source._memory_snapshot_run_dir = source_root / "memory"
    source._write_memory_snapshot_manifest()
    get_usage_tracker().reset()
    for unit in units[:2]:
        source._evaluate_unit_with_checkpoint(unit)

    # A complete U2 snapshot file without its manifest record is deliberately
    # present in the partial source. Append must ignore it and build U2 itself.
    source.agent_manager.store = _store_for_uids(
        ["uid-a", "uid-b", "uid-c", "uid-d", "uid-e", "uid-f"]
    )
    publish_manifest = source._write_memory_snapshot_manifest
    source._write_memory_snapshot_manifest = lambda: (_ for _ in ()).throw(
        RuntimeError("crash before orphan manifest commit")
    )
    with pytest.raises(RuntimeError, match="before orphan manifest commit"):
        _write_one_snapshot(source, units[2])
    source._write_memory_snapshot_manifest = publish_manifest
    assert source._memory_snapshot_path(units[2]).is_file()
    source_files_before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (source_root / "memory").iterdir()
        if path.is_file()
    }

    child_root = tmp_path / "append-run"
    child_root.mkdir()
    child_checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", child_root, memfolio_unit_atomic=True
    )
    child_checkpoint.create(1, 0, "independent")
    child = _build_evaluator(tmp_path, child_root, units, child_checkpoint)
    child._memory_snapshot_run_dir.rmdir()
    child.output_dir = child_root
    child.run_scoped_output = True
    child._memory_snapshot_root = lambda: child_root / "memory"
    child.append = True
    child.append_persona = 1
    child.append_unit = 2
    child.memory_source_run_dir = source_root
    child._start_append_memory_snapshot_manifest()
    assert [item["unit_id"] for item in child._memory_snapshot_manifest["snapshots"]] == [0, 1]
    assert child._read_memory_snapshot(units[2]) is None

    for unit in units:
        child._evaluate_append_unit(unit)
    child._complete_memory_snapshot_manifest()
    appended_target = child._read_memory_snapshot(units[2])
    assert appended_target is not None
    assert child.agent_manager.commit_order == ["uid-e", "uid-f"]

    clean_root = tmp_path / "clean-target"
    clean_root.mkdir()
    clean_checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", clean_root, memfolio_unit_atomic=True
    )
    clean_checkpoint.create(1, 0, "independent")
    clean = _build_evaluator(tmp_path, clean_root, units, clean_checkpoint)
    clean._memory_snapshot_run_dir = clean_root / "memory"
    clean._write_memory_snapshot_manifest()
    get_usage_tracker().reset()
    for unit in units:
        clean._evaluate_unit_with_checkpoint(unit)
    clean_target = clean._read_memory_snapshot(units[2])
    assert clean_target is not None
    assert appended_target["memory_state_sha256"] == clean_target["memory_state_sha256"]

    source_files_after = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (source_root / "memory").iterdir()
        if path.is_file()
    }
    assert source_files_after == source_files_before


def test_memfolio_all_stage_append_queries_copied_prefix_and_builds_target(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    units = _three_memory_units()
    for unit in units:
        unit.queries_to_evaluate = [
            SimpleNamespace(query_id=f"q{unit.unit_id}", question="query")
        ]

    source_root = tmp_path / "source-run"
    source_memory = source_root / "memory"
    source = _snapshot_evaluator(
        tmp_path, units, MemFolioStore(1), run_dir=source_memory
    )
    source._memory_snapshot_manifest["build_id"] = "source-build"
    source._memory_snapshot_manifest["unit_ids"] = [0, 1, 2]
    source._write_memory_snapshot_manifest()
    cumulative_uids = []
    for unit in units[:2]:
        cumulative_uids.extend(
            session.source_uid for session in unit.sessions_to_inject
        )
        source.agent_manager.store = _store_for_uids(cumulative_uids)
        _write_one_snapshot(source, unit)

    child_root = tmp_path / "child-run"
    child_root.mkdir()
    checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", child_root, memfolio_unit_atomic=True
    )
    checkpoint.create(1, 0, "independent")
    child = _build_evaluator(tmp_path, child_root, units, checkpoint)
    child._memory_snapshot_run_dir.rmdir()
    child.output_dir = child_root
    child.run_scoped_output = True
    child._memory_snapshot_root = lambda: child_root / "memory"
    child._memory_snapshot_run_dir = child_root / "memory"
    child.append = True
    child.append_persona = 1
    child.append_unit = 2
    child.memory_source_run_dir = source_root
    child.execution_stage = "all"
    child.batch_api = False
    child.dataset_config.evaluation_mode = "independent"
    child._start_append_memory_snapshot_manifest()

    evaluated_queries = []
    child._evaluate_unit_queries = lambda unit, **kwargs: (
        evaluated_queries.extend(
            query.query_id for query in unit.queries_to_evaluate
        )
        or []
    )

    def build_missing_target(unit):
        current_uids = [
            episode.source_session_id
            for episode in child.agent_manager.store.episodes.values()
        ]
        current_uids.extend(
            session.source_uid for session in unit.sessions_to_inject
        )
        child.agent_manager.store = _store_for_uids(current_uids)
        child._write_memory_snapshot(
            unit,
            memory_build_time=0.25,
            memory_build_metrics={"wall_time_seconds": 0.25, "usage": {}},
            memory_build_telemetry={
                "unit_id": unit.unit_id,
                "context_id": unit.context_id,
            },
        )
        child._restore_memory_snapshot(unit)
        return child._evaluate_unit_queries(unit, total_memory_time=0.25)

    child._evaluate_unit_with_checkpoint = build_missing_target
    child._init_agent_for_context = lambda **kwargs: None
    child._configure_query_progress = lambda units: None
    child._finish_query_progress = lambda: None
    child._complete_combined_batch_queries = lambda: []
    child._complete_deferred_judges = lambda: []
    child._deferred_judges = []
    child._run_evaluation_loop()

    assert evaluated_queries == ["q0", "q1", "q2"]
    assert [item["unit_id"] for item in child._memory_snapshot_manifest["snapshots"]] == [
        0, 1, 2
    ]


def test_memfolio_semantic_version_mismatch_fails_fast():
    manager = object.__new__(AgentManager)
    manager.method_name = "memfolio"
    manager.method_config = SimpleNamespace(
        method_name="memfolio",
        snapshot_build_config=lambda: {"memfolio_semantic_version": "999"},
    )
    with pytest.raises(ValueError, match="does not match the implementation version"):
        manager._initialize_agent()


def test_memfolio_result_journal_does_not_retain_duplicate_results(tmp_path: Path):
    manager = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", tmp_path, result_journal_only=True
    )
    manager.create(1, 3, "independent")
    large_details = {
        "retrieved_memories": [
            {"memory_id": f"memory-{index}", "text": "diagnostic payload" * 20}
            for index in range(100)
        ],
        "planner": {"steps": ["plan"] * 100},
    }
    for index in range(3):
        manager.mark_query_completed(
            f"q{index}",
            {"query_id": f"q{index}", "details": large_details},
            persona_id=1,
        )

    assert manager._checkpoint.completed_results == {}
    assert manager._checkpoint.completed_query_count == 3
    manager.save()
    compact = json.loads(manager.checkpoint_path.read_text(encoding="utf-8"))
    assert compact["completed_results"] == {}
    assert "retrieved_memories" not in json.dumps(compact)
    assert len(manager.result_journal_path.read_text(encoding="utf-8").splitlines()) == 3

    class _NoDeepcopy:
        def __deepcopy__(self, _memo):
            raise AssertionError("result-journal save deep-copied discarded results")

    manager._checkpoint.completed_results = {"1": [_NoDeepcopy()]}
    manager.save()

    restored = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", tmp_path, result_journal_only=True
    )
    assert restored.load() is not None
    assert restored._checkpoint.completed_results == {}
    assert restored._checkpoint.completed_query_count == 3
    assert all(restored.is_query_completed(f"q{index}", persona_id=1) for index in range(3))
    assert len(restored.get_completed_results()[1]) == 3


def _query_manifest_fixture(
    tmp_path: Path,
    monkeypatch,
    *,
    unit_count: int,
    committed_unit_ids: list[int],
    status: str = "building",
):
    _patch_snapshot_config(monkeypatch)
    import benchmarks.medmemorybench.evaluator as evaluator_module

    monkeypatch.setattr(
        evaluator_module, "is_manifest_query_compatible", lambda *args, **kwargs: True
    )
    units = [_unit(index) for index in range(unit_count)]
    for unit in units:
        unit.queries_to_evaluate = [
            SimpleNamespace(query_id=f"q{unit.unit_id}", question="question")
        ]
    run_dir = tmp_path / "memory-run"
    evaluator = _snapshot_evaluator(
        tmp_path, units, MemFolioStore(1), run_dir=run_dir
    )
    evaluator.execution_stage = "query"
    evaluator.memory_run = run_dir.name
    evaluator._memory_snapshot_manifest["unit_ids"] = [unit.unit_id for unit in units]
    evaluator._write_memory_snapshot_manifest()
    cumulative_uids = []
    for unit in units:
        if unit.unit_id not in committed_unit_ids:
            continue
        cumulative_uids.extend(
            session.source_uid for session in unit.sessions_to_inject
        )
        evaluator.agent_manager.store = _store_for_uids(cumulative_uids)
        _write_one_snapshot(evaluator, unit)
    evaluator._memory_snapshot_manifest["status"] = status
    evaluator._write_memory_snapshot_manifest()

    def select_manifest(**_kwargs):
        evaluator._memory_snapshot_run_dir = run_dir
        evaluator._memory_snapshot_manifest = json.loads(
            (run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        return run_dir

    evaluator._select_memory_snapshot_run = select_manifest
    evaluator._checkpoint_manager = None
    return evaluator, units, run_dir


def test_memfolio_query_accepts_building_manifest_committed_prefix(
    tmp_path: Path, monkeypatch
):
    evaluator, _units, _run_dir = _query_manifest_fixture(
        tmp_path,
        monkeypatch,
        unit_count=11,
        committed_unit_ids=list(range(7)),
    )
    evaluator._load_memory_snapshot_manifest()
    assert evaluator._memory_unit_ids == set(range(7))
    assert len(evaluator._source_memory_build_logs) == 7
    assert evaluator._expected_query_count() == 7

    evaluated = []
    evaluator.agent_manager = _StagedSnapshotAgent(MemFolioStore(1))
    evaluator._supports_memory_snapshots = lambda: True
    evaluator._init_agent_for_context = lambda **_kwargs: None
    evaluator._record_source_build_metrics = lambda *_args, **_kwargs: None
    evaluator._evaluate_unit_queries = lambda unit, **_kwargs: (
        evaluated.append(unit.unit_id) or []
    )
    evaluator._configure_query_progress = lambda _units: None
    evaluator._finish_query_progress = lambda: None
    evaluator._complete_combined_batch_queries = lambda: []
    evaluator._complete_deferred_judges = lambda: []
    evaluator._deferred_judges = []
    evaluator._log = lambda *args, **kwargs: None
    evaluator.dry_run = False
    evaluator.batch_api = False
    evaluator._run_evaluation_loop()
    assert evaluated == list(range(7))


def test_memfolio_persona_query_accepts_larger_source_manifest(
    tmp_path: Path, monkeypatch
):
    evaluator, units, _run_dir = _query_manifest_fixture(
        tmp_path,
        monkeypatch,
        unit_count=11,
        committed_unit_ids=list(range(11)),
    )
    evaluator._evaluation_units = units[:7]

    evaluator._load_memory_snapshot_manifest()

    assert evaluator._memory_unit_ids == set(range(7))
    assert evaluator._expected_query_count() == 7


def test_memfolio_snapshot_accepts_source_hash_for_persona_subset(
    tmp_path: Path, monkeypatch
):
    evaluator, _units, _run_dir = _query_manifest_fixture(
        tmp_path,
        monkeypatch,
        unit_count=2,
        committed_unit_ids=[0],
    )
    import benchmarks.medmemorybench.evaluator as evaluator_module

    monkeypatch.setattr(
        evaluator_module,
        "compute_memory_query_compatibility_hash",
        lambda *args, **kwargs: "persona-subset-hash",
    )

    evaluator._load_memory_snapshot_manifest()

    assert evaluator._memory_unit_ids == {0}


def test_memfolio_frozen_prefix_checkpoint_and_completion_scope(
    tmp_path: Path, monkeypatch
):
    evaluator, units, _run_dir = _query_manifest_fixture(
        tmp_path,
        monkeypatch,
        unit_count=11,
        committed_unit_ids=list(range(7)),
    )
    evaluator._memory_unit_ids = set(range(7))
    evaluator.dataset = SimpleNamespace(
        get_persona_ids=lambda: [1],
        get_total_queries=lambda: len(units),
    )
    created = {}
    evaluator._checkpoint_manager = SimpleNamespace(
        create=lambda **kwargs: created.update(kwargs),
        is_query_completed=lambda query_id, persona_id: query_id in {
            f"q{unit_id}" for unit_id in range(7)
        },
        checkpoint_path=tmp_path / "checkpoint.json",
    )
    evaluator._log = lambda *args, **kwargs: None

    evaluator._create_new_checkpoint()
    assert created["total_queries"] == 7
    assert evaluator._all_selected_queries_completed() is True
    assert evaluator._persona_queries_completed(1) is True


def test_memfolio_query_resume_freezes_building_source_prefix(
    tmp_path: Path, monkeypatch
):
    evaluator, units, run_dir = _query_manifest_fixture(
        tmp_path,
        monkeypatch,
        unit_count=11,
        committed_unit_ids=list(range(7)),
    )
    query_run_dir = tmp_path / "query-run"
    query_run_dir.mkdir()
    evaluator.output_dir = query_run_dir
    evaluator.run_scoped_output = True
    evaluator._run_scoped_experiment_dir = lambda: tmp_path.parent
    evaluator._load_memory_snapshot_manifest()
    source_path = query_run_dir / "memory_source.json"
    frozen = json.loads(source_path.read_text(encoding="utf-8"))["committed_prefix"]
    assert [record["unit_id"] for record in frozen["snapshots"]] == list(range(7))

    cumulative_uids = [
        session.source_uid
        for unit in units[:9]
        for session in unit.sessions_to_inject
    ]
    evaluator.agent_manager = _SnapshotAgent(_store_for_uids(cumulative_uids))
    for unit in units[7:9]:
        _write_one_snapshot(evaluator, unit)
    evaluator._memory_snapshot_manifest["status"] = "building"
    evaluator._write_memory_snapshot_manifest()

    evaluator._load_memory_snapshot_manifest()
    assert evaluator._memory_unit_ids == set(range(7))
    evaluated = []
    evaluator.agent_manager = _StagedSnapshotAgent(MemFolioStore(1))
    evaluator._supports_memory_snapshots = lambda: True
    evaluator._init_agent_for_context = lambda **_kwargs: None
    evaluator._record_source_build_metrics = lambda *_args, **_kwargs: None
    evaluator._evaluate_unit_queries = lambda unit, **_kwargs: (
        evaluated.append(unit.unit_id) or []
    )
    evaluator._configure_query_progress = lambda _units: None
    evaluator._finish_query_progress = lambda: None
    evaluator._complete_combined_batch_queries = lambda: []
    evaluator._complete_deferred_judges = lambda: []
    evaluator._deferred_judges = []
    evaluator._log = lambda *args, **kwargs: None
    evaluator.dry_run = False
    evaluator.batch_api = False
    evaluator._run_evaluation_loop()
    assert evaluated == list(range(7))


def test_memfolio_query_resume_rejects_changed_frozen_snapshot(
    tmp_path: Path, monkeypatch
):
    evaluator, _units, run_dir = _query_manifest_fixture(
        tmp_path,
        monkeypatch,
        unit_count=4,
        committed_unit_ids=[0, 1],
    )
    query_run_dir = tmp_path / "query-run"
    query_run_dir.mkdir()
    evaluator.output_dir = query_run_dir
    evaluator.run_scoped_output = True
    evaluator._run_scoped_experiment_dir = lambda: tmp_path.parent
    evaluator._load_memory_snapshot_manifest()

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["snapshots"][0]["integrity_hash"] = "changed"
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen MemFolio query snapshot changed"):
        evaluator._load_memory_snapshot_manifest()


@pytest.mark.parametrize(
    ("unit_count", "committed_ids", "status", "error"),
    [
        (4, [0, 1, 3], "building", "contiguous prefix"),
        (7, list(range(6)), "complete", "snapshot list is incomplete"),
    ],
)
def test_memfolio_query_rejects_gap_or_incomplete_complete_manifest(
    tmp_path: Path, monkeypatch, unit_count, committed_ids, status, error
):
    evaluator, _units, _run_dir = _query_manifest_fixture(
        tmp_path,
        monkeypatch,
        unit_count=unit_count,
        committed_unit_ids=committed_ids,
        status=status,
    )
    with pytest.raises(ValueError, match=error):
        evaluator._load_memory_snapshot_manifest()


def test_memfolio_query_rejects_duplicate_snapshot_records(
    tmp_path: Path, monkeypatch
):
    evaluator, _units, run_dir = _query_manifest_fixture(
        tmp_path,
        monkeypatch,
        unit_count=4,
        committed_unit_ids=[0, 1],
    )
    evaluator._memory_snapshot_manifest["snapshots"].append(
        evaluator._memory_snapshot_manifest["snapshots"][0]
    )
    evaluator._write_memory_snapshot_manifest()
    with pytest.raises(ValueError, match="duplicate snapshot record"):
        evaluator._load_memory_snapshot_manifest()


def _store_with_variant(uids: list[str], variant_uid: str | None = None, version: str = ""):
    store = _store_for_uids(uids)
    if variant_uid is not None:
        episode_id = MemFolioStore.stable_id("E", [1, variant_uid])
        store.episodes[episode_id].summary = f"{version}:{variant_uid}"
    return store


def _append_child_evaluator(tmp_path: Path, units, source_root: Path, target: int, name: str):
    child_root = tmp_path / name
    child_root.mkdir()
    child_memory = child_root / "memory"
    child = _snapshot_evaluator(
        tmp_path, units, MemFolioStore(1), run_dir=child_memory
    )
    child._memory_snapshot_run_dir.rmdir()
    child.output_dir = child_root
    child.run_scoped_output = True
    child._memory_snapshot_root = lambda: child_memory
    child._memory_snapshot_run_dir = child_memory
    child.append = True
    child.append_persona = 1
    child.append_unit = target
    child.memory_source_run_dir = source_root
    child.execution_stage = "all"
    child.agent_manager = _SnapshotAgent(MemFolioStore(1))
    return child, child_root, child_memory


def test_memfolio_append_source_growth_cannot_replace_child_snapshots(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    units = [_unit(index) for index in range(9)]
    units[6].queries_to_evaluate = [SimpleNamespace(query_id="q6", question="question")]
    source_root = tmp_path / "source-run"
    source = _snapshot_evaluator(
        tmp_path, units, MemFolioStore(1), run_dir=source_root / "memory"
    )
    source._memory_snapshot_manifest["build_id"] = "source-build"
    source._write_memory_snapshot_manifest()
    cumulative_uids = []
    for unit in units[:6]:
        cumulative_uids.extend(
            session.source_uid for session in unit.sessions_to_inject
        )
        source.agent_manager.store = _store_for_uids(cumulative_uids)
        _write_one_snapshot(source, unit)

    child, child_root, child_memory = _append_child_evaluator(
        tmp_path, units, source_root, 8, "append-child"
    )
    checkpoint = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", child_root,
        memfolio_unit_atomic=True, result_journal_only=True,
    )
    checkpoint.create(1, 1, "independent")
    child._checkpoint_manager = checkpoint
    child._start_append_memory_snapshot_manifest()
    assert [
        item["unit_id"]
        for item in child._memory_snapshot_manifest["append"]["source_prefix"]
    ] == list(range(6))

    for unit in units[6:8]:
        cumulative_uids.extend(
            session.source_uid for session in unit.sessions_to_inject
        )
        uid = unit.sessions_to_inject[0].source_uid
        child.agent_manager.store = _store_with_variant(
            cumulative_uids, uid, "child"
        )
        _write_one_snapshot(child, unit)
    child_u6 = child._read_memory_snapshot(units[6])
    child_u7 = child._read_memory_snapshot(units[7])
    assert child_u6 is not None and child_u7 is not None
    child_u6_hash = child_u6["memory_state_sha256"]
    child_u7_hash = child_u7["memory_state_sha256"]

    checkpoint.mark_query_completed(
        "q6",
        {
            "query_id": "q6",
            "details": {"memory_state_sha256": child_u6_hash},
        },
        persona_id=1,
    )

    # The parent reaches U7 after the child has already committed its own U6/U7.
    for unit in units[6:8]:
        cumulative_uids = [
            session.source_uid
            for prior in units[: unit.unit_id + 1]
            for session in prior.sessions_to_inject
        ]
        uid = unit.sessions_to_inject[0].source_uid
        source.agent_manager.store = _store_with_variant(
            cumulative_uids, uid, "parent"
        )
        _write_one_snapshot(source, unit)

    resumed = _snapshot_evaluator(
        tmp_path, units, MemFolioStore(1), run_dir=child_memory
    )
    resumed.output_dir = child_root
    resumed.run_scoped_output = True
    resumed._memory_snapshot_root = lambda: child_memory
    resumed._memory_snapshot_manifest = json.loads(
        (child_memory / "manifest.json").read_text(encoding="utf-8")
    )
    resumed.append = True
    resumed.append_persona = 1
    resumed.append_unit = 8
    resumed.memory_source_run_dir = source_root
    resumed.resume = True
    resumed._prepare_append_plan()
    assert set(resumed._append_source_snapshot_records) == {
        (1, unit_id) for unit_id in range(6)
    }
    resumed._start_memory_snapshot_manifest(resume_existing=True)

    kept_u6 = resumed._read_memory_snapshot(units[6])
    kept_u7 = resumed._read_memory_snapshot(units[7])
    assert kept_u6["memory_state_sha256"] == child_u6_hash
    assert kept_u7["memory_state_sha256"] == child_u7_hash
    kept_u7_store = MemFolioStore.from_export(kept_u7["memory_state"])
    assert kept_u7_store.episodes[
        MemFolioStore.stable_id("E", [1, "src_p1_r7"])
    ].summary == "child:src_p1_r7"

    # U8 continues from the child's committed U7 state, not the parent's U7.
    resumed.agent_manager.store = kept_u7_store
    new_unit_store = _store_for_uids(["src_p1_r8"])
    new_episode = next(iter(new_unit_store.episodes.values()))
    new_turn_keys = new_unit_store.episode_turn_keys[new_episode.episode_id]
    resumed.agent_manager.store.add_episode(
        new_episode,
        new_unit_store.episode_embeddings[new_episode.episode_id],
        [new_unit_store.turn_embeddings[key] for key in new_turn_keys],
    )
    _write_one_snapshot(resumed, units[8])
    built_u8 = resumed._read_memory_snapshot(units[8])
    assert built_u8 is not None
    built_u8_store = MemFolioStore.from_export(built_u8["memory_state"])
    assert built_u8_store.episodes[
        MemFolioStore.stable_id("E", [1, "src_p1_r7"])
    ].summary == "child:src_p1_r7"
    assert "src_p1_r8" in {
        episode.source_session_id for episode in built_u8_store.episodes.values()
    }

    resumed_results = MedMemoryBenchCheckpointManager(
        "memfolio", "fake", child_root,
        memfolio_unit_atomic=True, result_journal_only=True,
    )
    assert resumed_results.load() is not None
    committed_q6 = resumed_results.get_completed_results()[1][0]
    assert committed_q6["details"]["memory_state_sha256"] == child_u6_hash


def test_memfolio_interrupted_append_copy_resumes_only_frozen_prefix(
    tmp_path: Path, monkeypatch
):
    _patch_snapshot_config(monkeypatch)
    units = [_unit(index) for index in range(8)]
    source_root = tmp_path / "source-run"
    source = _snapshot_evaluator(
        tmp_path, units, MemFolioStore(1), run_dir=source_root / "memory"
    )
    source._memory_snapshot_manifest["build_id"] = "source-build"
    source._write_memory_snapshot_manifest()
    cumulative_uids = []
    for unit in units[:6]:
        cumulative_uids.extend(
            session.source_uid for session in unit.sessions_to_inject
        )
        source.agent_manager.store = _store_for_uids(cumulative_uids)
        _write_one_snapshot(source, unit)

    child, child_root, child_memory = _append_child_evaluator(
        tmp_path, units, source_root, 7, "interrupted-child"
    )
    child._prepare_append_plan()
    original_write = child._write_snapshot_payload
    copied = 0

    def interrupt_after_u2(payload, path):
        nonlocal copied
        result = original_write(payload, path)
        copied += 1
        if copied == 3:
            raise RuntimeError("injected append copy interruption")
        return result

    child._write_snapshot_payload = interrupt_after_u2
    with pytest.raises(RuntimeError, match="append copy interruption"):
        child._start_append_memory_snapshot_manifest()
    child._write_snapshot_payload = original_write
    persisted = json.loads((child_memory / "manifest.json").read_text(encoding="utf-8"))
    assert [item["unit_id"] for item in persisted["append"]["source_prefix"]] == list(range(6))

    for unit in units[6:8]:
        cumulative_uids = [
            session.source_uid
            for prior in units[: unit.unit_id + 1]
            for session in prior.sessions_to_inject
        ]
        source.agent_manager.store = _store_with_variant(
            cumulative_uids,
            unit.sessions_to_inject[0].source_uid,
            "parent",
        )
        _write_one_snapshot(source, unit)

    resumed = _snapshot_evaluator(
        tmp_path, units, MemFolioStore(1), run_dir=child_memory
    )
    resumed.output_dir = child_root
    resumed.run_scoped_output = True
    resumed._memory_snapshot_root = lambda: child_memory
    resumed._memory_snapshot_manifest = persisted
    resumed.append = True
    resumed.append_persona = 1
    resumed.append_unit = 7
    resumed.memory_source_run_dir = source_root
    resumed.resume = True
    resumed._prepare_append_plan()
    assert set(resumed._append_source_snapshot_records) == {
        (1, unit_id) for unit_id in range(6)
    }
    resumed._start_memory_snapshot_manifest(resume_existing=True)
    assert [
        item["unit_id"] for item in resumed._memory_snapshot_manifest["snapshots"]
    ] == list(range(6))
    assert not resumed._memory_snapshot_path(units[6]).exists()
    assert not resumed._memory_snapshot_path(units[7]).exists()
