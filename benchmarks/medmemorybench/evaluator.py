"""MedMemoryBench evaluation module."""

import hashlib
from src.method_identity import normalize_method_name
import copy
import gc
import json
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
import logging

import numpy as np
from tqdm.auto import tqdm

from src.config import (MethodConfig, DatasetConfig, PROJECT_ROOT, get_api_config,
                        resolve_judge_model_config, judge_configuration_snapshot)
from src.evaluator import register_evaluator
from src.agent import AgentManager, AgentResponse, MemoryBuildResult
from methods.memfolio.compiler import (
    empty_candidate_gate_telemetry,
    empty_classifier_payload_size_telemetry,
    merge_classifier_payload_size_telemetry,
    merge_candidate_gate_telemetry,
)
from methods.memfolio.store import MemFolioStore
from methods.memfolio.subjects import normalize_scope
from src.result import EvaluationReport, ResultCollector
from benchmarks.medmemorybench.dataset import MedMemoryBenchDataset, MedQuery, MedSession
from benchmarks.base import EvaluationUnit
from benchmarks.snapshot_artifacts import (
    cleanup_memory_state_embedding_artifacts,
    file_sha256,
    fsync_directory,
    load_memory_state_embedding_artifacts,
    memory_state_embedding_artifact_paths,
    publish_memory_state_embedding_artifacts,
)
from benchmarks.reindex_cache import (
    load_reindexed_memory_cache,
    publish_reindexed_memory_cache,
    reindex_cache_path,
)
from metrics import MetricsCalculator, MetricsAggregator, MetricResult
from benchmarks.medmemorybench.rejudge import LLM_JUDGE_METRICS
from benchmarks.medmemorybench.checkpoint import compute_judge_config_hash, judge_refresh_configs_compatible
from metrics.retrieval_quality import (
    RETRIEVAL_QUALITY_GROUP,
    compute_session_retrieval_quality,
    retrieved_session_ids,
)
from utils.templates import get_prompt_manager
from utils.logger import truncate_error_message
from utils.progress import PhaseProgress, progress_iter, run_batch_stage
from utils.credentials import sanitize_behavior_config
from utils.json_artifacts import atomic_dump_json, dump_json_artifact
from utils.batch_client import create_batch_client, scoped_batch_stage
from utils.llm_client import (
    LLMAPIError,
    LLMRetryExhaustedError,
    TokenUsage,
    diff_usage_stats,
    get_usage_tracker,
    is_batch_provider,
    merge_usage_stats,
)
from utils.vertex_batch import (
    BatchChatRequest,
    VertexBatchClient,
    VertexBatchError,
    make_request_id,
    PREPARED_QUERY_METADATA_KEY,
    restore_prepared_query,
    scoped_manifest_path,
    snapshot_prepared_query,
)


MEDMEMORYBENCH_PAPER_QUERY_TYPES = (
    "entity_exact_match", "temporal_localization", "state_update",
    "multiple_choice", "inference_generation", "multi_hop_clinical_deduction",
)


def _medmemorybench_paper_avg(summary: Dict[str, Any]) -> Optional[float]:
    """Return the six-type macro accuracy only for a complete type set."""
    by_type = summary.get("by_type", {})
    if not all(
        query_type in by_type and by_type[query_type].get("total", 0) > 0
        for query_type in MEDMEMORYBENCH_PAPER_QUERY_TYPES
    ):
        return None
    return sum(
        by_type[query_type]["accuracy"]
        for query_type in MEDMEMORYBENCH_PAPER_QUERY_TYPES
    ) / len(MEDMEMORYBENCH_PAPER_QUERY_TYPES)

from benchmarks.medmemorybench.checkpoint import (
    MedMemoryBenchCheckpointManager,
    compute_config_hash,
    compute_memory_query_compatibility_hash,
    compute_query_config_hash,
    compute_legacy_query_config_hash,
    derive_legacy_build_config_hash,
    is_manifest_build_compatible,
    is_manifest_query_compatible,
)


_QUERY_COMPILER_CACHE_LOCK = threading.Lock()


class MedMemoryBenchEvaluator:
    """MedMemoryBench evaluator with incremental evaluation and checkpoint support."""

    def __init__(
        self,
        method_config: MethodConfig,
        dataset_config: DatasetConfig,
        output_dir: Path,
        dry_run: bool = False,
        verbose: bool = True,
        logger: Optional[logging.Logger] = None,
        resume: bool = False,
        force_resume: bool = False,
        refresh_judge: bool = False,
        execution_stage: str = "all",
        retrieval_only: bool = False,
        reindex_embedding: bool = False,
        memory_run: Optional[str] = None,
        append: bool = False,
        append_persona: Optional[int] = None,
        append_unit: Optional[int] = None,
        memory_source_run_dir: Optional[Path] = None,
        memory_run_explicit: bool = False,
        run_scoped_output: bool = False,
        batch_api: bool = False,
        batch_gcs_uri: Optional[str] = None,
        batch_wait: bool = False,
        batch_mode: str = "combined",
        workers: int = 1,
        query_workers: int = 5,
    ):
        self.method_config = method_config
        self.dataset_config = dataset_config
        self.output_dir = output_dir
        self.dry_run = dry_run
        self.verbose = verbose
        self.logger = logger
        self.resume = resume
        self.force_resume = force_resume
        self.refresh_judge = bool(refresh_judge)
        if self.refresh_judge and (not resume or execution_stage == "memory" or retrieval_only or dry_run
                                   or dataset_config.evaluation_mode != "independent"):
            raise ValueError("--refresh-judge requires --resume and a scored evaluation")
        if execution_stage not in {"all", "memory", "query"}:
            raise ValueError(f"Unsupported execution stage: {execution_stage}")
        self.execution_stage = execution_stage
        self.retrieval_only = bool(retrieval_only)
        if self.retrieval_only and self.execution_stage != "query":
            raise ValueError("retrieval_only requires execution_stage='query'")
        self.reindex_embedding = bool(reindex_embedding)
        if self.reindex_embedding and self.execution_stage != "query":
            raise ValueError("reindex_embedding requires execution_stage='query'")
        self._embedding_reindex_cache: Dict[str, Dict[str, Any]] = {}
        self._embedding_reindex_records: List[Dict[str, Any]] = []
        self._embedding_reindex_lock = threading.Lock()
        self._embedding_reindex_manager: Optional[AgentManager] = None
        self.memory_run = memory_run
        self.append = bool(append)
        self.append_persona = append_persona
        self.append_unit = append_unit
        self.memory_source_run_dir = (
            Path(memory_source_run_dir).resolve()
            if memory_source_run_dir is not None
            else None
        )
        self.memory_run_explicit = memory_run_explicit
        self.run_scoped_output = run_scoped_output
        self.batch_api = batch_api
        self.batch_mode = batch_mode
        self.query_batch_enabled = bool(
            batch_api and method_config.model.batch
            and is_batch_provider(method_config.model.provider)
            and execution_stage != "memory" and not self.retrieval_only
        )
        build_model = method_config.memorize_model or method_config.model
        self.memorize_batch_enabled = bool(
            batch_api and build_model.batch and is_batch_provider(build_model.provider)
            and execution_stage != "query"
        )
        self.batch_gcs_uri = batch_gcs_uri
        self.batch_wait = batch_wait
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if query_workers < 1:
            raise ValueError("query_workers must be at least 1")
        self.workers = workers
        self.query_workers = query_workers

        self.prompt_manager = get_prompt_manager(
            dataset=dataset_config.dataset_name,
            method=method_config.method_name,
            language=dataset_config.language,
        )
        self.prompt_protocol = dataset_config.prompt_protocol

        self.agent_manager: Optional[AgentManager] = None
        self.dataset: Optional[MedMemoryBenchDataset] = None

        api_config = get_api_config()
        self.resolved_judge_model = resolve_judge_model_config(method_config, api_config)
        self.judge_batch_enabled = bool(
            batch_api and self.resolved_judge_model.batch
            and is_batch_provider(self.resolved_judge_model.provider)
            and execution_stage != "memory" and not self.retrieval_only
        )
        self.batch_api = bool(
            (self.query_batch_enabled and AgentManager.supports_configured_batch_queries(method_config))
            or (self.memorize_batch_enabled and AgentManager.supports_configured_batch_build(method_config))
            or self.judge_batch_enabled
        )
        metric_mapping = {
            query_type.name: query_type.metric
            for query_type in dataset_config.query_types
            if query_type.name and query_type.metric
        }
        self.metrics_calculator = MetricsCalculator(
            custom_mapping=metric_mapping,
            judge_config=self.resolved_judge_model,
            language=dataset_config.language,
        )
        self.aggregator = MetricsAggregator()
        self.result_collector = ResultCollector()

        self._memory_build_logs: List[Dict[str, Any]] = []
        self._source_memory_build_logs: List[Dict[str, Any]] = []
        self._resumed_usage: Dict[str, Any] = {}
        self._resumed_runtime_seconds = 0.0
        self._batch_client: Optional[VertexBatchClient] = None
        self._judge_batch_client: Optional[VertexBatchClient] = None
        self._batch_fallback_logged = False
        self._judge_batch_fallback_logged = False
        self._deferred_judges: List[Dict[str, Any]] = []
        self._pending_batch_queries: List[Dict[str, Any]] = []
        self._pending_query_plan_requests: List[Dict[str, Any]] = []
        self._compiler_cache_hits = 0
        self._compiler_cache_misses = 0
        self._compiler_calls_this_run = 0
        self._compiler_gate_evaluated = 0
        self._compiler_gate_triggered = 0
        self._api_failures: List[Dict[str, Any]] = []
        self._api_failure_duration_seconds = 0.0
        self._api_failure_lock = threading.Lock()
        self._memory_build_checkpoint_saved = False

        self._checkpoint_manager: Optional[MedMemoryBenchCheckpointManager] = None
        self._checkpoint_enabled = False
        self._force_resume_persona_id: Optional[int] = None
        self._memory_snapshot_manifest: Optional[Dict[str, Any]] = None
        self._memory_snapshot_run_dir: Optional[Path] = None
        self._evaluation_units: List[EvaluationUnit] = []
        self._memory_unit_ids: Optional[set[int]] = None
        self._append_target_index: Optional[int] = None
        self._append_target_unit_id: Optional[int] = None
        self._append_target_reached = False
        self._append_source_snapshot_keys: set[tuple[int, int]] = set()
        self._append_source_snapshot_records: Dict[tuple[int, int], Dict[str, Any]] = {}
        self._append_source_manifest: Optional[Dict[str, Any]] = None
        # Evaluator-only provenance. Memory methods receive source UIDs, never gold IDs.
        self._source_uid_to_benchmark_session_id: Dict[Any, Dict[str, Optional[Any]]] = {}

        if self._should_enable_checkpoint():
            self._init_checkpoint_manager()

    def _query_worker_count(self) -> int:
        """Use the query-specific limit, retaining compatibility with test fixtures."""
        if getattr(self, "batch_api", False) and getattr(self, "batch_mode", "combined") == "sequential":
            return 1
        return max(1, int(getattr(self, "query_workers", getattr(self, "workers", 1))))

    def _log(
        self,
        message: str,
        level: str = "INFO",
        *,
        terminal: bool = True,
    ) -> None:
        level = level.upper()
        if level in {"ERROR", "WARNING"}:
            message = truncate_error_message(message)
        if terminal and self.verbose:
            rendered = f"[{datetime.now().strftime('%H:%M:%S')}] [{level}] {message}"
            tqdm.write(rendered, file=sys.stdout)
        if self.logger:
            self.logger.log(getattr(logging, level, logging.INFO), message)

    def _configure_query_progress(self, units: List[EvaluationUnit]) -> None:
        """Count pending questions without rendering a bar before query work begins."""
        self._query_progress_total = 0
        self._phase_progress = None
        if getattr(self, "execution_stage", "all") == "memory":
            return
        total = 0
        totals = {phase: 0 for phase in (
            "Retrieval", "Reader", "Answer + retrieval", "Judge / metrics",
        )}
        checkpoint = getattr(self, "_checkpoint_manager", None)
        states = checkpoint.get_query_states() if checkpoint and hasattr(checkpoint, "get_query_states") else {}
        if getattr(self, "method_config", None) is not None and self._uses_final_result_query_checkpoint():
            states = {}
        for unit in units:
            for query in unit.queries_to_evaluate:
                if not (
                    checkpoint
                    and checkpoint.is_query_completed(
                        query.query_id,
                        persona_id=unit.context_id,
                    )
                ) and not self._is_deferred_judge_query(query.query_id, unit.context_id):
                    total += 1
                    state = states.get(f"{unit.context_id}:{getattr(unit, 'unit_id', None)}:{query.query_id}", {})
                    boundary = state.get("state")
                    if boundary not in {"JUDGE_COMPLETE", "RESULT_COMPLETE"}:
                        totals["Judge / metrics"] += 1
                    if boundary not in {"ANSWER_COMPLETE", "JUDGE_COMPLETE", "RESULT_COMPLETE"}:
                        totals["Reader"] += 1
                        totals["Answer + retrieval"] += 1
                        if boundary != "QUERY_PREPARED":
                            totals["Retrieval"] += 1
        if not total:
            return
        self._query_progress_lock = threading.Lock()
        self._query_progress_completed = set()
        self._query_progress_total = total
        if not getattr(self, "dry_run", False):
            self._phase_progress = PhaseProgress(self, totals)

    def _run_progress_call(self, phase, operation, *args, **kwargs):
        """Count logical stage calls once, outside the client's retry loop."""
        with self._progress_operation(phase):
            return self._run_api_call(operation, *args, **kwargs)

    def _progress_operation(self, phase):
        progress = getattr(self, "_phase_progress", None)
        return progress.operation(phase) if progress is not None else nullcontext()

    def _start_query_progress(self) -> None:
        """Render the run-wide counter only when query work starts."""
        if getattr(self, "_query_progress", None) is not None:
            return
        total = getattr(self, "_query_progress_total", 0)
        if not total:
            return
        self._query_progress = tqdm(
            total=total,
            desc="Query progress",
            unit="question",
            dynamic_ncols=True,
            file=sys.stdout,
            disable=not getattr(self, "verbose", True),
        )

    def _start_memory_progress(self, total: int) -> None:
        """Render one per-unit counter while MemFolio prepares sessions."""
        if total <= 0 or getattr(self, "_memory_progress", None) is not None:
            return
        self._memory_progress_lock = threading.Lock()
        self._memory_progress = tqdm(
            total=total,
            desc="Memory preparation",
            unit="session",
            dynamic_ncols=True,
            file=sys.stdout,
            disable=not getattr(self, "verbose", True),
        )

    def _advance_memory_progress(self) -> None:
        progress = getattr(self, "_memory_progress", None)
        if progress is None:
            return
        with self._memory_progress_lock:
            progress.update(1)

    def _finish_memory_progress(self) -> None:
        progress = getattr(self, "_memory_progress", None)
        if progress is not None:
            progress.close()
            self._memory_progress = None

    def _advance_query_progress(
        self,
        query_id: str,
        *,
        context_id: Optional[int] = None,
    ) -> None:
        """Advance once after a question reaches a terminal run outcome."""
        progress = getattr(self, "_query_progress", None)
        if progress is None:
            return
        key = (context_id, query_id)
        with self._query_progress_lock:
            if key in self._query_progress_completed:
                return
            self._query_progress_completed.add(key)
            progress.update(1)

    def _finish_query_progress(self) -> None:
        phases = getattr(self, "_phase_progress", None)
        if phases is not None:
            phases.close()
            self._phase_progress = None
        progress = getattr(self, "_query_progress", None)
        if progress is not None:
            progress.close()
            self._query_progress = None

    def _method_feature_configuration(self) -> Dict[str, Any]:
        """Describe the build feature combination represented by this run."""
        method_config = getattr(self, "method_config", None)
        method_name = str(getattr(method_config, "method_name", ""))
        build_config = getattr(method_config, "build_config", None)
        if not isinstance(build_config, dict):
            build_config = (
                method_config.snapshot_build_config()
                if hasattr(method_config, "snapshot_build_config")
                else {}
            )
        if method_name.lower() == "memfolio":
            retrieval_config = getattr(method_config, "retrieval_config", {})
            if not isinstance(retrieval_config, dict):
                retrieval_config = {}
            features = {
                "episode_archive": bool(build_config.get("enable_episodes", True)),
                "claim_extraction": bool(build_config.get("enable_state_claims", True)),
                "state_compilation": bool(build_config.get("enable_state_compilation", True)),
                "bitemporal_state": bool(build_config.get("enable_bitemporal_time", True)),
                "provenance": bool(build_config.get("preserve_turn_evidence", True)),
            }
            enabled = [name for name, enabled_flag in features.items() if enabled_flag]
            return {
                "schema_version": 4,
                "method_name": method_name,
                "combination_id": "+".join(enabled) if enabled else "none",
                "enabled_features": enabled,
                "features": features,
                "dependencies": [],
                "build_config_hash": self._batch_config_hash() if hasattr(self, "dataset_config") else "",
                "build_config": copy.deepcopy(build_config),
                "retrieval_config": copy.deepcopy(retrieval_config),
            }
        return {"schema_version": 1, "method_name": method_name, "features": {}}

    def _session_retrieval_quality_enabled(self) -> bool:
        """Return whether this run measures session-level MemFolio retrieval."""
        method_config = getattr(self, "method_config", None)
        return str(getattr(method_config, "method_name", "")).lower() == "memfolio"

    @staticmethod
    def _method_source_uid(session: MedSession) -> Any:
        return session.source_uid or session.session_id

    @staticmethod
    def _benchmark_session_id(session: MedSession) -> Optional[Any]:
        if session.is_noise:
            return None
        return (
            session.benchmark_session_id
            if session.benchmark_session_id is not None
            else session.session_id
        )

    def _validate_unit_source_integrity(self, unit: EvaluationUnit) -> Dict[str, Any]:
        """Validate source ingress and retain private source-to-gold provenance."""
        sessions = [item for item in unit.sessions_to_inject if isinstance(item, MedSession)]
        source_uids = [self._method_source_uid(session) for session in sessions]
        duplicate_uids = sorted({uid for uid in source_uids if source_uids.count(uid) > 1})
        if duplicate_uids or len(source_uids) != len(set(source_uids)):
            raise ValueError(
                f"MedMemoryBench source UID collision for persona {unit.context_id}, "
                f"unit {unit.unit_id}: {duplicate_uids}"
            )
        mapping = {
            self._method_source_uid(session): self._benchmark_session_id(session)
            for session in sessions
        }
        if any(
            session.is_noise and mapping[self._method_source_uid(session)] is not None
            for session in sessions
        ):
            raise ValueError(
                f"MedMemoryBench distractor has benchmark provenance for persona {unit.context_id}, unit {unit.unit_id}"
            )
        clean_ids = [value for value in mapping.values() if value is not None]
        if len(clean_ids) != len(set(clean_ids)):
            raise ValueError(
                f"MedMemoryBench clean benchmark provenance is non-unique for persona {unit.context_id}, unit {unit.unit_id}"
            )
        source_mappings = getattr(self, "_source_uid_to_benchmark_session_id", None)
        if source_mappings is None:
            source_mappings = self._source_uid_to_benchmark_session_id = {}
        context_mapping = source_mappings.setdefault(unit.context_id, {})
        collisions = [uid for uid, value in mapping.items() if uid in context_mapping and context_mapping[uid] != value]
        if collisions:
            raise ValueError(
                f"MedMemoryBench source provenance changed for persona {unit.context_id}: {collisions}"
            )
        context_mapping.update(mapping)
        counts = {
            "source_identity_schema_version": 1,
            "input_source_record_count": len(sessions),
            "unique_source_uid_count": len(set(source_uids)),
            "clean_source_record_count": sum(value is not None for value in mapping.values()),
            "noise_source_record_count": sum(value is None for value in mapping.values()),
            "source_uid_collision_count": len(source_uids) - len(set(source_uids)),
            "general_non_personal_source_count": sum(session.conversation_scope == "general_non_personal" for session in sessions),
            "third_party_source_count": sum(session.conversation_scope.startswith("third_party:") for session in sessions),
        }
        if counts["input_source_record_count"] != counts["unique_source_uid_count"]:
            raise ValueError(f"MedMemoryBench source UID invariant failed for persona {unit.context_id}, unit {unit.unit_id}")
        return counts

    def _noise_intrusion_diagnostics(
        self,
        retrieved_memories: List[Dict[str, Any]],
        context_id: Optional[Any],
    ) -> Dict[str, Any]:
        mapping = getattr(self, "_source_uid_to_benchmark_session_id", {}).get(context_id)
        source_uids = retrieved_session_ids(retrieved_memories)
        if mapping is None:
            return {
                "source_mapping_schema_version": 1,
                "selected_clean_source_count": len(source_uids),
                "selected_noise_source_count": 0,
                "item_level_noise_intrusion_rate": 0.0,
                "clean_evidence_rate": 1.0 if source_uids else 0.0,
            }
        unknown = [uid for uid in source_uids if uid not in mapping]
        if unknown:
            raise ValueError(
                f"MedMemoryBench retrieval references unknown source UIDs for persona {context_id}: {unknown}"
            )
        clean_count = sum(mapping[uid] is not None for uid in source_uids)
        noise_count = len(source_uids) - clean_count
        return {
            "source_mapping_schema_version": 1,
            "selected_clean_source_count": clean_count,
            "selected_noise_source_count": noise_count,
            "item_level_noise_intrusion_rate": noise_count / len(source_uids) if source_uids else 0.0,
            "clean_evidence_rate": clean_count / len(source_uids) if source_uids else 0.0,
        }

    def _session_retrieval_quality(
        self,
        query: Any,
        retrieved_memories: List[Dict[str, Any]],
        context_id: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self._session_retrieval_quality_enabled():
            return None
        quality = compute_session_retrieval_quality(
            retrieved_memories=retrieved_memories,
            source_key_points=getattr(query, "source_key_points", []),
            metadata=getattr(query, "metadata", {}),
            source_uid_to_benchmark_session_id=getattr(self, "_source_uid_to_benchmark_session_id", {}).get(context_id),
        )
        if str(getattr(self.method_config, "method_name", "")).lower() != "memfolio":
            return quality
        visible_records = []
        for record in retrieved_memories:
            copied = copy.deepcopy(record)
            if copied.get("type") == "state_claim":
                included_in_context = bool(copied.get("included_in_context", False))
                included_provenance = copied.get("included_provenance_evidence", [])
                if not isinstance(included_provenance, list):
                    included_provenance = []
                if not included_in_context and not included_provenance:
                    continue
                if not included_in_context:
                    copied["source_session_id"] = None
                # Answer visibility is limited to prompt-visible state or excerpts.
                copied.pop("provenance", None)
                copied.pop("raw_evidence_added", None)
                copied.pop("retrieval_audit", None)
                copied["provenance_evidence"] = included_provenance
            elif not copied.get("included_in_context", False):
                continue
            visible_records.append(copied)
        lineage_records = []
        for record in retrieved_memories:
            copied = copy.deepcopy(record)
            if copied.get("type") == "state_claim":
                copied["provenance_evidence"] = copied.get("all_provenance_evidence", [])
            lineage_records.append(copied)
        quality["claim_lineage"] = compute_session_retrieval_quality(
            retrieved_memories=lineage_records,
            source_key_points=getattr(query, "source_key_points", []),
            metadata=getattr(query, "metadata", {}),
            source_uid_to_benchmark_session_id=getattr(self, "_source_uid_to_benchmark_session_id", {}).get(context_id),
        )
        quality["answer_visible"] = compute_session_retrieval_quality(
            retrieved_memories=visible_records,
            source_key_points=getattr(query, "source_key_points", []),
            metadata=getattr(query, "metadata", {}),
            source_uid_to_benchmark_session_id=getattr(self, "_source_uid_to_benchmark_session_id", {}).get(context_id),
        )
        quality["retrieval_quality_claim_lineage"] = quality["claim_lineage"]
        quality["retrieval_quality_answer_visible"] = quality["answer_visible"]
        quality["provenance_semantics"] = "selected claim origin plus selected episodes; answer_visible uses included evidence only"
        quality["noise_intrusion"] = self._noise_intrusion_diagnostics(
            visible_records, context_id
        )
        return quality

    @staticmethod
    def _attach_session_retrieval_quality(
        result: MetricResult,
        retrieval_quality: Optional[Dict[str, Any]],
    ) -> None:
        if retrieval_quality is None:
            return
        metric_groups = result.details.get("metric_groups")
        if not isinstance(metric_groups, dict):
            metric_groups = {}
            result.details["metric_groups"] = metric_groups
        metric_groups[RETRIEVAL_QUALITY_GROUP] = retrieval_quality

    @staticmethod
    def _feature_for_operation(operation: str) -> str:
        parts = str(operation).split(".")

        if len(parts) >= 2 and parts[0] in {"memfolio", "event_state"}:
            return {"extract": "claim_extraction", "extract_repair": "claim_extraction", "update_classify": "state_compilation", "embedding": "embedding"}.get(parts[1], parts[1])
        return "unscoped"

    @staticmethod
    def _candidate_gate_metrics_for_unit(
        session_build_results: List[Dict[str, Any]],
        existing: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return one unit aggregate from its committed MemFolio sessions."""
        if isinstance(existing, dict) and existing.get("schema_version") == 1:
            return copy.deepcopy(existing)
        if isinstance(existing, dict) and existing.get("schema_version") == 2:
            aggregate = empty_candidate_gate_telemetry()
            merge_candidate_gate_telemetry(aggregate, existing)
            return aggregate
        session_telemetries = []
        for session_record in session_build_results:
            build_result = session_record.get("build_result", {})
            session_gate = (
                build_result.get("candidate_gate_telemetry")
                if isinstance(build_result, dict) else None
            )
            if (
                isinstance(session_gate, dict)
                and session_gate.get("schema_version") in {1, 2}
            ):
                session_telemetries.append(session_gate)
        if not session_telemetries:
            return empty_candidate_gate_telemetry()
        aggregate = copy.deepcopy(session_telemetries[0])
        for telemetry in session_telemetries[1:]:
            merge_candidate_gate_telemetry(aggregate, telemetry)
        return aggregate

    @staticmethod
    def _state_assignment_metrics_for_unit(
        session_build_results: List[Dict[str, Any]],
        existing: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Rebuild unit counts from committed sessions when their metrics exist."""
        session_build_results = session_build_results or []

        def session_extra(record: Dict[str, Any]) -> Dict[str, Any]:
            if not isinstance(record, dict):
                return {}

            build_result = record.get("build_result")
            if isinstance(build_result, dict):
                nested_extra = build_result.get("extra")
                if isinstance(nested_extra, dict):
                    return nested_extra
                # MemoryBuildResult.to_dict() flattens extra into this mapping.
                return build_result

            persisted_extra = record.get("extra")
            if isinstance(persisted_extra, dict):
                return persisted_extra
            return {}

        has_session_metrics = any(
            all(
                key in session_extra(record)
                for key in (
                    "accepted_claim_count",
                    "state_observation_count",
                    "compiler_calls",
                )
            )
            for record in (session_build_results or [])
        )
        if not has_session_metrics and isinstance(existing, dict):
            # Older checkpoints may have only the aggregate. Preserve it when
            # there are no per-session metrics from which to reconstruct it.
            return copy.deepcopy(existing)
        totals = {
            "accepted_claim_count": 0,
            "state_observation_count": 0,
            "episode_claim_count": 0,
            "history_claim_count": 0,
            "uncompiled_claim_count": 0,
            "state_claims_entering_compiler": 0,
            "compiler_input_claim_count": 0,
            "compiler_calls": 0,
            "compiler_tokens": 0,
            "compiler_input_tokens": 0,
            "compiler_output_tokens": 0,
        }
        sessions = []
        payload_sizes = empty_classifier_payload_size_telemetry()
        final_claim_count = None
        for record in session_build_results:
            if not isinstance(record, dict):
                continue
            extra = session_extra(record)
            for key in totals:
                source_key = {
                    "episode_claim_count": "accepted_episode_claim_count",
                    "history_claim_count": "accepted_history_claim_count",
                }.get(key, key)
                totals[key] += int(extra.get(source_key, 0) or 0)
            if extra.get("final_claim_count") is not None:
                final_claim_count = int(extra["final_claim_count"])
            merge_classifier_payload_size_telemetry(
                payload_sizes, extra.get("classifier_payload_size_telemetry", {})
            )
            sessions.append({
                "source_uid": record.get("source_uid"),
                "session_index": record.get("session_index"),
                "accepted_claim_count": int(extra.get("accepted_claim_count", 0) or 0),
                "state_claim_count": int(extra.get("accepted_state_claim_count", 0) or 0),
                "state_observation_count": int(extra.get("state_observation_count", 0) or 0),
                "episode_claim_count": int(extra.get("accepted_episode_claim_count", 0) or 0),
                "history_claim_count": int(extra.get("accepted_history_claim_count", 0) or 0),
                "uncompiled_claim_count": int(extra.get("uncompiled_claim_count", 0) or 0),
                "state_claims_entering_compiler": int(extra.get("state_claims_entering_compiler", 0) or 0),
                "compiler_calls": int(extra.get("compiler_calls", 0) or 0),
                "compiler_tokens": int(extra.get("compiler_tokens", 0) or 0),
                "final_claim_count": extra.get("final_claim_count"),
            })
        if final_claim_count is None and isinstance(existing, dict):
            final_claim_count = existing.get("final_claim_count")
        total_accepted = totals["accepted_claim_count"]
        total_state = totals["state_observation_count"]
        return {
            "schema_version": 1,
            **totals,
            "state_claim_count": totals["state_observation_count"],
            "final_claim_count": final_claim_count,
            "state_fraction": total_state / total_accepted if total_accepted else 0.0,
            "classifier_calls_per_accepted_claim": (
                totals["compiler_calls"] / total_accepted if total_accepted else 0.0
            ),
            "classifier_calls_per_state_claim": (
                totals["compiler_calls"] / totals["state_claims_entering_compiler"]
                if totals["state_claims_entering_compiler"] else 0.0
            ),
            "per_session": sessions,
            "classifier_payload_size_telemetry": payload_sizes,
        }

    def _build_metrics_report(
        self,
        logs: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Aggregate per-unit telemetry into a report-ready feature breakdown."""
        selected_logs = list(
            logs
            if logs is not None
            else self._combined_memory_build_logs()
        )
        usage_values = []
        candidate_gate_telemetries = []
        state_assignment_units = []
        units = []
        total_wall_time = 0.0
        total_sessions = 0
        complete_telemetry = True
        measured_memory_units = 0
        memory_snapshot_bytes = 0
        previous_memory_bytes: Dict[Any, int] = {}
        latest_memory_by_context: Dict[Any, Dict[str, Any]] = {}
        for log in selected_logs:
            metrics = log.get("build_metrics") or {}
            usage = metrics.get("usage") or {}
            if usage:
                usage_values.append(usage)
            candidate_gate = metrics.get("candidate_gate_telemetry")
            if isinstance(candidate_gate, dict) and candidate_gate.get("schema_version") in {1, 2}:
                candidate_gate_telemetries.append(candidate_gate)
            state_assignment = metrics.get("state_assignment")
            wall_time = float(
                metrics.get("wall_time_seconds", log.get("total_time", 0.0)) or 0.0
            )
            total_wall_time += wall_time
            total_sessions += int(log.get("session_count", 0) or 0)
            legacy_metrics_unavailable = bool(
                metrics.get("legacy_metrics_unavailable", False)
            )
            complete_telemetry = complete_telemetry and not legacy_metrics_unavailable
            context_id = log.get("context_id")
            memory_size = log.get("memory_size") or metrics.get("memory_size")
            unit_memory_size: Optional[Dict[str, Any]] = None
            if isinstance(memory_size, dict) and memory_size.get("bytes") is not None:
                unit_memory_size = copy.deepcopy(memory_size)
                memory_bytes = int(unit_memory_size["bytes"])
                prior_bytes = previous_memory_bytes.get(context_id, 0)
                delta_bytes = memory_bytes - prior_bytes
                unit_memory_size.update({
                    "delta_from_previous_unit_bytes": delta_bytes,
                    "delta_from_previous_unit_mib": round(
                        delta_bytes / (1024 ** 2), 6
                    ),
                })
                previous_memory_bytes[context_id] = memory_bytes
                measured_memory_units += 1
                memory_snapshot_bytes += memory_bytes
                latest_memory_by_context[context_id] = {
                    "unit_id": log.get("unit_id"),
                    "bytes": memory_bytes,
                    "mib": round(memory_bytes / (1024 ** 2), 6),
                }
            session_builds = log.get("session_builds")
            if isinstance(session_builds, list) and session_builds:
                state_assignment = self._state_assignment_metrics_for_unit(
                    session_builds,
                    state_assignment if isinstance(state_assignment, dict) else None,
                )
            units.append({
                "unit_id": log.get("unit_id"),
                "context_id": context_id,
                "session_count": log.get("session_count", 0),
                "wall_time_seconds": round(wall_time, 6),
                "restored_from_snapshot": bool(log.get("restored_from_snapshot", False)),
                "legacy_metrics_unavailable": legacy_metrics_unavailable,
                "memory_size": unit_memory_size,
                "usage": usage,
                "state_assignment": state_assignment,
            })
            if isinstance(state_assignment, dict):
                state_assignment_units.append({
                    "context_id": context_id,
                    "unit_id": log.get("unit_id"),
                    "metrics": state_assignment,
                })

        merged_usage = merge_usage_stats(*usage_values)
        operations = (
            merged_usage.get("operations", {}).get("memorize", {})
        )
        extraction_usage = TokenUsage()
        for operation_name, operation_usage in operations.items():
            if str(operation_name).startswith("memfolio.extract"):
                extraction_usage.merge(TokenUsage.from_dict(operation_usage))
        classifier_usage = TokenUsage.from_dict(
            operations.get("memfolio.update_classify", {})
        )
        compiler_usage = TokenUsage.from_dict(
            operations.get("memfolio.update_repair", {})
        )
        compiler_usage.merge(classifier_usage)
        state_assignment_totals = {
            key: 0
            for key in (
                "accepted_claim_count", "state_observation_count", "episode_claim_count",
                "history_claim_count", "uncompiled_claim_count",
                "state_claims_entering_compiler", "compiler_input_claim_count",
                "compiler_calls", "compiler_tokens", "compiler_input_tokens",
                "compiler_output_tokens",
            )
        }
        per_session_assignment = []
        latest_final_claim_by_context = {}
        payload_size_telemetry = empty_classifier_payload_size_telemetry()
        for item in state_assignment_units:
            assignment = item["metrics"]
            for key in state_assignment_totals:
                state_assignment_totals[key] += int(assignment.get(key, 0) or 0)
            if assignment.get("final_claim_count") is not None:
                latest_final_claim_by_context[item["context_id"]] = int(
                    assignment["final_claim_count"]
                )
            per_session_assignment.extend(assignment.get("per_session", []))
            merge_classifier_payload_size_telemetry(
                payload_size_telemetry,
                assignment.get("classifier_payload_size_telemetry", {}),
            )
        accepted_claims_total = state_assignment_totals["accepted_claim_count"]
        state_observations_total = state_assignment_totals["state_observation_count"]
        state_assignment_report = {
            "schema_version": 1,
            **state_assignment_totals,
            "state_claim_count": state_assignment_totals["state_observation_count"],
            "final_claim_count": sum(latest_final_claim_by_context.values()),
            "state_fraction": (
                state_observations_total / accepted_claims_total
                if accepted_claims_total else 0.0
            ),
            "classifier_calls_per_accepted_claim": (
                state_assignment_totals["compiler_calls"] / accepted_claims_total
                if accepted_claims_total else 0.0
            ),
            "classifier_calls_per_state_claim": (
                state_assignment_totals["compiler_calls"]
                / state_assignment_totals["state_claims_entering_compiler"]
                if state_assignment_totals["state_claims_entering_compiler"] else 0.0
            ),
            "per_session": per_session_assignment,
            "classifier_payload_size_telemetry": payload_size_telemetry,
        }
        token_efficiency = {
            "total_build_tokens": int(
                merged_usage.get("memorize_phase", {}).get("total_tokens", 0) or 0
            ),
            "extraction_input_tokens": extraction_usage.input_tokens,
            "extraction_output_tokens": extraction_usage.output_tokens,
            "extraction_total_tokens": extraction_usage.total_tokens,
            "extraction_calls": extraction_usage.call_count,
            "classifier_input_tokens": classifier_usage.input_tokens,
            "classifier_output_tokens": classifier_usage.output_tokens,
            "classifier_total_tokens": classifier_usage.total_tokens,
            "classifier_calls": classifier_usage.call_count,
            "classifier_avg_input_tokens_per_call": (
                classifier_usage.input_tokens / classifier_usage.call_count
                if classifier_usage.call_count else 0.0
            ),
            "compiler_tokens_including_repair": compiler_usage.total_tokens,
            "compiler_calls": state_assignment_totals["compiler_calls"],
        }
        feature_configuration = self._method_feature_configuration()
        feature_totals: Dict[str, TokenUsage] = {
            "base": TokenUsage(),
            "embedding": TokenUsage(),
        }
        for feature, enabled in feature_configuration["features"].items():
            if enabled and feature != "base_memory":
                feature_totals.setdefault(feature, TokenUsage())
        for operation, usage in operations.items():
            feature = self._feature_for_operation(operation)
            feature_totals.setdefault(feature, TokenUsage()).merge(
                TokenUsage.from_dict(usage)
            )
        scoped_wall_time = sum(
            float(usage.get("wall_time", 0.0) or 0.0)
            for usage in operations.values()
        )
        memorize_totals = dict(merged_usage.get("memorize_phase", {}))
        memorize_totals.pop("wall_time", None)
        memorize_totals.update({
            "wall_time_seconds": round(total_wall_time, 6),
            "scoped_operation_wall_time_seconds": round(scoped_wall_time, 6),
            "unattributed_wall_time_seconds": round(
                max(total_wall_time - scoped_wall_time, 0.0), 6
            ),
        })
        overall_memory_bytes = sum(
            item["bytes"] for item in latest_memory_by_context.values()
        )
        memory_size_report = {
            "schema_version": 1,
            "measurement": "serialized_memory_state",
            "unit": "bytes",
            "available": measured_memory_units > 0,
            "complete": bool(units) and measured_memory_units == len(units),
            "overall_bytes": overall_memory_bytes,
            "overall_mib": round(overall_memory_bytes / (1024 ** 2), 6),
            "unit_snapshot_bytes": memory_snapshot_bytes,
            "unit_snapshot_mib": round(memory_snapshot_bytes / (1024 ** 2), 6),
            "context_count": len({unit.get("context_id") for unit in units}),
            "measured_unit_count": measured_memory_units,
            "by_context": {
                str(context_id): value
                for context_id, value in sorted(
                    latest_memory_by_context.items(),
                    key=lambda item: str(item[0]),
                )
            },
        }
        memorize_totals.update({
            "memory_size_bytes": overall_memory_bytes,
            "memory_size_mib": memory_size_report["overall_mib"],
        })
        report = {
            "schema_version": 2,
            "feature_configuration": feature_configuration,
            "unit_count": len(units),
            "session_count": total_sessions,
            "complete_telemetry": complete_telemetry,
            "totals": memorize_totals,
            "memory_size": memory_size_report,
            "by_feature": {
                feature: usage.to_dict()
                for feature, usage in sorted(feature_totals.items())
            },
            "by_operation": operations,
            "units": units,
            "usage": merged_usage,
            "state_assignment": state_assignment_report,
            "classifier_payload_size_telemetry": payload_size_telemetry,
            "token_efficiency": token_efficiency,
        }
        if candidate_gate_telemetries:
            aggregate = copy.deepcopy(candidate_gate_telemetries[0])
            for telemetry in candidate_gate_telemetries[1:]:
                merge_candidate_gate_telemetry(aggregate, telemetry)
            report["candidate_gate_telemetry"] = aggregate
            report["candidate_gate_telemetry_coverage"] = {
                "schema_version": aggregate.get("schema_version"),
                "v2_feature_coverage_complete": bool(
                    aggregate.get("schema_version") == 2
                    and aggregate.get("feature_coverage_complete", True)
                ),
                "legacy_v1_aggregate_count": len(
                    aggregate.get("legacy_v1_aggregates", [])
                    if aggregate.get("schema_version") == 2
                    else ([aggregate] if aggregate.get("schema_version") == 1 else [])
                ),
            }
        return report

    def _combined_memory_build_logs(self) -> List[Dict[str, Any]]:
        """Return one cumulative build record per evaluation unit."""
        combined: Dict[tuple[Any, Any], Dict[str, Any]] = {}
        for log in getattr(self, "_source_memory_build_logs", []):
            combined[(log.get("context_id"), log.get("unit_id"))] = log
        for log in getattr(self, "_memory_build_logs", []):
            combined[(log.get("context_id"), log.get("unit_id"))] = log
        unit_order = {
            (unit.context_id, unit.unit_id): index
            for index, unit in enumerate(self._get_evaluation_units())
        }
        return sorted(
            combined.values(),
            key=lambda log: unit_order.get(
                (log.get("context_id"), log.get("unit_id")),
                len(unit_order),
            ),
        )

    def _record_source_build_metrics(
        self,
        unit: EvaluationUnit,
        payload: Dict[str, Any],
    ) -> None:
        metrics = payload.get("memory_build_metrics")
        if not isinstance(metrics, dict):
            metrics = {
                "wall_time_seconds": float(
                    payload.get("memory_build_time", 0.0) or 0.0
                ),
                "usage": {},
                "legacy_metrics_unavailable": True,
            }
        logs = getattr(self, "_source_memory_build_logs", None)
        if logs is None:
            self._source_memory_build_logs = []
            logs = self._source_memory_build_logs
        already_attributed = any(
            item.get("context_id") == unit.context_id
            and item.get("unit_id") == unit.unit_id
            for item in logs
        )
        if already_attributed:
            return
        canonical_log = payload.get("memory_build_telemetry")
        if isinstance(canonical_log, dict):
            restored_log = copy.deepcopy(canonical_log)
            restored_log["memory_size"] = copy.deepcopy(
                payload.get("memory_size") or restored_log.get("memory_size")
            )
            logs.append(restored_log)
            usage = (
                (restored_log.get("build_metrics") or {}).get("usage")
                if isinstance(restored_log.get("build_metrics"), dict) else None
            )
            if isinstance(usage, dict):
                self._resumed_usage = merge_usage_stats(
                    getattr(self, "_resumed_usage", {}) or {}, usage
                )
                manager = getattr(self, "_checkpoint_manager", None)
                if manager is not None and not self._uses_unit_atomic_memory_checkpoint():
                    operation_ids = restored_log.get("usage_ledger_operations") or []
                    existing_ids = {
                        row.get("operation_id")
                        for row in manager.get_usage_ledger()
                        if isinstance(row, dict)
                    }
                    session_records = restored_log.get("session_builds") or []
                    recorded_session = False
                    for session_record in session_records:
                        source_uid = session_record.get("source_uid") if isinstance(session_record, dict) else None
                        session_usage = (
                            session_record.get("build_metrics", {}).get("usage")
                            if isinstance(session_record, dict)
                            and isinstance(session_record.get("build_metrics"), dict)
                            else None
                        )
                        if not isinstance(session_usage, dict):
                            continue
                        operation_id = (
                            session_record.get("usage_operation_id")
                            if isinstance(session_record, dict)
                            else None
                        ) or (
                            f"memory:{unit.context_id}:{unit.unit_id}:{source_uid}:build"
                            if source_uid
                            else None
                        )
                        if not operation_id:
                            continue
                        if operation_ids and operation_id not in operation_ids:
                            continue
                        if operation_id not in existing_ids:
                            manager.record_usage(
                                operation_id,
                                phase="memory",
                                operation=(
                                    "build_staged"
                                    if str(operation_id).endswith(":staged_build")
                                    else "build_session"
                                ),
                                usage=session_usage, restored_from_snapshot=True,
                            )
                        recorded_session = True
                    if not recorded_session and (
                        not operation_ids
                        or not any(
                            operation_id in existing_ids for operation_id in operation_ids
                        )
                    ):
                        manager.record_usage(
                            f"memory:{unit.context_id}:{unit.unit_id}:build",
                            phase="memory", operation="build", usage=usage,
                            restored_from_snapshot=True,
                        )
            return
        logs[:] = [
            item for item in logs
            if not (
                item.get("context_id") == unit.context_id
                and item.get("unit_id") == unit.unit_id
            )
        ]
        logs.append({
            "unit_id": unit.unit_id,
            "context_id": unit.context_id,
            "session_count": len(unit.sessions_to_inject),
            "total_time": payload.get("memory_build_time", 0.0),
            "build_metrics": copy.deepcopy(metrics),
            "memory_size": copy.deepcopy(
                payload.get("memory_size") or metrics.get("memory_size")
            ),
            "restored_from_snapshot": True,
            "session_telemetry": copy.deepcopy(
                payload.get("memory_build_telemetry")
                or metrics.get("session_telemetry")
                or metrics.get("sessions")
                or []
            ),
            "feature_configuration": copy.deepcopy(
                payload.get("feature_configuration") or metrics.get("feature_configuration") or {}
            ),
        })
        usage = metrics.get("usage") if isinstance(metrics, dict) else None
        # Snapshot restoration is attribution only. A durable usage ledger is
        # authoritative and prevents replayed source builds being counted again.
        if isinstance(usage, dict) and not already_attributed:
            self._resumed_usage = merge_usage_stats(
                getattr(self, "_resumed_usage", {}) or {}, usage
            )
            manager = getattr(self, "_checkpoint_manager", None)
            if manager is not None and not self._uses_unit_atomic_memory_checkpoint():
                manager.record_usage(
                    f"memory:{unit.context_id}:{unit.unit_id}:build",
                    phase="memory", operation="build", usage=usage,
                    restored_from_snapshot=True,
                )

    def _record_api_failure(
        self,
        phase: str,
        error: Any,
        failure_duration_seconds: Optional[float] = None,
        **context: Any,
    ) -> None:
        """Record provider failures without constructing a metric result."""
        dedupe_id = context.pop("dedupe_id", None)
        operation_id = context.pop("operation_id", None)
        if failure_duration_seconds is None:
            failure_duration_seconds = getattr(
                error,
                "_medmemorybench_api_duration_seconds",
                0.0,
            )
        try:
            failure_duration_seconds = max(float(failure_duration_seconds), 0.0)
        except (TypeError, ValueError):
            failure_duration_seconds = 0.0

        structured = error if isinstance(error, dict) else None
        root_error = (
            error.last_exception
            if isinstance(error, LLMRetryExhaustedError)
            else error
        )
        if structured is not None:
            root_error = None
        failure = {
            "timestamp": datetime.now().isoformat(),
            "phase": phase,
            "error_type": (
                structured.get("error_type", "UnknownError")
                if structured is not None
                else type(error).__name__
            ),
            "error_message": (
                truncate_error_message(structured.get("error_message", ""))
                if structured is not None
                else truncate_error_message(error)
            ),
            **{key: value for key, value in context.items() if value is not None},
        }
        if dedupe_id is not None:
            failure["dedupe_id"] = str(dedupe_id)
        if operation_id is not None:
            failure["operation_id"] = str(operation_id)
        if structured is not None:
            for key in (
                "operation",
                "memory_id",
                "root_error_type",
                "root_error_message",
                "attempts",
                "failure_type",
                "retry_counts",
                "duration_seconds",
            ):
                if structured.get(key) is not None:
                    failure[key] = structured[key]
            for key in ("error_message", "root_error_message"):
                if key in failure:
                    failure[key] = truncate_error_message(failure[key])
        else:
            failure["root_error_type"] = type(root_error).__name__
            failure["root_error_message"] = truncate_error_message(root_error)
        if isinstance(error, LLMRetryExhaustedError):
            failure["attempts"] = error.attempts
            if error.failure_type:
                failure["failure_type"] = error.failure_type
            if error.retry_counts:
                failure["retry_counts"] = error.retry_counts

        # A stable signature groups equivalent terminal failures. The durable
        # occurrence number below distinguishes separate retry rounds that
        # happen to return the same provider error.
        failure_identity = {
            key: value for key, value in failure.items()
            if key not in {"timestamp", "duration_seconds"}
        }
        failure_signature = hashlib.sha256(
            json.dumps(
                failure_identity,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        def record_failure_usage() -> None:
            self._record_failure_usage(failure)

        def store_failure() -> None:
            checkpoint = getattr(self, "_checkpoint_manager", None)
            existing_failures = (
                checkpoint.get_api_failures()
                if checkpoint is not None
                and callable(getattr(checkpoint, "get_api_failures", None))
                else []
            )
            existing_failures = list(existing_failures) + list(
                getattr(self, "_api_failures", [])
            )

            def signature_for(item: Dict[str, Any]) -> str:
                saved_signature = item.get("failure_signature")
                if saved_signature:
                    return str(saved_signature)
                saved_identity = {
                    key: value for key, value in item.items()
                    if key not in {
                        "timestamp", "duration_seconds", "failure_id",
                        "failure_signature", "failure_occurrence",
                    }
                }
                return hashlib.sha256(
                    json.dumps(
                        saved_identity,
                        ensure_ascii=False,
                        sort_keys=True,
                        default=str,
                    ).encode("utf-8")
                ).hexdigest()

            if dedupe_id is not None:
                stable_failure_id = hashlib.sha256(
                    f"medmemorybench.failure:{dedupe_id}".encode("utf-8")
                ).hexdigest()
                prior = next(
                    (
                        item for item in existing_failures
                        if isinstance(item, dict)
                        and item.get("failure_id") == stable_failure_id
                    ),
                    None,
                )
                if prior is not None:
                    if signature_for(prior) != failure_signature:
                        raise ValueError(
                            f"Durable batch failure changed for operation {dedupe_id}"
                        )
                    return
                occurrence = 1
                failure_id = stable_failure_id
            else:
                occurrence = 1 + max(
                    (
                        int(item.get("failure_occurrence", 1) or 1)
                        for item in existing_failures
                        if isinstance(item, dict)
                        and signature_for(item) == failure_signature
                    ),
                    default=0,
                )
                failure_id = hashlib.sha256(
                    f"{failure_signature}:{occurrence}".encode("utf-8")
                ).hexdigest()
            failure["failure_signature"] = failure_signature
            failure["failure_occurrence"] = occurrence
            failure["failure_id"] = failure_id
            if failure_duration_seconds:
                failure["duration_seconds"] = failure_duration_seconds
                self._api_failure_duration_seconds = (
                    getattr(self, "_api_failure_duration_seconds", 0.0)
                    + failure_duration_seconds
                )
            self._api_failures.append(failure)
            if checkpoint is not None:
                record_failure = getattr(checkpoint, "record_api_failure", None)
                if callable(record_failure):
                    record_failure(failure)
                record_failure_usage()

        lock = getattr(self, "_api_failure_lock", None)
        if lock is None:
            store_failure()
        else:
            with lock:
                store_failure()

    def _record_failure_usage(self, failure: Dict[str, Any]) -> None:
        """Commit/reconcile accounting carried by a durable API failure row."""
        phase = str(failure.get("phase") or "query") if isinstance(failure, dict) else "query"
        if (
            self._uses_unit_atomic_memory_checkpoint()
            and phase.startswith(("memory", "memorize"))
        ) or (
            self._uses_final_result_query_checkpoint()
            and phase in {"query", "judge"}
        ):
            # Aborted MemFolio actions are operational failures, not
            # committed scientific usage. A committed query carries its own
            # usage inside the result journal row.
            return
        manager = getattr(self, "_checkpoint_manager", None)
        if manager is None or not isinstance(failure, dict):
            return
        record_usage = getattr(manager, "record_usage", None)
        if not callable(record_usage):
            return
        operation_id = failure.get("operation_id")
        get_usage_record = getattr(manager, "get_usage_record", None)
        if operation_id and callable(get_usage_record):
            operation = get_usage_record(str(operation_id))
            operation_usage = (
                operation.get("usage") if isinstance(operation, dict) else None
            )
            if isinstance(operation_usage, dict):
                try:
                    failed = int(operation_usage.get("failed_attempts", 0) or 0)
                    attempted = int(operation_usage.get("attempted_calls", 0) or 0)
                    failure_attempts = max(int(failure.get("attempts", 1) or 1), 1)
                except (TypeError, ValueError):
                    failed = attempted = failure_attempts = 0
                if failed >= failure_attempts and attempted >= failure_attempts:
                    return
        failure_id = failure.get("failure_id")
        if not failure_id:
            return
        phase_bucket = (
            "memorize" if phase.startswith(("memory", "memorize"))
            else "judge" if "judge" in phase
            else "query"
        )
        try:
            attempts = max(int(failure.get("attempts", 1) or 1), 1)
        except (TypeError, ValueError):
            attempts = 1
        try:
            operation_count = max(int(failure.get("operation_count", 1) or 0), 0)
        except (TypeError, ValueError):
            operation_count = 1
        record_usage(
            f"failure:{failure_id}",
            phase=phase_bucket,
            operation=f"{phase}.failure",
            status="failed",
            usage={
                "attempted_calls": attempts,
                "failed_attempts": attempts,
                "retry_count": max(attempts - 1, 0),
                "operation_count": operation_count,
                "failure_duration_seconds": failure.get("duration_seconds", 0.0),
            },
            failure_id=failure_id,
        )

    @staticmethod
    def _run_api_call(operation, *args, **kwargs):
        """Attach elapsed time to an API exception without changing its type."""
        tracker = get_usage_tracker()
        failure_duration_before = tracker.current_failure_duration()
        started_at = time.perf_counter()
        try:
            return operation(*args, **kwargs)
        except LLMAPIError as error:
            elapsed = time.perf_counter() - started_at
            tracked_failure_duration = max(
                tracker.current_failure_duration() - failure_duration_before,
                0.0,
            )
            previous_duration = getattr(
                error,
                "_medmemorybench_api_duration_seconds",
                0.0,
            )
            error._medmemorybench_api_duration_seconds = (
                max(float(previous_duration), 0.0)
                + max(elapsed - tracked_failure_duration, 0.0)
            )
            raise

    def _drain_memory_api_failures(self, context_id: Any) -> List[Dict[str, Any]]:
        """Collect retry-exhausted build calls even when a build aborts."""
        manager = getattr(self, "agent_manager", None)
        agent = getattr(manager, "_agent", None)
        getter = getattr(agent, "_get_memory_system", None)
        if not callable(getter):
            return []
        system = getter(context_id)
        drain = getattr(system, "drain_api_failure_events", None)
        return list(drain()) if callable(drain) else []

    def _init_dataset(self) -> None:
        self._log(f"Loading dataset: {self.dataset_config.dataset_name}")
        data_dir = PROJECT_ROOT / self.dataset_config.data_root_dir

        self.dataset = MedMemoryBenchDataset(
            data_dir=data_dir,
            config={
                "evaluation_mode": self.dataset_config.evaluation_mode,
                "persona_ids": self.dataset_config.persona_ids,
                "max_personas": self.dataset_config.max_personas,
                "max_sessions_per_persona": self.dataset_config.max_sessions_per_persona,
                "evaluation_interval": self.dataset_config.evaluation_interval,
                "inject_noise": self.dataset_config.inject_noise,
                "query_types": [qt.name for qt in self.dataset_config.query_types] if self.dataset_config.query_types else None,
            }
        )
        self.dataset.load()
        self._source_uid_to_benchmark_session_id = {
            persona_id: self.dataset.get_source_identity_mapping(persona_id)
            for persona_id in self.dataset.get_persona_ids()
        }
        if self.dataset_config.evaluation_mode == "merged":
            self._source_uid_to_benchmark_session_id[0] = (
                self.dataset.get_all_source_identity_mappings()
            )
        self._evaluation_units = list(self.dataset.get_evaluation_units())
        if self._checkpoint_manager is not None:
            self._checkpoint_manager.set_query_order(self._evaluation_units)
        self._evaluation_total_sessions = sum(
            len(unit.sessions_to_inject) for unit in self._evaluation_units
        )
        self._evaluation_total_queries = sum(
            len(unit.queries_to_evaluate) for unit in self._evaluation_units
        )

        self._log(
            f"Dataset ready | sessions={self._evaluation_total_sessions} | "
            f"queries={self._evaluation_total_queries} | "
            f"mode={self.dataset_config.evaluation_mode} | "
            f"interval={self.dataset_config.evaluation_interval}"
        )

    def _should_enable_checkpoint(self) -> bool:
        return self.dataset_config.evaluation_mode == "independent"

    def _is_memfolio_method(self) -> bool:
        return str(
            getattr(getattr(self, "method_config", None), "method_name", "")
        ).lower() == "memfolio"

    def _uses_unit_atomic_memory_checkpoint(self) -> bool:
        """Use complete evaluation-unit snapshots as MemFolio recovery points."""
        return self._is_memfolio_method()

    def _uses_final_result_query_checkpoint(self) -> bool:
        """Use the result journal as the sole realtime MemFolio query commit."""
        if not self._is_memfolio_method():
            return False
        if not getattr(self, "query_batch_enabled", getattr(self, "batch_api", False)):
            return True
        method_config = getattr(self, "method_config", None)
        model_config = getattr(method_config, "model", None)
        retrieval_config = getattr(method_config, "retrieval_config", {})
        planner_mode = (
            retrieval_config.get("planner_mode", "off")
            if isinstance(retrieval_config, dict)
            else "off"
        )
        batch_queries_available = (
            is_batch_provider(getattr(model_config, "provider", None))
            and planner_mode != "iterative"
        )
        return not batch_queries_available

    def _session_level_force_resume(self) -> bool:
        """Use forced session skipping only for backends without snapshots."""
        method_name = str(
            getattr(getattr(self, "method_config", None), "method_name", "")
        ).lower()
        return bool(getattr(self, "force_resume", False) and method_name != "memfolio")

    def _get_evaluation_units(self) -> List[EvaluationUnit]:
        """Return the loaded units without consuming the dataset iterator twice."""
        cached = getattr(self, "_evaluation_units", None)
        if cached:
            return list(cached)
        if getattr(self, "dataset", None) is None:
            return []
        return list(self.dataset.get_evaluation_units())

    def _persona_queries_completed(self, persona_id: int) -> bool:
        """Return whether every selected query for a persona is checkpointed."""
        checkpoint = getattr(self, "_checkpoint_manager", None)
        if checkpoint is None:
            return True
        units = [unit for unit in self._get_evaluation_units() if unit.context_id == persona_id]
        if self.execution_stage == "query" and self._memory_unit_ids is not None:
            units = [unit for unit in units if unit.unit_id in self._memory_unit_ids]
        if getattr(self, "append", False) and self._append_target_index is not None:
            units = [unit for unit in units if unit in self._get_evaluation_units()[: self._append_target_index + 1]]
        return all(
            checkpoint.is_query_completed(query.query_id, persona_id=persona_id)
            for unit in units
            for query in unit.queries_to_evaluate
        )

    def _all_selected_queries_completed(self) -> bool:
        checkpoint = getattr(self, "_checkpoint_manager", None)
        if checkpoint is None:
            return True
        units = self._get_evaluation_units()
        if self.execution_stage == "query" and self._memory_unit_ids is not None:
            units = [unit for unit in units if unit.unit_id in self._memory_unit_ids]
        if getattr(self, "append", False) and self._append_target_index is not None:
            units = [unit for unit in units if unit in self._get_evaluation_units()[: self._append_target_index + 1]]
        return all(
            checkpoint.is_query_completed(query.query_id, persona_id=unit.context_id)
            for unit in units
            for query in unit.queries_to_evaluate
        )

    def _prepare_append_plan(self) -> None:
        """Resolve the append target and validate the source snapshot prefix."""
        if not getattr(self, "append", False):
            return
        if self.dataset_config.evaluation_mode != "independent":
            raise ValueError("--append currently requires independent evaluation mode")
        if self.memory_source_run_dir is None:
            raise ValueError("--append requires a memory source run")
        if getattr(self, "append_persona", None) is None or getattr(self, "append_unit", None) is None:
            raise ValueError("--append requires both --persona and --unit")

        units = self._get_evaluation_units()
        target_matches = [
            (index, unit)
            for index, unit in enumerate(units)
            if unit.context_id == getattr(self, "append_persona", None)
            and unit.unit_id == getattr(self, "append_unit", None)
        ]
        if len(target_matches) != 1:
            raise ValueError(
                f"Append target persona={getattr(self, 'append_persona', None)}, "
                f"unit={getattr(self, 'append_unit', None)} "
                "does not identify exactly one evaluation unit in the stored dataset"
            )
        target_index, target_unit = target_matches[0]
        self._append_target_index = target_index
        self._append_target_unit_id = target_unit.unit_id
        target_key = (target_unit.context_id, target_unit.unit_id)

        manifest_path = self.memory_source_run_dir / "memory" / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Cannot read append source manifest {manifest_path}: {truncate_error_message(exc)}"
            ) from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("format") != "medmemorybench.memory_manifest"
            or manifest.get("version") != 1
            or manifest.get("status") not in {"building", "complete"}
        ):
            raise ValueError(f"Append source manifest is unavailable or invalid: {manifest_path}")

        unit_lookup = {(unit.context_id, unit.unit_id): index for index, unit in enumerate(units)}
        unit_order = unit_lookup

        # MemFolio append runs must keep the exact source prefix selected
        # when the child was created. A building parent can grow while the
        # child is stopped, so its current endpoint is not a safe resume point.
        frozen_prefix = None
        if self._is_memfolio_method():
            child_manifest_path = self._memory_snapshot_root() / "manifest.json"
            if child_manifest_path.exists():
                try:
                    child_manifest = json.loads(
                        child_manifest_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"Cannot read append child manifest {child_manifest_path}: "
                        f"{truncate_error_message(exc)}"
                    ) from exc
                child_append = (
                    child_manifest.get("append")
                    if isinstance(child_manifest, dict)
                    else None
                )
                if not isinstance(child_append, dict):
                    raise ValueError(
                        f"Existing MemFolio memory run is not an append child: "
                        f"{child_manifest_path}"
                    )
                if (
                    child_append.get("source_run_id") != self.memory_source_run_dir.name
                    or child_append.get("source_build_id") != manifest.get("build_id")
                    or child_append.get("target_persona") != target_unit.context_id
                    or child_append.get("target_unit") != target_unit.unit_id
                ):
                    raise ValueError(
                        "Existing MemFolio append run does not match its source "
                        "or target; refusing to reconcile a different source prefix"
                    )
                frozen_prefix = child_append.get("source_prefix")
                if not isinstance(frozen_prefix, list):
                    raise ValueError(
                        "Existing MemFolio append run has no frozen source prefix; "
                        "create a new append run instead of resuming it"
                    )
                if child_append.get("source_snapshot_count") != len(frozen_prefix):
                    raise ValueError(
                        "Existing MemFolio append source prefix count is inconsistent"
                    )

        records: Dict[tuple[int, int], Dict[str, Any]] = {}
        processed_indices: List[int] = []
        source_snapshots = manifest.get("snapshots", [])
        if not isinstance(source_snapshots, list):
            raise ValueError(f"Append source manifest has an invalid snapshot list: {manifest_path}")
        for record in source_snapshots:
            if not isinstance(record, dict):
                raise ValueError(f"Append source manifest contains an invalid snapshot record: {manifest_path}")
            try:
                key = (int(record["context_id"]), int(record["unit_id"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Append source snapshot record is missing its unit identity: {manifest_path}") from exc
            if key not in unit_lookup:
                raise ValueError(
                    f"Append source snapshot {key} does not belong to the stored dataset configuration"
                )
            if key in records:
                raise ValueError(f"Append source contains duplicate snapshot record {key}")
            records[key] = record
            processed_indices.append(unit_lookup[key])

        processed_indices.sort()
        if processed_indices:
            expected_prefix = list(range(processed_indices[-1] + 1))
            if processed_indices != expected_prefix:
                raise ValueError(
                    "Append source snapshots are not a contiguous evaluation prefix; "
                    "repair or rebuild the source run before appending"
                )

        if frozen_prefix is None and self._is_memfolio_method():
            records = {
                key: record
                for key, record in records.items()
                if unit_order[key] <= target_index
            }
        elif frozen_prefix is not None:
            frozen_records: Dict[tuple[int, int], Dict[str, Any]] = {}
            required_fields = (
                "context_id", "unit_id", "path", "integrity_hash",
                "memory_state_sha256", "embedding_sha256",
            )
            for frozen_record in frozen_prefix:
                if not isinstance(frozen_record, dict):
                    raise ValueError("MemFolio append source prefix contains an invalid record")
                try:
                    key = (
                        int(frozen_record["context_id"]),
                        int(frozen_record["unit_id"]),
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        "MemFolio append source prefix record is missing its unit identity"
                    ) from exc
                if key not in unit_order:
                    raise ValueError(
                        f"MemFolio append source prefix has a duplicate or unknown unit {key}"
                    )
                if unit_order[key] != len(frozen_records) or unit_order[key] > target_index:
                    raise ValueError(
                        "MemFolio append source prefix is not a contiguous prefix "
                        f"through the target: {key}"
                    )
                current_record = records.get(key)
                if current_record is None or any(
                    frozen_record.get(field) != current_record.get(field)
                    for field in required_fields
                ):
                    raise ValueError(
                        f"MemFolio append source snapshot {key} changed after the "
                        "child prefix was frozen"
                    )
                frozen_records[key] = {
                    field: frozen_record.get(field)
                    for field in required_fields
                }
            records = frozen_records

        self._append_target_reached = target_key in records

        self._append_source_manifest = manifest
        self._append_source_snapshot_records = records
        self._append_source_snapshot_keys = set(records)

    def _init_checkpoint_manager(self) -> None:
        config_hash = (
            compute_query_config_hash(self.method_config, self.dataset_config)
            if self.execution_stage == "query"
            else compute_config_hash(self.method_config, self.dataset_config)
        )

        self._checkpoint_manager = MedMemoryBenchCheckpointManager(
            method_name=self.method_config.method_name,
            model_name=self.method_config.model.name,
            checkpoint_dir=self.output_dir / "checkpoints",
            config_hash=config_hash,
            config_hash_kind=("query" if self.execution_stage == "query" else "build"),
            memfolio_unit_atomic=self._uses_unit_atomic_memory_checkpoint(),
            result_journal_only=self._uses_final_result_query_checkpoint(),
        )
        self._checkpoint_enabled = True

    def _try_resume_from_checkpoint(self) -> bool:
        if not self._checkpoint_manager or not self._checkpoint_manager.exists():
            self._log("No checkpoint found, starting from scratch")
            return False

        checkpoint = self._checkpoint_manager.load()
        if checkpoint is None:
            raise RuntimeError(
                "Checkpoint and previous-good backup are unavailable or corrupted; "
                "recovery data was preserved and must be repaired or quarantined"
            )

        if self._checkpoint_manager.recovered_from_backup:
            self._log(
                "Primary checkpoint was corrupted; restored the previous-good backup.",
                level="WARNING",
            )

        config_matches = self._checkpoint_manager.validate_config()
        if checkpoint.judge_refresh.get("pending") and not getattr(self, "refresh_judge", False):
            raise ValueError("Judge refresh is incomplete; resume with --refresh-judge")
        if checkpoint.judge_refresh.get("pending") and checkpoint.judge_refresh.get("judge_fingerprint") != self._judge_fingerprint():
            raise ValueError("Finish the pending judge refresh with its configured judge before changing judges again")
        if getattr(self, "refresh_judge", False):
            run_config = json.loads((self.output_dir / "run_config.json").read_text(encoding="utf-8"))
            original = run_config.get("original_config_snapshot") or run_config
            if not judge_refresh_configs_compatible(original, self.method_config, self.dataset_config, self.execution_stage):
                raise ValueError("Judge refresh requires compatible query and memory-build configurations")
            if not config_matches:
                from src.config import method_config_from_snapshot, dataset_config_from_snapshot
                from benchmarks.medmemorybench.checkpoint import compute_build_config_hash
                stored_method = method_config_from_snapshot(original["method_config"])
                stored_dataset = dataset_config_from_snapshot(original["dataset_config"])
                known_hashes = {compute_build_config_hash(stored_method, stored_dataset),
                                compute_legacy_query_config_hash(stored_method, stored_dataset)}
                judges = [original["judge_configuration"], run_config["judge_configuration"]]
                for item in run_config.get("judge_refresh_history", []):
                    judges.extend([item["from_configuration"], item["to_configuration"]])
                known_hashes.update(compute_query_config_hash(
                    stored_method, stored_dataset, judge_configuration=judge
                ) for judge in judges)
                if not checkpoint.config_hash or checkpoint.config_hash not in known_hashes:
                    raise ValueError("Checkpoint hash does not match the stored run configuration")
            # The answer batch namespace must survive adoption of the new query
            # hash. Judge manifests already have an independent judge identity.
            if "answer_batch_manifest_config_hash" not in checkpoint.judge_refresh:
                original_judge = original["judge_configuration"]
                roles = (self.method_config.model.batch,
                         (self.method_config.memorize_model or self.method_config.model).batch,
                         original_judge.get("batch", True))
                base_hash = checkpoint.config_hash
                if self.execution_stage == "query" and checkpoint.config_hash_kind != "query":
                    from src.config import method_config_from_snapshot, dataset_config_from_snapshot
                    base_hash = compute_query_config_hash(
                        method_config_from_snapshot(original["method_config"]),
                        dataset_config_from_snapshot(original["dataset_config"]),
                        judge_configuration=original_judge,
                    )
                if roles != (True, True, True):
                    base_hash += hashlib.sha256(repr(roles).encode()).hexdigest()[:12]
                scope = self._checkpoint_manager.get_batch_manifest_scope()
                checkpoint.judge_refresh["answer_batch_manifest_config_hash"] = base_hash + scope.replace("-", "")
            checkpoint.judge_refresh.update({
                "pending": True, "judge_fingerprint": self._judge_fingerprint(),
                "original_judge_fingerprint": compute_judge_config_hash(original["judge_configuration"]),
                "original_judge_configuration": original["judge_configuration"],
            })
            self._checkpoint_manager.save()
            config_matches = True
        if (
            not config_matches
            and self.execution_stage == "query"
            and getattr(checkpoint, "config_hash_kind", "build") == "build"
        ):
            # Pre-version checkpoints used the build hash for query work. A
            # build hash alone cannot prove that answer/retrieval/judge
            # semantics are unchanged, so migration is allowed only when the
            # stored run configuration lets us compare the full query hash.
            from benchmarks.medmemorybench.checkpoint import compute_build_config_hash
            legacy_compatible = False
            try:
                from src.config import method_config_from_snapshot, dataset_config_from_snapshot
                run_config = json.loads((self.output_dir / "run_config.json").read_text(encoding="utf-8"))
                original = run_config.get("original_config_snapshot") or run_config
                stored_method = method_config_from_snapshot(original["method_config"])
                stored_dataset = dataset_config_from_snapshot(original["dataset_config"])
                stored_judge = original.get("judge_configuration")
                if stored_judge is None:
                    stored_judge = run_config.get("judge_configuration")
                current_judge = judge_configuration_snapshot(
                    getattr(self, "resolved_judge_model", None)
                    or resolve_judge_model_config(getattr(self, "method_config", None), get_api_config())
                )
                old_query_hash = compute_legacy_query_config_hash(stored_method, stored_dataset)
                judge_identity_matches = (
                    isinstance(stored_judge, dict)
                    and isinstance(current_judge, dict)
                    and stored_judge == current_judge
                )
                legacy_compatible = (
                    checkpoint.config_hash in {
                        compute_build_config_hash(stored_method, stored_dataset),
                        old_query_hash,
                    }
                    and compute_query_config_hash(stored_method, stored_dataset)
                    == compute_query_config_hash(self.method_config, self.dataset_config)
                    and judge_identity_matches
                )
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                # Keep the original checkpoint intact when the old semantic
                # configuration cannot be reconstructed safely.
                legacy_compatible = False
            if legacy_compatible:
                checkpoint.config_hash = self._checkpoint_manager.config_hash
                checkpoint.config_hash_kind = "query"
                checkpoint.config_hash_version = 2
                self._checkpoint_manager.save()
                config_matches = True
        force_requested = bool(getattr(self, "force_resume", False))
        force_resume = self._session_level_force_resume()
        method_name = str(
            getattr(getattr(self, "method_config", None), "method_name", "")
        ).lower()
        if (
            not config_matches
            and force_requested
            and method_name == "memfolio"
        ):
            raise ValueError(
                f"Cannot force-resume a {self._memory_method_label()} run after "
                "memory-build configuration changes. Resume with the stored "
                "configuration or start a new run."
            )
        if not config_matches and not force_requested:
            raise ValueError(
                "Checkpoint configuration is incompatible with this invocation; "
                "recovery data was preserved. Start a new run explicitly."
            )

        if not config_matches:
            self._log(
                "Config changed; --force is keeping the existing checkpoint and "
                "continuing with the new configuration.",
                level="WARNING",
            )
            self._checkpoint_manager.adopt_config_hash()

        if not self._checkpoint_manager.is_independent_mode():
            self._log("Checkpoint not in independent mode, cannot resume")
            return False

        resume_info = self._checkpoint_manager.get_resume_info()
        if force_resume and resume_info.get("active_session_id") is not None:
            raise RuntimeError(
                "Cannot safely force-resume because the last session may already have "
                "committed to the persistent memory backend. Resolve or rebuild that "
                "backend before resuming."
            )

        if not self._uses_unit_atomic_memory_checkpoint():
            rollback = self._checkpoint_manager.rollback_incomplete_session()
            if rollback is not None:
                self._log(
                    f"Rolled back unfinished session {rollback['session_id']} "
                    f"from evaluation unit {rollback['unit_id']}; it will be retried.",
                    level="WARNING",
                )

        self._load_checkpoint_results()
        if getattr(self, "refresh_judge", False):
            checkpoint.config_hash = self._checkpoint_manager.config_hash
            checkpoint.config_hash_kind = self._checkpoint_manager.config_hash_kind
            checkpoint.judge_refresh["pending"] = False
            self._checkpoint_manager.save()
        self._resumed_runtime_seconds = self._checkpoint_manager.get_accumulated_runtime()

        info = self._checkpoint_manager.get_resume_info()
        if force_resume:
            self._force_resume_persona_id = info["current_persona"]
            self._log(
                "Forced session-level resume trusts the memory backend to retain all "
                "sessions recorded by the checkpoint.",
                level="WARNING",
            )
        self._log("=" * 50)
        self._log("Resuming from checkpoint")
        self._log(f"  Checkpoint ID: {info['checkpoint_id'][:8]}...")
        self._log(f"  Completed Personas: {info['completed_personas']}/{info['total_personas']}")
        self._log(f"  Completed Queries: {info['completed_queries']}/{info['total_queries']}")
        if info['current_persona'] is not None:
            resume_action = "continuing stored memory" if force_resume else "rebuilding memory"
            self._log(
                f"  Current Persona: {info['current_persona']} "
                f"({info['current_persona_completed_queries']} queries done, "
                f"{info['current_persona_injected_sessions']} sessions injected, "
                f"{resume_action})"
            )
        self._log("=" * 50)

        return True

    def _create_new_checkpoint(self) -> None:
        if not self._checkpoint_manager:
            return

        total_personas = len(self.dataset.get_persona_ids())
        total_queries = self._expected_query_count()

        self._checkpoint_manager.create(
            total_personas=total_personas,
            total_queries=total_queries,
            evaluation_mode=self.dataset_config.evaluation_mode,
        )
        self._log(f"Created checkpoint: {self._checkpoint_manager.checkpoint_path}")

    def _judge_fingerprint(self) -> str:
        return compute_judge_config_hash(
            getattr(self, "resolved_judge_model", None)
            or resolve_judge_model_config(getattr(self, "method_config", None), get_api_config())
        )

    def _judge_result_current(self, result: Dict[str, Any]) -> bool:
        details = result.get("details") or {}
        checkpoint = getattr(getattr(self, "_checkpoint_manager", None), "_checkpoint", None)
        legacy_fingerprint = checkpoint.judge_refresh.get("original_judge_fingerprint") if checkpoint else None
        fingerprint = details.get("judge_fingerprint", legacy_fingerprint)
        if result.get("score") is None and not details.get("result_revision"):
            return False  # An original judge failure is eligible for explicit refresh.
        return fingerprint == self._judge_fingerprint()

    def _commit_refreshed_judge(self, result: MetricResult, persona_id: int, unit_id: int,
                                saved: Dict[str, Any]) -> None:
        """Use the result journal as the refresh checkpoint, outside query states."""
        manager = self._checkpoint_manager
        old_details = saved.get("details") or {}
        history = copy.deepcopy(old_details.get("judge_usage_history", []))
        old_usage = (old_details.get("execution_usage") or {}).get("judge")
        if isinstance(old_usage, dict):
            history.append({"judge_fingerprint": old_details.get("judge_fingerprint", ""),
                            "judge_generation": old_details.get("judge_generation"),
                            "usage": old_usage})
        result.details["judge_usage_history"] = history
        result.details["judge_generation"] = int(old_details.get("result_revision", 0)) + 1
        manager.mark_query_completed(result.query_id, result.to_dict(), persona_id=persona_id, replace=True)
        self._restore_refresh_usage(persona_id, unit_id, result.to_dict())

    def _restore_refresh_usage(self, persona_id: int, unit_id: int, saved: Dict[str, Any]) -> None:
        """Reconcile usage even if the process stopped just after the result fsync."""
        details = saved.get("details") or {}
        entries = list(details.get("judge_usage_history", []))
        usage = (details.get("execution_usage") or {}).get("judge")
        if isinstance(usage, dict):
            entries.append({"judge_fingerprint": details.get("judge_fingerprint", ""),
                            "judge_generation": details.get("judge_generation"), "usage": usage})
        for entry in entries:
            fingerprint = entry["judge_fingerprint"]
            suffix = f"judge:{fingerprint}:judge" if fingerprint else "judge"
            if fingerprint and entry.get("judge_generation") is not None:
                suffix = f"judge:{fingerprint}:revision:{entry['judge_generation']}:judge"
            self._checkpoint_manager.record_usage(
                f"query:{persona_id}:{unit_id}:{saved['query_id']}:{suffix}",
                phase="judge", operation="judge", usage=entry["usage"],
            )

    def _refresh_judge_results(self) -> None:
        """Rejudge durable answers before authoritative results enter collectors."""
        manager = self._checkpoint_manager
        queries = {(unit.context_id, str(query.query_id)): (unit, query)
                   for unit in self._get_evaluation_units() for query in unit.queries_to_evaluate}
        # Current-judge saved batches retain their full request set, including
        # already committed revisions, so remote manifest validation still works.
        self._load_deferred_judges()
        completed_results = manager.get_completed_results()
        completed_by_key = {(persona_id, str(saved["query_id"])): saved
                            for persona_id, results in completed_results.items() for saved in results}
        for item in self._deferred_judges:
            saved = completed_by_key.get((item["persona_id"], str(item["query_id"])))
            if saved is not None and not self._judge_result_current(saved):
                item.setdefault("refresh_result", saved)
        deferred_keys = {(item["persona_id"], str(item["query_id"])) for item in self._deferred_judges}
        for persona_id, results in completed_results.items():
            with progress_iter(
                self, results, f"Judge refresh [context {persona_id}]",
            ) as progress_items:
                for saved in progress_items:
                    unit, query = queries[(persona_id, str(saved["query_id"]))]
                    if self.metrics_calculator.get_metric_name(query.query_type) not in LLM_JUDGE_METRICS:
                        continue
                    failure = (saved.get("details") or {}).get("failure") or {}
                    if failure.get("stage") in {"answer", "preparation"}:
                        continue  # No durable method answer exists for this failure.
                    if self._judge_result_current(saved):
                        self._restore_refresh_usage(persona_id, unit.unit_id, saved)
                        continue
                    if (persona_id, str(query.query_id)) in deferred_keys:
                        continue
                    result = self._score_agent_response(
                        query, {"output": saved["model_output"], "query_time": saved.get("query_time", 0.0),
                                "retrieved_memories": saved.get("retrieved_memories", []),
                                "retrieved_count": saved.get("retrieved_count", 0)},
                        context_id=persona_id, unit_id=unit.unit_id,
                        memory_construction_time=saved.get("memory_construction_time", 0.0),
                        artifact_references={key: value for key, value in (saved.get("details", {}).get("artifact_references") or {}).items()
                                             if key != "judge"},
                        execution_usage={key: value for key, value in (saved.get("details", {}).get("execution_usage") or {}).items()
                                         if not key.startswith("judge")},
                        saved_details=saved.get("details") or {},
                        judge_state_callback=lambda result, p=persona_id, u=unit.unit_id, s=saved:
                            self._commit_refreshed_judge(result, p, u, s),
                    )
                    if result is None:
                        self._deferred_judges[-1]["refresh_result"] = saved
        if self._deferred_judges:
            for item in self._complete_deferred_judges():
                # Pending answers from the old judge batch are method-complete
                # but may have no result journal row yet.
                if not manager.is_query_completed(item["result"].query_id, persona_id=item["persona_id"]):
                    manager.mark_query_completed(item["result"].query_id, item["result"].to_dict(), persona_id=item["persona_id"])
            self._clear_deferred_judges()

    def _load_checkpoint_results(self) -> None:
        if not self._checkpoint_manager:
            return

        # A result state is committed before the result journal/checkpoint
        # publication.  If the process stops in that narrow interval, promote
        # the durable JUDGE_COMPLETE/RESULT_COMPLETE payload into the normal
        # result journal before rebuilding aggregators.  This prevents a
        # scientifically complete query from being silently replayed.
        # Realtime MemFolio treats the fsynced result row as the only query
        # commit. Do not load the legacy intermediate-state journal on that
        # path; it is used by the other resumable adapters.
        query_states = (
            {}
            if self._uses_final_result_query_checkpoint()
            else self._checkpoint_manager.get_query_states()
        )
        for state in query_states.values():
            payload = state.get("payload")
            state_key = str(state.get("key", ""))
            if isinstance(payload, dict):
                # Provider output and its usage can be committed in adjacent
                # durable writes. Reconcile every usage payload carried by the
                # query state before reports become ledger-authoritative.
                state_usage = {
                    name: payload[name]
                    for name in ("preparation_usage", "answer_usage")
                    if isinstance(payload.get(name), dict)
                }
                result_payload = payload.get("result")
                result_details = (
                    result_payload.get("details")
                    if isinstance(result_payload, dict) else None
                )
                execution_usage = (
                    result_details.get("execution_usage")
                    if isinstance(result_details, dict) else None
                )
                if isinstance(execution_usage, dict):
                    state_usage.update(execution_usage)
                if state_usage:
                    self._record_query_usage(
                        state_key, state_usage,
                        judge_fingerprint=(result_details or {}).get("judge_fingerprint", ""),
                    )

            if state.get("state") not in {"JUDGE_COMPLETE", "RESULT_COMPLETE"}:
                continue
            result_payload = payload.get("result") if isinstance(payload, dict) else None
            parts = state_key.split(":", 2)
            if (
                len(parts) == 3
                and isinstance(result_payload, dict)
                and result_payload.get("query_id") is not None
                and not self._checkpoint_manager.is_query_completed(
                    str(result_payload["query_id"]), persona_id=int(parts[0])
                )
            ):
                self._checkpoint_manager.mark_query_completed(
                    str(result_payload["query_id"]),
                    result_payload,
                    persona_id=int(parts[0]),
                )

        if getattr(self, "refresh_judge", False) and not self.dry_run:
            self._refresh_judge_results()
        completed_results = self._checkpoint_manager.get_completed_results()
        get_api_failures = getattr(self._checkpoint_manager, "get_api_failures", None)
        self._api_failures = get_api_failures() if callable(get_api_failures) else []
        self._api_failure_duration_seconds = sum(
            float(item.get("duration_seconds", 0.0) or 0.0)
            for item in self._api_failures
        )
        for failure in self._api_failures:
            self._record_failure_usage(failure)

        resumed_usage = []
        self._source_memory_build_logs = [
            copy.deepcopy(item)
            for item in self._checkpoint_manager.get_completed_memory_builds()
            if isinstance(item, dict)
        ]

        unit_order = {
            (unit.context_id, query.query_id): (index, query_index)
            for index, unit in enumerate(self._get_evaluation_units())
            for query_index, query in enumerate(unit.queries_to_evaluate)
        }
        ordered_results = sorted(
            (
                (persona_id, result_dict)
                for persona_id, results in completed_results.items()
                for result_dict in results
            ),
            key=lambda item: unit_order.get(
                (item[0], item[1].get("query_id")), (10**9, 10**9)
            ),
        )
        for persona_id, result_dict in ordered_results:
            if isinstance(result_dict.get("details"), dict):
                execution_usage = result_dict["details"].get("execution_usage")
                if isinstance(execution_usage, dict):
                    resumed_usage.append(execution_usage)
            result = MetricResult.from_dict(result_dict)
            self.aggregator.add_result(result)
            self.result_collector.add_result(result, persona_id)

        completed_keys = {
            (str(persona_id), str(result_dict.get("query_id")))
            for persona_id, result_dict in ordered_results
        }
        for state in query_states.values():
            key = str(state.get("key", ""))
            parts = key.split(":", 2)
            if len(parts) != 3 or (parts[0], parts[2]) in completed_keys:
                continue
            payload = state.get("payload")
            if not isinstance(payload, dict):
                continue
            if state.get("state") in {"JUDGE_COMPLETE", "RESULT_COMPLETE"}:
                result_payload = payload.get("result")
                details = result_payload.get("details") if isinstance(result_payload, dict) else None
                usage = details.get("execution_usage") if isinstance(details, dict) else None
                if isinstance(usage, dict):
                    resumed_usage.append(usage)
                continue
            for name in ("preparation_usage", "answer_usage"):
                if isinstance(payload.get(name), dict):
                    resumed_usage.append(payload[name])

        for build_log in self._source_memory_build_logs:
            metrics = build_log.get("build_metrics")
            if isinstance(metrics, dict) and isinstance(metrics.get("usage"), dict):
                resumed_usage.append(metrics["usage"])
        self._resumed_usage = merge_usage_stats(*resumed_usage) if resumed_usage else {}

    def _init_agent_for_context(self, context_id: int, force_new: bool = True) -> None:
        if force_new or self.agent_manager is None:
            # Clean up old agent's resources before creating new one
            if self.agent_manager is not None:
                try:
                    # Reset releases resources (closes Qdrant client, etc.)
                    self.agent_manager.reset()

                    # Explicitly delete old agent manager to release all references
                    old_manager = self.agent_manager
                    self.agent_manager = None
                    del old_manager

                    # Force garbage collection to release resources
                    import gc
                    gc.collect()

                    # Give time for resources to be fully released
                    import time
                    time.sleep(1.0)
                except Exception as e:
                    self._log(
                        f"Failed to reset previous agent: {truncate_error_message(e)}",
                        level="WARNING",
                    )

            self.agent_manager = AgentManager(
                method_config=self.method_config,
                dataset_config=self.dataset_config,
                batch_api=getattr(self, "memorize_batch_enabled", self.batch_api),
                batch_gcs_uri=getattr(self, "batch_gcs_uri", None),
                batch_wait=getattr(self, "batch_wait", False),
                workers=self.workers,
                batch_manifest_dir=self.output_dir / "batch",
                batch_config_hash=self._batch_manifest_config_hash(),
                batch_progress_callback=self._log,
                query_only=self.execution_stage == "query",
            )

        self.agent_manager.set_context_id(context_id)

    def _batch_config_hash(self) -> str:
        if getattr(self, "execution_stage", "all") == "query":
            return compute_query_config_hash(self.method_config, self.dataset_config)
        return compute_config_hash(self.method_config, self.dataset_config)

    def _query_compiler_cache_config(self) -> Dict[str, Any]:
        retrieval = (getattr(self.method_config, "raw_config", {}) or {}).get("retrieval_config", {})
        configured_path = retrieval.get("query_compiler_plan_cache_path")
        return {
            "enabled": bool(retrieval.get("query_compiler_plan_cache_enabled", True)),
            "path": Path(configured_path) if configured_path else self.output_dir / "query_compiler_plans.jsonl",
        }

    def _query_compiler_cache_fingerprint_payload(
        self, question: str, reference_time: Optional[str] = None, *, include_max_tokens: bool = True,
    ) -> Dict[str, Any]:
        """Return compiler-only cache inputs, optionally in the legacy shape."""
        retrieval = (getattr(self.method_config, "raw_config", {}) or {}).get("retrieval_config", {})
        model = self.method_config.model
        payload = {
            "question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
            "reference_time": reference_time,
            "provider": getattr(model, "provider", None), "model": getattr(model, "name", None),
            "prompt_version": "memfolio_query_compiler_v2", "schema_version": 2,
            "max_searches": retrieval.get("query_compiler_max_searches", 3),
            "temperature": retrieval.get("planner_temperature", 0.0),
        }
        if include_max_tokens:
            payload["query_compiler_max_tokens"] = retrieval.get("query_compiler_max_tokens", 256)
        return payload

    def _query_compiler_cache_fingerprint(self, question: str, reference_time: Optional[str] = None) -> str:
        """Fingerprint compiler inputs only; retrieval changes reuse plans."""
        payload = self._query_compiler_cache_fingerprint_payload(question, reference_time)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()

    def _legacy_query_compiler_cache_entry(
        self, plan_cache: Dict[str, Dict[str, Any]], question: str, reference_time: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Reuse pre-token-limit v2 rows only at their known default of 256."""
        retrieval = (getattr(self.method_config, "raw_config", {}) or {}).get("retrieval_config", {})
        if retrieval.get("query_compiler_max_tokens", 256) != 256:
            return None
        payload = self._query_compiler_cache_fingerprint_payload(
            question, reference_time, include_max_tokens=False,
        )
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        return plan_cache.get(fingerprint)

    def _load_query_compiler_plan_cache(self) -> Dict[str, Dict[str, Any]]:
        config = self._query_compiler_cache_config()
        if not config["enabled"] or not config["path"].is_file():
            return {}
        entries: Dict[str, Dict[str, Any]] = {}
        try:
            with config["path"].open("rb") as handle:
                while line := handle.readline():
                    try:
                        if not line.endswith(b"\n"):
                            break
                        entry = json.loads(line)
                        if (
                            not isinstance(entry, dict)
                            or not isinstance(entry.get("fingerprint"), str)
                            or not isinstance(entry.get("raw_model_output"), str)
                        ):
                            break
                        digest = entry.get("digest")
                        if digest:
                            body = dict(entry)
                            body.pop("digest", None)
                            if digest != self._query_compiler_cache_digest(body):
                                break
                        entries[entry["fingerprint"]] = entry
                    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
                        # A torn final cache record must not hide earlier plans.
                        break
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self._log(f"Ignoring unreadable query compiler plan cache: {exc}", level="WARNING")
        return entries

    @staticmethod
    def _query_compiler_cache_digest(entry: Dict[str, Any]) -> str:
        encoded = json.dumps(
            entry,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _repair_query_compiler_cache_tail(self, path: Path) -> None:
        """Keep valid cached plans when an interrupted append leaves a bad tail."""
        if not path.exists():
            return
        valid_offset = 0
        with path.open("rb") as handle:
            while line := handle.readline():
                try:
                    if not line.endswith(b"\n"):
                        break
                    entry = json.loads(line)
                    if (
                        not isinstance(entry, dict)
                        or not isinstance(entry.get("fingerprint"), str)
                        or not isinstance(entry.get("raw_model_output"), str)
                    ):
                        break
                    digest = entry.get("digest")
                    if digest:
                        body = dict(entry)
                        body.pop("digest", None)
                        if digest != self._query_compiler_cache_digest(body):
                            break
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
                    break
                valid_offset = handle.tell()
        current_size = path.stat().st_size
        if valid_offset == current_size:
            return
        original = path.read_bytes()
        backup = path.with_name(
            f"{path.name}.invalid-tail.{hashlib.sha256(original).hexdigest()[:16]}"
        )
        if not backup.exists():
            temporary = backup.with_name(f".{backup.name}.{uuid.uuid4().hex}.tmp")
            with temporary.open("wb") as handle:
                handle.write(original)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, backup)
            fsync_directory(path.parent)
        with path.open("r+b") as handle:
            handle.truncate(valid_offset)
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(path.parent)

    def _append_query_compiler_plan_cache(self, entry: Dict[str, Any]) -> None:
        config = self._query_compiler_cache_config()
        if not config["enabled"]:
            return
        try:
            with _QUERY_COMPILER_CACHE_LOCK:
                config["path"].parent.mkdir(parents=True, exist_ok=True)
                self._repair_query_compiler_cache_tail(config["path"])
                payload = dict(entry)
                payload["digest"] = self._query_compiler_cache_digest(payload)
                with config["path"].open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                fsync_directory(config["path"].parent)
        except OSError as exc:
            self._log(f"Could not persist query compiler plan cache: {exc}", level="WARNING")

    @staticmethod
    def _export_memfolio_for_transfer(manager: AgentManager, context_id: Any) -> Dict[str, Any]:
        """Freeze one unit's retrieval state for delayed stage-two work."""
        state = manager.export_memory_state(context_id=context_id)
        exporter = getattr(manager, "export_memory_binary_artifacts", None)
        if callable(exporter):
            artifacts = exporter(context_id=context_id)
            if artifacts:
                state["embedding_artifacts"] = artifacts
        # MemFolioStore.export() intentionally avoids copying its derived
        # metadata maps. A persona's later units extend those maps before the
        # compiler batch finishes, so retain a fully independent point-in-time
        # state with embeddings and metadata from the same unit.
        return copy.deepcopy(state)

    def _answer_query_kwargs(self, query: MedQuery) -> Dict[str, Any]:
        """Keep benchmark type metadata out of neutral agent-facing requests."""
        kwargs: Dict[str, Any] = {"raw_question": query.question}
        grounding_mode = getattr(getattr(self, "dataset_config", None), "answer_grounding_mode", "standard")
        if grounding_mode == "evidence_reconcile":
            from methods.memfolio.prompts import EVIDENCE_RECONCILE_INSTRUCTION
            kwargs["answer_grounding_instruction"] = EVIDENCE_RECONCILE_INSTRUCTION
        prompt_protocol = getattr(self, "prompt_protocol", "type_aware")
        if prompt_protocol == "type_aware":
            kwargs["query_type"] = query.query_type
        else:
            kwargs["query_system_prompt"] = self.prompt_manager.get_query_system_prompt(
                prompt_protocol=prompt_protocol,
            )
        if hasattr(self.prompt_manager, "answer_contract_template"):
            from methods.memfolio.prompts import build_effective_answer_system_prompt
            from utils.templates import effective_prompt_contract_sha256
            template_key, template = self.prompt_manager.answer_contract_template(
                query.query_type, prompt_protocol,
            )
            system_instruction = build_effective_answer_system_prompt(
                kwargs.get("query_system_prompt"), neutral_answer_contract=True,
                answer_grounding_instruction=kwargs.get("answer_grounding_instruction"),
            )
            kwargs["effective_prompt_contract_sha256"] = effective_prompt_contract_sha256(
                system_instruction=system_instruction, template_key=template_key,
                template=template, prompt_protocol=prompt_protocol,
            )
        return kwargs

    def _judge_batch_config_hash(self, judge_configuration: Optional[Dict[str, Any]] = None) -> str:
        """Include effective judge settings in judge submit/resume identity."""
        judge_identity = dict(judge_configuration) if judge_configuration is not None else judge_configuration_snapshot(
            getattr(self, "resolved_judge_model", None)
            or resolve_judge_model_config(getattr(self, "method_config", None), get_api_config())
        )
        if judge_identity.get("batch") is True:
            judge_identity.pop("batch")
        payload = {
            "method_config_hash": self._batch_manifest_config_hash(),
            "judge_configuration": judge_identity,
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:48]

    def _supports_memory_snapshots(self) -> bool:
        support = getattr(self.agent_manager, "supports_memory_snapshots", None)
        return bool(callable(support) and support())

    def _supports_configured_memory_snapshots(self) -> bool:
        """Check stage eligibility before constructing a mutable adapter."""
        return AgentManager.supports_configured_memory_snapshots(self.method_config)

    def _supports_staged_queries(self) -> bool:
        manager = getattr(self, "agent_manager", None)
        if manager is None:
            # Lightweight test doubles and legacy callers only expose the
            # snapshot capability; preserve their historical dispatch.
            return self._supports_memory_snapshots()
        support = getattr(manager, "supports_staged_queries", None)
        return bool(callable(support) and support())

    def _memory_snapshot_root(self) -> Path:
        if getattr(self, "run_scoped_output", False):
            return self.output_dir / "memory"
        safe_method = self.method_config.method_name.replace("/", "-").replace("\\", "-")
        safe_model = self.method_config.model.name.replace("/", "-").replace("\\", "-")
        return self.output_dir / f"{safe_method}_{safe_model}" / "memory"

    def _run_scoped_experiment_dir(self) -> Path:
        memory_source_run_dir = getattr(self, "memory_source_run_dir", None)
        if memory_source_run_dir is not None:
            return memory_source_run_dir.parent
        if self.output_dir.parent.name == "query_runs":
            return self.output_dir.parent.parent.parent
        return self.output_dir.parent

    def _legacy_memory_snapshot_root(self) -> Path:
        """Return the pre-run-directory memory root for compatibility."""
        if getattr(self, "run_scoped_output", False):
            return self._run_scoped_experiment_dir() / "memory"
        return self._memory_snapshot_root()

    def _memory_snapshot_dir(self) -> Path:
        if self._memory_snapshot_run_dir is None:
            raise RuntimeError(
                f"{self._memory_method_label()} memory snapshot run has not been selected"
            )
        return self._memory_snapshot_run_dir

    def _memory_method_label(self) -> str:
        """Return the user-facing name for the active snapshot-backed method."""
        method_name = str(getattr(self.method_config, "method_name", "")).lower()
        labels = {
            "memfolio": "MemFolio",
        }
        return labels.get(method_name, method_name)

    def _memory_snapshot_path(self, unit: EvaluationUnit) -> Path:
        return self._memory_snapshot_dir() / (
            f"persona_{unit.context_id}_unit_{unit.unit_id}.json"
        )

    def _memory_snapshot_manifest_path(self) -> Path:
        return self._memory_snapshot_dir() / "manifest.json"

    def _memory_snapshot_embeddings_path(self, unit: EvaluationUnit) -> Path:
        return self._memory_snapshot_path(unit).with_suffix(".embeddings.npy")

    def _artifact_relative_path(self, path: Optional[Path]) -> Optional[str]:
        """Return an artifact path relative to this run when possible."""
        if path is None or not hasattr(self, "output_dir"):
            return None
        return os.path.relpath(Path(path), self.output_dir)

    def _query_artifact_references(
        self,
        *,
        context_id: Optional[int],
        unit_id: Optional[int],
        answer_request_id: Optional[str] = None,
        answer_batch_client: Optional[Any] = None,
        answer_messages: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Build compact, joinable provenance for one scored query."""
        references: Dict[str, Any] = {}
        manifest = getattr(self, "_memory_snapshot_manifest", None) or {}
        if context_id is not None and unit_id is not None and manifest:
            snapshot = next(
                (
                    item for item in manifest.get("snapshots", [])
                    if item.get("context_id") == context_id
                    and item.get("unit_id") == unit_id
                ),
                {},
            )
            if snapshot:
                snapshot_path = self._memory_snapshot_dir() / snapshot.get("path", "")
                references["memory_snapshot"] = {
                    "build_id": manifest.get("build_id", ""),
                    "build_config_hash": manifest.get("build_config_hash", ""),
                    "retrieval_config_hash": manifest.get("retrieval_config_hash", ""),
                    "manifest_path": self._artifact_relative_path(
                        self._memory_snapshot_manifest_path()
                    ),
                    "snapshot_path": self._artifact_relative_path(snapshot_path),
                    "integrity_hash": snapshot.get("integrity_hash", ""),
                    "embedding_sha256": snapshot.get("embedding_sha256", ""),
                }
        if answer_request_id:
            answer_reference: Dict[str, Any] = {
                "transport": "batch" if answer_batch_client is not None else "realtime",
            }
            answer_reference[
                "request_id" if answer_batch_client is not None else "correlation_id"
            ] = answer_request_id
            relative_path = self._artifact_relative_path(
                getattr(answer_batch_client, "manifest_path", None)
            )
            if relative_path is not None:
                answer_reference["manifest_path"] = relative_path
            if answer_messages is not None:
                answer_reference["prompt_sha256"] = self._artifact_content_hash(
                    answer_messages
                )
            references["answer"] = answer_reference
        return references

    def _batch_artifact_reference(
        self,
        batch_client: Any,
        request_id: str,
    ) -> Dict[str, Any]:
        """Describe a persisted batch request without copying its raw payload."""
        reference: Dict[str, Any] = {
            "transport": "batch",
            "request_id": request_id,
        }
        relative_path = self._artifact_relative_path(
            getattr(batch_client, "manifest_path", None)
        )
        if relative_path is not None:
            reference["manifest_path"] = relative_path
        return reference

    @staticmethod
    def _artifact_content_hash(value: Any) -> str:
        """Return a stable digest for a JSON artifact fragment."""
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _batch_response_usage(response: Any, *, transport: str) -> Dict[str, Any]:
        """Normalize provider usage without treating unavailable timing as zero."""
        duration = getattr(response, "duration_seconds", None)
        latency_available = bool(
            getattr(response, "per_request_latency_available", False)
        )
        success = response is not None and not bool(getattr(response, "status", ""))
        valid_duration = (
            isinstance(duration, (int, float)) and duration >= 0
        )
        measured_duration = (
            float(duration) if latency_available and valid_duration else 0.0
        )
        latency = measured_duration if success else 0.0
        return {
            "transport": transport,
            "input_tokens": int(getattr(response, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(response, "output_tokens", 0) or 0),
            "visible_output_tokens": int(
                getattr(response, "visible_output_tokens", 0) or 0
            ),
            "thinking_tokens": int(getattr(response, "thinking_tokens", 0) or 0),
            "provider_cached_input_tokens": int(
                getattr(response, "provider_cached_input_tokens", 0) or 0
            ),
            "provider_cache_write_tokens": int(
                getattr(response, "provider_cache_write_tokens", 0) or 0
            ),
            "duration_seconds": duration if latency_available and valid_duration else None,
            "per_request_latency_available": latency_available and valid_duration,
            # A successful response is one logical provider call.  Batch
            # clients do not pass through LLMUsageTracker's attempt hooks, so
            # make the accounting explicit at the response boundary.
            "call_count": int(success),
            "successful_calls": int(success),
            "attempted_calls": 1,
            "failed_attempts": int(not success),
            "retry_count": 0,
            "operation_count": 1,
            "total_latency": latency,
            "failure_duration_seconds": 0.0 if success else measured_duration,
        }

    @staticmethod
    def _usage_total(*usage_values: Dict[str, Any]) -> Dict[str, Any]:
        """Merge tracker usage objects while preserving derived averages."""
        total = TokenUsage()
        for usage in usage_values:
            total.merge(TokenUsage.from_dict(usage))
        return total.to_dict()

    @staticmethod
    def _model_usage_identity(model_config: Any, *, transport: str) -> Dict[str, Any]:
        """Describe the configured model used by a stage, never a guessed route."""
        return {
            "provider": str(getattr(model_config, "provider", "") or ""),
            "model": str(getattr(model_config, "name", "") or ""),
            "transport": transport,
            "service_tier": getattr(model_config, "service_tier", None),
        }

    def _batch_manifest_stage_summaries(self, batch_client: Any) -> List[Dict[str, Any]]:
        """Expose compact batch lifecycle and provider usage from a raw manifest."""
        manifest_path = getattr(batch_client, "manifest_path", None)
        if manifest_path is None:
            return []
        try:
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        summaries = []
        for stage_name, stage in (manifest.get("jobs") or {}).items():
            if not isinstance(stage, dict):
                continue
            responses = stage.get("responses") or {}
            response_values = list(responses.values()) if isinstance(responses, dict) else []
            submitted_at = stage.get("submitted_at")
            running_at = stage.get("running_at")
            completed_at = stage.get("completed_at")
            queue_inclusive_elapsed_seconds = None
            overall_latency_seconds = None
            queue_wait_seconds = None
            if isinstance(submitted_at, str) and isinstance(completed_at, str):
                try:
                    queue_inclusive_elapsed_seconds = (
                        datetime.fromisoformat(completed_at)
                        - datetime.fromisoformat(submitted_at)
                    ).total_seconds()
                except ValueError:
                    pass
            if isinstance(running_at, str) and isinstance(completed_at, str):
                try:
                    overall_latency_seconds = (
                        datetime.fromisoformat(completed_at)
                        - datetime.fromisoformat(running_at)
                    ).total_seconds()
                except ValueError:
                    pass
            if isinstance(submitted_at, str) and isinstance(running_at, str):
                try:
                    queue_wait_seconds = (
                        datetime.fromisoformat(running_at)
                        - datetime.fromisoformat(submitted_at)
                    ).total_seconds()
                except ValueError:
                    pass
            fallback_reason = stage.get("fallback_reason")
            summaries.append({
                "stage": stage_name,
                "manifest_path": self._artifact_relative_path(Path(manifest_path)),
                "transport": "realtime_fallback" if fallback_reason else "batch",
                "provider": manifest.get("provider") or (
                    "openrouter" if manifest.get("project") == "openrouter" else "vertex"
                ),
                "model": manifest.get("model", ""),
                "state": stage.get("state", ""),
                "request_count": len(stage.get("requests") or []),
                "response_count": len(response_values),
                "successful_response_count": sum(
                    not item.get("status") for item in response_values if isinstance(item, dict)
                ),
                "failed_response_count": sum(
                    bool(item.get("status")) for item in response_values if isinstance(item, dict)
                ),
                "retry_count": len(stage.get("retries") or []),
                "submitted_at": submitted_at,
                "running_at": running_at,
                "completed_at": completed_at,
                "overall_latency_seconds": overall_latency_seconds,
                "queue_wait_seconds": queue_wait_seconds,
                "queue_inclusive_elapsed_seconds": queue_inclusive_elapsed_seconds,
                # Retain the legacy name for readers that interpret it as
                # submission-to-completion rather than execution-only time.
                "remote_elapsed_seconds": queue_inclusive_elapsed_seconds,
                "token_usage": {
                    field: sum(
                        int(item.get(field, 0) or 0)
                        for item in response_values if isinstance(item, dict)
                    )
                    for field in (
                        "input_tokens", "output_tokens", "visible_output_tokens",
                        "thinking_tokens",
                    )
                },
                "fallback_reason": fallback_reason,
            })
        return summaries

    @staticmethod
    def _batch_failure_dedupe_id(
        batch_client: Any,
        stage: str,
        request_id: str,
    ) -> str:
        """Identify one failed remote request within its persisted provider job."""
        manifest_path = getattr(batch_client, "manifest_path", None)
        job_name = None
        if manifest_path is not None:
            try:
                manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
                stage_record = (manifest.get("jobs") or {}).get(stage, {})
                if isinstance(stage_record, dict):
                    job_name = stage_record.get("job_name") or stage_record.get(
                        "provider_job_id"
                    )
            except (OSError, json.JSONDecodeError, AttributeError, TypeError):
                pass
        provider_operation = job_name or f"stage:{stage}"
        return f"batch-request:{provider_operation}:{request_id}"

    def _ledger_usage_report(self) -> Dict[str, Any]:
        """Build usage from durable logical rows and retain only uncommitted
        current-invocation operations.

        A tracker is process-local and may contain work already committed to the
        ledger.  Re-adding its phase totals would double count a resumed query,
        so only operation buckets absent from the ledger are carried forward.
        """
        manager = getattr(self, "_checkpoint_manager", None)
        if manager is None or not hasattr(manager, "get_usage_ledger"):
            return {}
        rows = manager.get_usage_ledger()
        if not rows:
            return {}
        ledger_stats: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("usage"), dict):
                continue
            usage = row["usage"]
            operation = str(row.get("operation") or "")
            if any(key in usage for key in ("memorize_phase", "query_phase", "judge_phase")):
                ledger_stats.append(usage)
                continue
            phase = str(row.get("phase") or "query")
            phase_key = {
                "memory": "memorize_phase",
                "memorize": "memorize_phase",
                "judge": "judge_phase",
            }.get(phase, "query_phase")
            ledger_stats.append({
                phase_key: usage,
                "operations": {phase: {operation or "logical": usage}},
            })
        durable = merge_usage_stats(*ledger_stats)
        # Once a ledger exists it is the complete logical accounting source.
        # Do not merge the process-local tracker here: tracker operation names
        # are phase-scoped (for example ``query.answer_realtime``) while the
        # ledger rows are query-scoped, so using the tracker as a supplement
        # can either double count committed work or suppress a distinct
        # operation that happens to share the same provider operation name.
        # Every canonical MedMemoryBench operation is committed at its durable
        # boundary; the tracker remains useful only for legacy runs that have
        # no ledger at all.
        return durable

    @staticmethod
    def _normalize_committed_execution_usage(
        operation: str,
        value: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Normalize one result operation into the shared usage report shape."""
        usage = copy.deepcopy(value)
        operation_name = {
            "query_preparation": "query.retrieval_preparation",
            "query_retrieval": "query.retrieval_preparation",
            "answer": "query.answer_realtime",
            "judge": "judge.realtime",
        }.get(str(operation), str(operation))
        phase = "judge" if str(operation) == "judge" else "query"
        phase_key = f"{phase}_phase"
        if not any(
            key in usage
            for key in ("memorize_phase", "query_phase", "judge_phase")
        ):
            # Older result rows store the TokenUsage fields directly under the
            # operation; newer judge rows may store only their phase bucket.
            phase_usage = usage.get(phase_key, usage)
            usage = {phase_key: phase_usage}
        if not isinstance(usage.get("operations"), dict):
            usage["operations"] = {}
        operations = usage["operations"].setdefault(phase, {})
        if not operations and isinstance(usage.get(phase_key), dict):
            operations[operation_name] = usage[phase_key]
        return usage

    def _memfolio_committed_usage(self) -> Dict[str, Any]:
        """Report only unit snapshots and final result rows that were committed."""
        usage_values: List[Dict[str, Any]] = []
        for build_log in self._combined_memory_build_logs():
            metrics = build_log.get("build_metrics")
            usage = metrics.get("usage") if isinstance(metrics, dict) else None
            if isinstance(usage, dict):
                usage_values.append(usage)
        for result in self.aggregator.results:
            details = result.details if isinstance(result.details, dict) else {}
            execution_usage = details.get("execution_usage")
            if not isinstance(execution_usage, dict):
                continue
            for operation, value in execution_usage.items():
                if isinstance(value, dict):
                    usage_values.append(
                        self._normalize_committed_execution_usage(operation, value)
                    )
            for entry in details.get("judge_usage_history", []):
                usage_values.append(self._normalize_committed_execution_usage("judge", entry["usage"]))
        return merge_usage_stats(*usage_values) if usage_values else {}

    def _canonicalize_final_result_order(self) -> None:
        """Rebuild report collectors in evaluation-unit/query dataset order."""
        units = self._get_evaluation_units()
        order = {
            (unit.context_id, query.query_id): (unit_index, query_index)
            for unit_index, unit in enumerate(units)
            for query_index, query in enumerate(unit.queries_to_evaluate)
        }
        context_by_result = {
            id(result): context_id
            for context_id in self.result_collector.get_context_ids()
            for result in self.result_collector.get_results_by_context(context_id)
        }
        ordered = list(self.result_collector.get_all_results())
        ordered.sort(
            key=lambda result: (
                order.get(
                    (context_by_result.get(id(result)), result.query_id),
                    (10**9, 10**9),
                ),
                str(context_by_result.get(id(result), "")),
                str(result.query_id),
            )
        )
        failure_path = self.result_collector.last_api_failure_path
        self.aggregator = MetricsAggregator()
        self.result_collector = ResultCollector()
        self.result_collector.last_api_failure_path = failure_path
        for result in ordered:
            context_id = context_by_result.get(id(result))
            self.aggregator.add_result(result)
            self.result_collector.add_result(result, context_id)

    def _stage_usage_report(self, llm_usage: Dict[str, Any]) -> Dict[str, Any]:
        """Publish stage attribution, batch lifecycle, and explicit cost status."""
        operations = llm_usage.get("operations") or {}
        query_operations = operations.get("query", {})
        judge_operations = operations.get("judge", {})
        query_total = llm_usage.get("query_phase", {})
        judge_total = llm_usage.get("judge_phase", {})
        answer_batch = query_operations.get("query.answer_batch", {})
        answer_realtime = query_operations.get("query.answer_realtime", {})
        planner_controller = query_operations.get("memfolio.plan_or_answer", {})
        memfolio_final = query_operations.get("memfolio.final_answer", {})
        # Read legacy operation names so older in-memory snapshots remain reportable.
        judge_batch = judge_operations.get("judge.batch") or query_operations.get(
            "query.judge_batch", {}
        )
        judge_realtime = judge_operations.get("judge.realtime") or query_operations.get(
            "query.judge_realtime", {}
        )
        retrieval = query_operations.get("query.retrieval_preparation", {})
        attributed_query = self._usage_total(
            answer_batch, answer_realtime, retrieval, planner_controller, memfolio_final
        )
        attributed_judge = self._usage_total(judge_batch, judge_realtime)
        unattributed_query = TokenUsage.from_dict(query_total).subtract(
            TokenUsage.from_dict(attributed_query)
        ).to_dict()
        unattributed_judge = TokenUsage.from_dict(judge_total).subtract(
            TokenUsage.from_dict(attributed_judge)
        ).to_dict()
        api_config = get_api_config()
        answer_model = self._model_usage_identity(
            self.method_config.model,
            transport="batch_or_realtime",
        )
        effective_judge = getattr(self, "resolved_judge_model", None) or resolve_judge_model_config(
            getattr(self, "method_config", None), api_config
        )
        judge_model = {
            "provider": effective_judge.provider,
            "model": effective_judge.name,
            "transport": "batch_or_realtime",
            "service_tier": effective_judge.service_tier,
        }
        cost_unavailable = {
            "available": False,
            "currency": "USD",
            "reason": (
                "No versioned provider price schedule is configured; token totals "
                "are recorded without an estimated monetary cost."
            ),
        }
        batch_stages = (
            self._batch_manifest_stage_summaries(getattr(self, "_batch_client", None))
            + self._batch_manifest_stage_summaries(
                getattr(self, "_judge_batch_client", None)
            )
        )
        def batch_latency_for(*stage_prefixes: str) -> Optional[float]:
            values = [
                stage.get("overall_latency_seconds")
                for stage in batch_stages
                if stage.get("transport") == "batch"
                and str(stage.get("stage", "")).startswith(stage_prefixes)
                and stage.get("overall_latency_seconds") is not None
            ]
            return sum(values) if values else None

        answer_usage = self._usage_total(
            answer_batch, answer_realtime, memfolio_final
        )
        answer_usage["batch_overall_latency_seconds"] = batch_latency_for("query")
        judge_usage = self._usage_total(judge_batch, judge_realtime)
        judge_usage["batch_overall_latency_seconds"] = batch_latency_for(
            "judge", "rejudge"
        )
        return {
            "schema_version": 1,
            "memory_build": {
                "usage": llm_usage.get("memorize_phase", {}),
                "models": [],
                "cost": cost_unavailable,
            },
            "retrieval_preparation": {
                "usage": retrieval,
                "models": [answer_model],
                "cost": cost_unavailable,
            },
            "answer": {
                "usage": answer_usage,
                "batch_overall_latency_seconds": answer_usage[
                    "batch_overall_latency_seconds"
                ],
                "models": [answer_model],
                "cost": cost_unavailable,
            },
            "planner_controller": {
                "usage": planner_controller,
                "models": [answer_model],
                "cost": cost_unavailable,
            },
            "judge": {
                "usage": judge_usage,
                "batch_overall_latency_seconds": judge_usage[
                    "batch_overall_latency_seconds"
                ],
                "models": [judge_model],
                "cost": cost_unavailable,
            },
            "unattributed_query_usage": unattributed_query,
            "unattributed_judge_usage": unattributed_judge,
            "query_compiler_gate": {
                "evaluated_query_count": getattr(self, "_compiler_gate_evaluated", 0),
                "triggered_query_count": getattr(self, "_compiler_gate_triggered", 0),
                "triggered_fraction": (getattr(self, "_compiler_gate_triggered", 0) / getattr(self, "_compiler_gate_evaluated", 0) if getattr(self, "_compiler_gate_evaluated", 0) else 0.0),
            },
            "batch_stages": batch_stages,
        }

    @staticmethod
    def _file_sha256(path: Path) -> str:
        return file_sha256(path)

    def _write_memory_snapshot_manifest(self) -> None:
        if self._memory_snapshot_manifest is None:
            return
        path = self._memory_snapshot_manifest_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(f"{path.name}.tmp")
        with temporary_path.open("w", encoding="utf-8") as handle:
            dump_json_artifact(self._memory_snapshot_manifest, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        self._fsync_directory(path.parent)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        """Make a completed atomic replacement durable on supported filesystems."""
        fsync_directory(path)

    @staticmethod
    def _new_memory_run_name() -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    def _memory_run_candidates(self) -> List[Path]:
        if getattr(self, "run_scoped_output", False):
            candidates = []
            experiment_dir = self._run_scoped_experiment_dir()
            for run_dir in sorted(
                [path for path in experiment_dir.iterdir() if path.is_dir()],
                key=lambda path: path.name,
                reverse=True,
            ):
                memory_dir = run_dir / "memory"
                if memory_dir != self._memory_snapshot_root():
                    candidates.append(memory_dir)

            legacy_root = self._legacy_memory_snapshot_root()
            if legacy_root.exists():
                candidates.extend(sorted(
                    [path for path in legacy_root.iterdir() if path.is_dir()],
                    key=lambda path: path.name,
                    reverse=True,
                ))
                if (legacy_root / "manifest.json").exists():
                    candidates.append(legacy_root)
            return candidates

        root = self._memory_snapshot_root()
        if not root.exists():
            return []
        candidates = sorted(
            [path for path in root.iterdir() if path.is_dir()],
            key=lambda path: path.name,
            reverse=True,
        )
        # Runs produced before timestamped directories stored their manifest
        # and unit snapshots directly in the memory root.
        if (root / "manifest.json").exists():
            candidates.append(root)
        return candidates

    def _saved_memory_source_candidate(self) -> Optional[Path]:
        if not getattr(self, "run_scoped_output", False):
            return None
        source_path = self.output_dir / "memory_source.json"
        if not source_path.exists():
            return None
        try:
            payload = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Cannot read saved memory source {source_path}: {truncate_error_message(exc)}"
            ) from exc
        manifest_value = payload.get("manifest_path")
        if not isinstance(manifest_value, str) or not manifest_value:
            raise ValueError(f"Saved memory source is invalid: {source_path}")
        manifest_path = Path(manifest_value)
        if not manifest_path.is_absolute():
            manifest_path = self.output_dir / manifest_path
        return manifest_path.resolve().parent

    def _explicit_memory_run_candidates(self, requested_run: str) -> List[Path]:
        if requested_run == "legacy":
            return [self._legacy_memory_snapshot_root()]
        if Path(requested_run).name != requested_run:
            raise ValueError("--memory-run must be a run timestamp directory name")
        if getattr(self, "run_scoped_output", False):
            candidates = []
            memory_source_run_dir = getattr(self, "memory_source_run_dir", None)
            if memory_source_run_dir is not None:
                candidates.append(memory_source_run_dir / "memory")
            candidates.extend([
                self._run_scoped_experiment_dir() / requested_run / "memory",
                self._legacy_memory_snapshot_root() / requested_run,
            ])
            return list(dict.fromkeys(candidates))
        return [self._memory_snapshot_root() / requested_run]

    def _write_memory_source(
        self,
        run_dir: Path,
        manifest: Dict[str, Any],
        *,
        committed_prefix: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not getattr(self, "run_scoped_output", False):
            return
        manifest_path = run_dir / "manifest.json"
        relative_manifest = os.path.relpath(manifest_path, self.output_dir)
        source_run_id = (
            run_dir.parent.name
            if (
                run_dir.name == "memory"
                and run_dir.parent.parent == self._run_scoped_experiment_dir()
            )
            else f"legacy:{run_dir.name}"
        )
        payload = {
            "format": "medmemorybench.memory_source",
            "version": 2,
            "selected_at": datetime.now().isoformat(),
            "selection": (
                "explicit"
                if getattr(
                    self,
                    "memory_run_explicit",
                    bool(getattr(self, "memory_run", None)),
                )
                else "newest_compatible"
            ),
            "source_run_id": source_run_id,
            "manifest_path": relative_manifest,
            # The manifest owns build telemetry; this is only the identity we
            # selected so a resumed query run can audit the same source.
            "memory_identity": {
                "build_id": manifest.get("build_id"),
                "status": manifest.get("status"),
                "config_hash": manifest.get("config_hash"),
                "build_config_hash": derive_legacy_build_config_hash(
                    manifest, manifest_path
                ),
            },
        }
        path = self.output_dir / "memory_source.json"
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Cannot read saved memory source {path}: {truncate_error_message(exc)}"
                ) from exc
            if "committed_prefix" in previous:
                payload["committed_prefix"] = previous["committed_prefix"]
        if committed_prefix is not None:
            payload["committed_prefix"] = committed_prefix
        atomic_dump_json(path, payload)

    def _select_memory_snapshot_run(
        self,
        *,
        require_complete: bool,
        resume_current: bool = False,
        allow_building: bool = False,
    ) -> Path:
        requested_run = getattr(self, "memory_run", None)
        saved_source = (
            self._saved_memory_source_candidate()
            if require_complete and not requested_run
            else None
        )
        if resume_current and getattr(self, "run_scoped_output", False):
            candidates = [self._memory_snapshot_root()]
        elif saved_source is not None:
            candidates = [saved_source]
        elif requested_run:
            candidates = self._explicit_memory_run_candidates(requested_run)
        else:
            candidates = self._memory_run_candidates()

        for run_dir in candidates:
            manifest_path = run_dir / "manifest.json"
            if not manifest_path.exists():
                continue
            try:
                with manifest_path.open("r", encoding="utf-8") as handle:
                    manifest = json.load(handle)
            except (OSError, json.JSONDecodeError):
                continue
            accepted_statuses = {"complete"} if require_complete else {"building"}
            if resume_current:
                accepted_statuses.add("complete")
            if allow_building:
                accepted_statuses.add("building")
            if (
                manifest.get("format") != "medmemorybench.memory_manifest"
                or manifest.get("version") != 1
                or not (
                    is_manifest_query_compatible(
                        manifest,
                        self.method_config,
                        self.dataset_config,
                        manifest_path,
                        **(
                            {"allow_embedding_reindex": True}
                            if getattr(self, "reindex_embedding", False)
                            else {}
                        ),
                    )
                    if self.execution_stage == "query"
                    else is_manifest_build_compatible(
                        manifest, self._batch_config_hash(), manifest_path
                    )
                )
                or normalize_method_name(manifest.get("method_name")) != normalize_method_name(self.method_config.method_name)
                or manifest.get("status") not in accepted_statuses
            ):
                continue
            self._memory_snapshot_run_dir = run_dir
            self._memory_snapshot_manifest = manifest
            if require_complete or allow_building:
                self._write_memory_source(run_dir, manifest)
            return run_dir

        selection = f" '{requested_run}'" if requested_run else ""
        status = "complete" if require_complete else "in-progress"
        raise FileNotFoundError(
            f"No compatible {status} {self._memory_method_label()} memory run{selection} for experiment "
            f"{self._run_scoped_experiment_dir() if getattr(self, 'run_scoped_output', False) else self._memory_snapshot_root()}"
        )

    def _copy_append_source_snapshots(self) -> None:
        """Materialize source snapshots into the derived append run."""
        if self._append_source_manifest is None or self.memory_source_run_dir is None:
            return
        units = self._get_evaluation_units()
        unit_lookup = {(unit.context_id, unit.unit_id): unit for unit in units}
        unit_order = {
            (unit.context_id, unit.unit_id): index
            for index, unit in enumerate(units)
        }
        if self._append_target_index is None:
            raise RuntimeError("Append target was not resolved before copying source snapshots")
        selected_source_records = {
            key: record
            for key, record in self._append_source_snapshot_records.items()
            if unit_order[key] <= self._append_target_index
        }
        source_memory_dir = self.memory_source_run_dir / "memory"
        snapshots = self._memory_snapshot_manifest["snapshots"]
        for key, record in sorted(
            selected_source_records.items(),
            key=lambda item: unit_order[item[0]],
        ):
            unit = unit_lookup[key]
            source_name = record.get("path")
            if not isinstance(source_name, str) or Path(source_name).name != source_name:
                raise ValueError(f"Append source snapshot path is invalid for unit {key}")
            source_path = source_memory_dir / source_name
            source_payload = self._read_snapshot_payload(
                source_path,
                self._append_source_manifest,
                unit,
                require_current_config=True,
                snapshot_record=(record if self._is_memfolio_method() else None),
            )
            if (
                self._is_memfolio_method()
                and self._find_memory_snapshot_record(unit, self._memory_snapshot_manifest)
                is not None
            ):
                child_payload = self._read_memory_snapshot(unit)
                if (
                    child_payload is None
                    or child_payload.get("memory_state_sha256")
                    != source_payload.get("memory_state_sha256")
                    or self._snapshot_embedding_sha256(child_payload)
                    != self._snapshot_embedding_sha256(source_payload)
                ):
                    raise ValueError(
                        f"MemFolio append child snapshot {key} differs from its frozen source"
                    )
                continue
            child_payload = copy.deepcopy(source_payload)
            child_payload["build_id"] = self._memory_snapshot_manifest["build_id"]
            child_payload["append_source"] = {
                "run_id": self.memory_source_run_dir.name,
                "build_id": self._append_source_manifest.get("build_id"),
            }
            target_path = self._memory_snapshot_path(unit)
            child_payload = self._write_snapshot_payload(child_payload, target_path)
            snapshots[:] = [
                item
                for item in snapshots
                if not (
                    item.get("context_id") == unit.context_id
                    and item.get("unit_id") == unit.unit_id
                )
            ]
            snapshots.append({
                "unit_id": unit.unit_id,
                "context_id": unit.context_id,
                "path": target_path.name,
                "integrity_hash": child_payload.get("integrity_hash", ""),
                "memory_state_sha256": child_payload.get("memory_state_sha256", ""),
                "semantic_content_sha256": child_payload.get("semantic_content_sha256", ""),
                "embedding_sha256": self._snapshot_embedding_sha256(child_payload),
                "source": self.memory_source_run_dir.name,
                "session_count": len(child_payload.get("session_ids", [])),
                "memory_build_time": child_payload.get("memory_build_time", 0.0),
                "memory_build_metrics": copy.deepcopy(
                    child_payload.get("memory_build_metrics") or {}
                ),
                "memory_size": copy.deepcopy(child_payload.get("memory_size")),
            })
        snapshots.sort(
            key=lambda item: unit_order.get(
                (item.get("context_id"), item.get("unit_id")),
                len(unit_order),
            )
        )
        self._write_memory_snapshot_manifest()

    def _start_append_memory_snapshot_manifest(self) -> None:
        """Create a derived memory run seeded with the source prefix."""
        self._prepare_append_plan()
        units = self._get_evaluation_units()
        if self._append_target_index is None:
            raise RuntimeError("Append target was not resolved")
        selected_units = units[: self._append_target_index + 1]
        unit_order = {
            (unit.context_id, unit.unit_id): index
            for index, unit in enumerate(units)
        }
        source_prefix_count = sum(
            unit_order[key] <= self._append_target_index
            for key in self._append_source_snapshot_records
        )
        run_name = self.output_dir.name if self.run_scoped_output else self._new_memory_run_name()
        run_dir = self._memory_snapshot_root()
        run_dir.mkdir(parents=True, exist_ok=False)
        self._memory_snapshot_run_dir = run_dir
        source_manifest = self._append_source_manifest or {}
        self._memory_snapshot_manifest = {
            "format": "medmemorybench.memory_manifest",
            "version": 1,
            "build_id": str(uuid.uuid4()),
            "run_name": run_name,
            "status": "building",
            "method_name": self.method_config.method_name,
            "model_name": self.method_config.model.name,
            "config_hash": self._batch_config_hash(),
            "build_config_hash": self._batch_config_hash(),
            "retrieval_config_hash": compute_query_config_hash(
                self.method_config, self.dataset_config
            ),
            "retrieval_compatibility_hash": compute_memory_query_compatibility_hash(
                self.method_config, self.dataset_config
            ),
            "feature_configuration": self._method_feature_configuration(),
            "created_at": datetime.now().isoformat(),
            "completed_at": None,
            "unit_ids": [unit.unit_id for unit in selected_units],
            "dataset_unit_ids": [unit.unit_id for unit in units],
            "append": {
                "source_run_id": self.memory_source_run_dir.name,
                "source_build_id": source_manifest.get("build_id"),
                "target_persona": getattr(self, "append_persona", None),
                "target_unit": getattr(self, "append_unit", None),
                "target_index": self._append_target_index,
                "source_snapshot_count": source_prefix_count,
                **(
                    {
                        "source_prefix": [
                            {
                                field: record.get(field)
                                for field in (
                                    "context_id", "unit_id", "path", "integrity_hash",
                                    "memory_state_sha256", "embedding_sha256",
                                )
                            }
                            for key, record in sorted(
                                self._append_source_snapshot_records.items(),
                                key=lambda item: unit_order[item[0]],
                            )
                            if unit_order[key] <= self._append_target_index
                        ]
                    }
                    if self._is_memfolio_method()
                    else {}
                ),
            },
            "snapshots": [],
        }
        self._write_memory_snapshot_manifest()
        self._copy_append_source_snapshots()
        self._log(f"Created append {self._memory_method_label()} memory run: {run_dir}")

    def _start_memory_snapshot_manifest(self, *, resume_existing: bool = False) -> None:
        units = self._get_evaluation_units()
        # A process can stop after publishing the memory manifest but before the
        # checkpoint is created. Reuse that current run on the next --resume.
        if (
            not resume_existing
            and getattr(self, "resume", False)
            and getattr(self, "run_scoped_output", False)
            and (self._memory_snapshot_root() / "manifest.json").exists()
        ):
            resume_existing = True
        if resume_existing:
            run_dir = self._select_memory_snapshot_run(
                require_complete=False,
                resume_current=True,
            )
            expected_unit_ids = [unit.unit_id for unit in units]
            stored_unit_ids = self._memory_snapshot_manifest.get("unit_ids", [])
            if getattr(self, "append", False):
                if not self._memory_snapshot_manifest.get("append"):
                    raise ValueError(
                        f"{self._memory_method_label()} resume target is not an append run: {run_dir}"
                    )
                if self._append_target_index is None:
                    self._prepare_append_plan()
                if stored_unit_ids != expected_unit_ids[: self._append_target_index + 1]:
                    raise ValueError(
                        f"{self._memory_method_label()} append run does not match current evaluation units: {run_dir}"
                    )
                # Reconcile source snapshots after an interruption during the
                # initial copy, before building any missing evaluation units.
                self._copy_append_source_snapshots()
            elif stored_unit_ids != expected_unit_ids:
                raise ValueError(
                    f"{self._memory_method_label()} memory run does not match current evaluation units: {run_dir}"
                )
            run_label = run_dir.name if run_dir != self._memory_snapshot_root() else "legacy"
            self._log(f"Resuming {self._memory_method_label()} memory run: {run_label}")
            return

        if getattr(self, "append", False):
            self._start_append_memory_snapshot_manifest()
            return

        if getattr(self, "run_scoped_output", False):
            run_name = self.output_dir.name
            run_dir = self._memory_snapshot_root()
        else:
            run_name = self._new_memory_run_name()
            run_dir = self._memory_snapshot_root() / run_name
        run_dir.mkdir(parents=True, exist_ok=False)
        self._memory_snapshot_run_dir = run_dir
        self._memory_snapshot_manifest = {
            "format": "medmemorybench.memory_manifest",
            "version": 1,
            "build_id": str(uuid.uuid4()),
            "run_name": run_name,
            "status": "building",
            "method_name": self.method_config.method_name,
            "model_name": self.method_config.model.name,
            "config_hash": self._batch_config_hash(),
            "build_config_hash": self._batch_config_hash(),
            "retrieval_config_hash": compute_query_config_hash(
                self.method_config, self.dataset_config
            ),
            "retrieval_compatibility_hash": compute_memory_query_compatibility_hash(
                self.method_config, self.dataset_config
            ),
            "feature_configuration": self._method_feature_configuration(),
            "created_at": datetime.now().isoformat(),
            "completed_at": None,
            "unit_ids": [unit.unit_id for unit in units],
            "dataset_unit_ids": [unit.unit_id for unit in units],
            "snapshots": [],
        }
        self._write_memory_snapshot_manifest()
        self._log(f"Created {self._memory_method_label()} memory run: {run_dir}")

    def _load_memory_snapshot_manifest(self) -> None:
        allow_building = (
            self.method_config.method_name.lower() == "memfolio"
            and bool(getattr(self, "memory_run", None))
        )
        run_dir = self._select_memory_snapshot_run(
            require_complete=True,
            allow_building=allow_building,
        )
        manifest = self._memory_snapshot_manifest
        saved_prefix = None
        source_path = self.output_dir / "memory_source.json"
        if (
            self._is_memfolio_method()
            and getattr(self, "run_scoped_output", False)
            and source_path.exists()
        ):
            try:
                source_payload = json.loads(source_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Cannot read saved memory source {source_path}: {truncate_error_message(exc)}"
                ) from exc
            saved_prefix = source_payload.get("committed_prefix")
        units = self._get_evaluation_units()
        expected_unit_ids = [unit.unit_id for unit in units]
        stored_unit_ids = manifest.get("unit_ids", [])
        if self._is_memfolio_method():
            if (
                not isinstance(stored_unit_ids, list)
                or any(type(unit_id) is not int for unit_id in stored_unit_ids)
                or len(set(stored_unit_ids)) != len(stored_unit_ids)
            ):
                raise ValueError(f"MemFolio memory manifest has invalid unit IDs: {run_dir}")
            if manifest.get("append"):
                if stored_unit_ids != expected_unit_ids[:len(stored_unit_ids)]:
                    raise ValueError(
                        f"MemFolio append manifest does not match current evaluation units: {run_dir}"
                    )
            elif stored_unit_ids != expected_unit_ids and not (
                self.execution_stage == "query"
                and set(expected_unit_ids).issubset(stored_unit_ids)
            ):
                raise ValueError(
                    f"MemFolio memory manifest does not match current evaluation units: {run_dir}"
                )

            expected_by_key = {
                (unit.context_id, unit.unit_id): unit
                for unit in units
                if unit.unit_id in stored_unit_ids
            }
            unit_order = {
                (unit.context_id, unit.unit_id): index
                for index, unit in enumerate(units)
                if unit.unit_id in stored_unit_ids
            }
            source_unit_order = {
                unit_id: index for index, unit_id in enumerate(stored_unit_ids)
            }
            snapshots = manifest.get("snapshots", [])
            if not isinstance(snapshots, list):
                raise ValueError(f"MemFolio memory manifest has an invalid snapshot list: {run_dir}")
            records: Dict[tuple[int, int], Dict[str, Any]] = {}
            for record in snapshots:
                if not isinstance(record, dict):
                    raise ValueError(f"MemFolio memory manifest has an invalid snapshot record: {run_dir}")
                try:
                    key = (int(record["context_id"]), int(record["unit_id"]))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"MemFolio snapshot record has no unit identity: {run_dir}") from exc
                if key in records:
                    raise ValueError(f"MemFolio memory manifest has duplicate snapshot record {key}")
                if key[1] not in source_unit_order:
                    raise ValueError(f"MemFolio snapshot record has unknown unit ID {key}")
                records[key] = record

            source_keys = sorted(
                records,
                key=lambda key: source_unit_order[key[1]],
            )
            source_indices = [source_unit_order[key[1]] for key in source_keys]
            if len(set(key[1] for key in source_keys)) != len(source_keys):
                raise ValueError(f"MemFolio memory manifest has duplicate snapshot unit IDs: {run_dir}")
            if source_indices != list(range(len(source_indices))):
                raise ValueError(
                    f"MemFolio building memory manifest snapshots are not a contiguous prefix: {run_dir}"
                )
            committed_keys = sorted(
                (key for key in records if key in expected_by_key),
                key=unit_order.__getitem__,
            )
            committed_indices = [unit_order[key] for key in committed_keys]
            if committed_indices != list(range(len(committed_indices))):
                raise ValueError(
                    f"MemFolio building memory manifest snapshots are not a contiguous prefix: {run_dir}"
                )
            if manifest.get("status") == "complete" and len(source_keys) != len(stored_unit_ids):
                raise ValueError(
                    f"MemFolio complete memory manifest snapshot list is incomplete: {run_dir}"
                )
            if source_keys and not committed_keys:
                raise ValueError(
                    f"MemFolio memory snapshots do not match the selected dataset units: {run_dir}"
                )

            selected_keys = committed_keys
            if saved_prefix is not None:
                required_fields = (
                    "context_id", "unit_id", "path", "integrity_hash",
                    "memory_state_sha256", "embedding_sha256",
                )
                if (
                    not isinstance(saved_prefix, dict)
                    or saved_prefix.get("build_id") != manifest.get("build_id")
                    or not isinstance(saved_prefix.get("snapshots"), list)
                ):
                    raise ValueError(
                        f"Saved MemFolio query prefix does not match memory source: {source_path}"
                    )
                frozen_records = saved_prefix["snapshots"]
                frozen_keys = []
                for frozen_record in frozen_records:
                    if not isinstance(frozen_record, dict):
                        raise ValueError(
                            f"Saved MemFolio query prefix is invalid: {source_path}"
                        )
                    try:
                        key = (int(frozen_record["context_id"]), int(frozen_record["unit_id"]))
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Saved MemFolio query prefix has no unit identity: {source_path}"
                        ) from exc
                    source_record = records.get(key)
                    if source_record is None or any(
                        frozen_record.get(field) != source_record.get(field)
                        for field in required_fields
                    ):
                        raise ValueError(
                            f"Frozen MemFolio query snapshot changed for unit {key}: {run_dir}"
                        )
                    frozen_keys.append(key)
                frozen_keys.sort(key=unit_order.__getitem__)
                if frozen_keys != committed_keys[:len(frozen_keys)]:
                    raise ValueError(
                        f"Saved MemFolio query prefix is not a committed prefix: {source_path}"
                    )
                selected_keys = frozen_keys

            for key in selected_keys:
                snapshot_payload = self._read_memory_snapshot(expected_by_key[key])
                if snapshot_payload is not None:
                    self._record_source_build_metrics(
                        expected_by_key[key], snapshot_payload
                    )
            self._memory_unit_ids = {
                unit_id for _, unit_id in selected_keys
            }
            if (
                saved_prefix is None
                and self._is_memfolio_method()
                and manifest.get("status") == "building"
            ):
                self._write_memory_source(
                    run_dir,
                    manifest,
                    committed_prefix={
                        "build_id": manifest.get("build_id"),
                        "snapshots": [
                            {
                                field: records[key].get(field)
                                for field in (
                                    "context_id", "unit_id", "path", "integrity_hash",
                                    "memory_state_sha256", "embedding_sha256",
                                )
                            }
                            for key in selected_keys
                        ],
                    },
                )
            run_label = run_dir.name if run_dir != self._memory_snapshot_root() else "legacy"
            self._log(f"Using {self._memory_method_label()} memory run: {run_label}")
            return

        if manifest.get("append"):
            if not set(stored_unit_ids).issubset(set(expected_unit_ids)):
                raise ValueError(
                    f"{self._memory_method_label()} append manifest contains unknown evaluation units: {run_dir}"
                )
        elif stored_unit_ids != expected_unit_ids:
            raise ValueError(
                f"{self._memory_method_label()} memory manifest does not match current evaluation units: {run_dir}"
            )
        snapshot_unit_ids = sorted(item.get("unit_id") for item in manifest.get("snapshots", []))
        if snapshot_unit_ids != sorted(stored_unit_ids):
            raise ValueError(
                f"{self._memory_method_label()} memory manifest snapshot list is incomplete: {run_dir}"
            )
        self._memory_unit_ids = set(stored_unit_ids)
        run_label = run_dir.name if run_dir != self._memory_snapshot_root() else "legacy"
        self._log(f"Using {self._memory_method_label()} memory run: {run_label}")

    def _complete_memory_snapshot_manifest(self) -> None:
        if self._memory_snapshot_manifest is None:
            return
        expected = self._memory_snapshot_manifest.get("unit_ids", [])
        completed = sorted(item["unit_id"] for item in self._memory_snapshot_manifest["snapshots"])
        expected = sorted(expected)
        if completed != expected:
            raise RuntimeError(
                f"{self._memory_method_label()} snapshot build is incomplete: expected units {expected}, got {completed}"
            )
        if self._is_memfolio_method():
            units_by_id = {unit.unit_id: unit for unit in self._get_evaluation_units()}
            for unit_id in expected:
                unit = units_by_id.get(unit_id)
                if unit is None or self._read_memory_snapshot(unit) is None:
                    raise RuntimeError(
                        f"{self._memory_method_label()} snapshot record is not valid for unit {unit_id}"
                    )
        if self._memory_snapshot_manifest.get("status") == "complete":
            return
        snapshot_logs = [
            {
                "unit_id": item.get("unit_id"),
                "context_id": item.get("context_id"),
                "session_count": item.get("session_count", 0),
                "total_time": item.get("memory_build_time", 0.0),
                "build_metrics": item.get("memory_build_metrics") or {},
                "memory_size": item.get("memory_size"),
                "restored_from_snapshot": bool(item.get("source")),
            }
            for item in self._memory_snapshot_manifest.get("snapshots", [])
        ]
        self._memory_snapshot_manifest["build_metrics"] = self._build_metrics_report(
            snapshot_logs
        )
        self._memory_snapshot_manifest["memory_size"] = copy.deepcopy(
            self._memory_snapshot_manifest["build_metrics"]["memory_size"]
        )
        self._memory_snapshot_manifest["status"] = "complete"
        self._memory_snapshot_manifest["completed_at"] = datetime.now().isoformat()
        self._write_memory_snapshot_manifest()

    @staticmethod
    def _snapshot_integrity_hash(payload: Dict[str, Any]) -> str:
        hash_payload = dict(payload)
        hash_payload.pop("integrity_hash", None)
        content = json.dumps(
            hash_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def _snapshot_semantic_hash(payload: Dict[str, Any]) -> str:
        """Hash canonical memory state without build or run telemetry."""
        memory_state = payload.get("memory_state")
        if isinstance(memory_state, dict) and memory_state.get("method") == "memfolio":
            def canonical(value: Any) -> Any:
                if isinstance(value, dict):
                    has_sidecar = value.get("storage") == "npy"
                    return {
                        key: canonical(item)
                        for key, item in sorted(value.items())
                        if not (has_sidecar and key in {"path", "values"})
                    }
                if isinstance(value, (list, tuple)):
                    return [canonical(item) for item in value]
                if isinstance(value, np.ndarray):
                    return value.tolist()
                if isinstance(value, np.generic):
                    return value.item()
                return value

            semantic_payload = {"memory_state": canonical(memory_state)}
        else:
            # Preserve the historical adapter digest contract.
            semantic_payload = {
                "memory_state": memory_state,
                "memory_build_telemetry": payload.get("memory_build_telemetry"),
                "memory_size": payload.get("memory_size"),
            }
        content = json.dumps(
            semantic_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def _legacy_snapshot_semantic_hash(payload: Dict[str, Any]) -> str:
        """Verify manifests written before MemFolio gained a state-only hash."""
        content = json.dumps(
            {
                "memory_state": payload.get("memory_state"),
                "memory_build_telemetry": payload.get("memory_build_telemetry"),
                "memory_size": payload.get("memory_size"),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def _snapshot_embedding_sha256(payload: Dict[str, Any]) -> str:
        """Return the published embedding sidecar digest, when present."""
        embeddings = (
            payload.get("memory_state", {})
            .get("system_state", {})
            .get("retriever", {})
            .get("embeddings")
        )
        return str(embeddings.get("sha256", "")) if isinstance(embeddings, dict) else ""

    @staticmethod
    def _measure_snapshot_memory_size(
        payload: Dict[str, Any],
        snapshot_path: Path,
    ) -> Dict[str, Any]:
        """Measure the serialized retrieval state without snapshot metadata."""
        memory_state = payload.get("memory_state") or {}
        json_bytes = len(json.dumps(
            memory_state,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8"))
        system_state = memory_state.get("system_state") or {}
        embedding_bytes = sum(
            artifact_path.stat().st_size
            for artifact_path in memory_state_embedding_artifact_paths(
                memory_state, snapshot_path
            )
            if artifact_path.is_file()
        )
        memory_entries = system_state.get("memories") or []
        memory_chunks = (memory_state.get("agent_state") or {}).get(
            "memory_chunks"
        ) or []
        total_bytes = json_bytes + embedding_bytes
        return {
            "measurement": "serialized_memory_state",
            "bytes": total_bytes,
            "mib": round(total_bytes / (1024 ** 2), 6),
            "json_bytes": json_bytes,
            "embedding_bytes": embedding_bytes,
            "memory_entry_count": len(memory_entries),
            "memory_chunk_count": len(memory_chunks),
        }

    def _write_snapshot_payload(
        self,
        payload: Dict[str, Any],
        path: Path,
    ) -> Dict[str, Any]:
        """Publish a snapshot without invalidating the previous generation."""
        payload = copy.deepcopy(payload)
        memory_state = payload.get("memory_state")
        if not isinstance(memory_state, dict):
            raise ValueError("Memory snapshot state is invalid")
        publish_memory_state_embedding_artifacts(memory_state, path)

        payload["memory_size"] = self._measure_snapshot_memory_size(payload, path)
        payload["memory_state_sha256"] = self._snapshot_semantic_hash(payload)
        # Retain this field name for readers of the existing manifest schema.
        payload["semantic_content_sha256"] = payload["memory_state_sha256"]
        payload["integrity_hash"] = self._snapshot_integrity_hash(payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(f"{path.name}.tmp")
        with temporary_path.open("w", encoding="utf-8") as handle:
            dump_json_artifact(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        self._fsync_directory(path.parent)
        cleanup_memory_state_embedding_artifacts(memory_state, path)
        return payload

    def _read_snapshot_payload(
        self,
        path: Path,
        manifest: Dict[str, Any],
        unit: EvaluationUnit,
        *,
        require_current_config: bool = True,
        snapshot_record: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Read and validate a snapshot from any memory-run directory."""
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Cannot read {self._memory_method_label()} snapshot {path}: {truncate_error_message(exc)}"
            ) from exc
        if (
            payload.get("format") != "medmemorybench.memory_snapshot"
            or payload.get("version") != 1
            or payload.get("context_id") != unit.context_id
            or payload.get("unit_id") != unit.unit_id
            or payload.get("build_id") != manifest.get("build_id")
        ):
            raise ValueError(f"{self._memory_method_label()} snapshot metadata does not match unit {unit.unit_id}: {path}")
        expected_hash = self._snapshot_integrity_hash(payload)
        if payload.get("integrity_hash") != expected_hash:
            raise ValueError(f"{self._memory_method_label()} snapshot integrity check failed: {path}")
        if snapshot_record is not None:
            if (
                not isinstance(snapshot_record, dict)
                or snapshot_record.get("context_id") != unit.context_id
                or snapshot_record.get("unit_id") != unit.unit_id
                or snapshot_record.get("path") != path.name
            ):
                raise ValueError(
                    f"{self._memory_method_label()} manifest record does not commit snapshot {path}"
                )
        if require_current_config:
            manifest_path = path.parent / "manifest.json"
            if self.execution_stage == "query":
                config_compatible = is_manifest_query_compatible(
                    manifest,
                    self.method_config,
                    self.dataset_config,
                    manifest_path,
                    **(
                        {"allow_embedding_reindex": True}
                        if getattr(self, "reindex_embedding", False)
                        else {}
                    ),
                )
                mismatch_message = "query configuration"
            else:
                config_compatible = is_manifest_build_compatible(
                    manifest,
                    self._batch_config_hash(),
                    manifest_path,
                )
                mismatch_message = "build configuration"
            if not config_compatible:
                raise ValueError(
                    f"{self._memory_method_label()} snapshot {mismatch_message} does not match: {path}"
                )
        payload_build_hash = str(payload.get("build_config_hash") or "")
        if (
            require_current_config
            and self.execution_stage != "query"
            and payload_build_hash
            and payload_build_hash != self._batch_config_hash()
        ):
            raise ValueError(
                f"{self._memory_method_label()} snapshot payload build configuration does not match: {path}"
            )
        payload_query_hash = str(payload.get("retrieval_compatibility_hash") or "")
        if (
            require_current_config
            and self.execution_stage == "query"
            and not getattr(self, "reindex_embedding", False)
            and payload_query_hash
        ):
            payload_query_compatible = payload_query_hash == (
                compute_memory_query_compatibility_hash(
                    self.method_config, self.dataset_config
                )
            )
            if (
                not payload_query_compatible
                and self._is_memfolio_method()
                and payload_query_hash
                == str(manifest.get("retrieval_compatibility_hash") or "")
            ):
                payload_query_compatible = is_manifest_query_compatible(
                    manifest,
                    self.method_config,
                    self.dataset_config,
                    path.parent / "manifest.json",
                )
            if not payload_query_compatible:
                raise ValueError(
                    f"{self._memory_method_label()} snapshot payload query configuration does not match: {path}"
                )
        payload["memory_size"] = self._measure_snapshot_memory_size(payload, path)
        memory_state = payload.get("memory_state")
        semantic_hash = payload.get("memory_state_sha256")
        if semantic_hash is not None:
            semantic_matches = semantic_hash == self._snapshot_semantic_hash(payload)
        else:
            semantic_hash = payload.get("semantic_content_sha256")
            semantic_matches = (
                not semantic_hash
                or semantic_hash == self._legacy_snapshot_semantic_hash(payload)
            )
        if not isinstance(memory_state, dict):
            raise ValueError(f"{self._memory_method_label()} snapshot state is invalid: {path}")
        if memory_state.get("method") == "memfolio":
            expected_source_uids = [
                self._method_source_uid(session)
                for session in unit.sessions_to_inject
            ]
            source_uids = payload.get("source_uids", payload.get("session_ids"))
            if source_uids != expected_source_uids:
                raise ValueError(
                    f"MemFolio snapshot source UIDs do not match evaluation unit {unit.unit_id}: {path}"
                )
        load_memory_state_embedding_artifacts(memory_state, path)
        if (
            memory_state.get("method") == "memfolio"
            and memory_state.get("schema_version") == MemFolioStore.SCHEMA_VERSION
        ):
            # Validate MemFolio's semantic ID mappings before append/resume
            # can copy an otherwise syntactically valid sidecar set.
            MemFolioStore.from_export(memory_state)
        if snapshot_record is not None:
            if snapshot_record.get("integrity_hash") != expected_hash:
                raise ValueError(
                    f"{self._memory_method_label()} manifest record does not commit snapshot {path}"
                )
            recorded_state_hash = snapshot_record.get("memory_state_sha256")
            if recorded_state_hash is None:
                recorded_state_hash = snapshot_record.get("semantic_content_sha256")
            if recorded_state_hash is not None:
                payload_state_hash = payload.get("memory_state_sha256")
                if payload_state_hash is not None:
                    state_hash_matches = recorded_state_hash == payload_state_hash
                else:
                    state_hash_matches = recorded_state_hash == self._legacy_snapshot_semantic_hash(payload)
                if not state_hash_matches:
                    raise ValueError(
                        f"{self._memory_method_label()} manifest memory-state hash mismatch: {path}"
                    )
            recorded_embedding_hash = snapshot_record.get("embedding_sha256")
            if (
                recorded_embedding_hash is not None
                and recorded_embedding_hash != self._snapshot_embedding_sha256(payload)
            ):
                raise ValueError(
                    f"{self._memory_method_label()} manifest sidecar hash mismatch: {path}"
                )
        if not semantic_matches:
            raise ValueError(f"{self._memory_method_label()} snapshot semantic hash mismatch: {path}")
        if getattr(self, "reindex_embedding", False):
            payload["memory_state"] = self._reindex_snapshot_memory_state(
                path,
                memory_state,
                unit.context_id,
                str(payload.get("integrity_hash") or ""),
            )
        return payload

    def _reindex_snapshot_memory_state(
        self,
        path: Path,
        state: Dict[str, Any],
        context_id: Any,
        source_integrity_hash: str,
    ) -> Dict[str, Any]:
        """Load or publish a query-child dense index without touching the source."""
        target_hash = compute_memory_query_compatibility_hash(
            self.method_config,
            self.dataset_config,
        )
        derived_path = reindex_cache_path(self.output_dir, path, target_hash)
        cache_key = str(derived_path.resolve())
        with self._embedding_reindex_lock:
            cached = self._embedding_reindex_cache.get(cache_key)
            if cached is not None:
                return copy.deepcopy(cached)
            if derived_path.exists():
                try:
                    reindexed, details = load_reindexed_memory_cache(
                        derived_path,
                        source_snapshot=path,
                        source_integrity_hash=source_integrity_hash,
                        target_compatibility_hash=target_hash,
                        method_name=self.method_config.method_name,
                        context_id=context_id,
                    )
                    self._embedding_reindex_records.append({
                        "source_snapshot": str(path),
                        "context_id": context_id,
                        **details,
                    })
                    self._embedding_reindex_cache[cache_key] = copy.deepcopy(reindexed)
                    self._log(f"      Loaded reindexed query embeddings: {derived_path}")
                    return reindexed
                except ValueError as exc:
                    self._log(
                        f"      Reindexed embedding cache will be rebuilt: {exc}",
                        level="WARNING",
                    )
            manager = self.agent_manager
            if manager is None:
                manager = self._embedding_reindex_manager
            if manager is None:
                manager = AgentManager(
                    method_config=self.method_config,
                    dataset_config=self.dataset_config,
                    batch_api=False,
                    workers=1,
                    query_only=True,
                )
                self._embedding_reindex_manager = manager
            reindexed, details = manager.reindex_memory_state(
                state,
                context_id=context_id,
            )
            details = publish_reindexed_memory_cache(
                derived_path,
                reindexed,
                details,
                source_snapshot=path,
                source_integrity_hash=source_integrity_hash,
                target_compatibility_hash=target_hash,
                method_name=self.method_config.method_name,
                context_id=context_id,
            )
            record = {
                "source_snapshot": str(path),
                "context_id": context_id,
                **details,
            }
            self._embedding_reindex_records.append(record)
            self._embedding_reindex_cache[cache_key] = copy.deepcopy(reindexed)
            self._log(
                "      Reindexed query embeddings: "
                f"items={details.get('item_count', 0)}, "
                f"dimension={details.get('dimension')}, "
                f"duration={details.get('duration_seconds', 0.0):.3f}s, "
                f"cache={derived_path}"
            )
            return reindexed

    def _write_memory_snapshot(
        self,
        unit: EvaluationUnit,
        memory_build_time: float = 0.0,
        memory_build_metrics: Optional[Dict[str, Any]] = None,
        memory_build_telemetry: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Persist the exact post-build state, then atomically publish it."""
        path = self._memory_snapshot_path(unit)
        state = self.agent_manager.export_memory_state(context_id=unit.context_id)
        binary_artifact_exporter = getattr(
            self.agent_manager, "export_memory_binary_artifacts", None
        )
        if callable(binary_artifact_exporter):
            binary_artifacts = binary_artifact_exporter(context_id=unit.context_id)
            if binary_artifacts:
                state["embedding_artifacts"] = binary_artifacts
        snapshot_build_telemetry = copy.deepcopy(
            memory_build_telemetry
            if memory_build_telemetry is not None
            else next((
                log for log in reversed(getattr(self, "_memory_build_logs", []))
                if log.get("context_id") == unit.context_id
                and log.get("unit_id") == unit.unit_id
            ), {})
        )
        if isinstance(snapshot_build_telemetry, dict):
            build_metrics = snapshot_build_telemetry.get("build_metrics")
            gate_metrics = (
                build_metrics.get("candidate_gate_telemetry")
                if isinstance(build_metrics, dict) else None
            )
            if isinstance(gate_metrics, dict):
                gate_metrics["samples"] = []
        payload = {
            "format": "medmemorybench.memory_snapshot",
            "version": 1,
            "method_name": self.method_config.method_name,
            "model_name": self.method_config.model.name,
            "config_hash": self._batch_config_hash(),
            "build_config_hash": self._batch_config_hash(),
            "retrieval_config_hash": compute_query_config_hash(
                self.method_config, self.dataset_config
            ),
            "retrieval_compatibility_hash": compute_memory_query_compatibility_hash(
                self.method_config, self.dataset_config
            ),
            "build_id": self._memory_snapshot_manifest["build_id"],
            "context_id": unit.context_id,
            "unit_id": unit.unit_id,
            "evaluation_session_id": unit.metadata.get("eval_session_id"),
            "source_identity_schema_version": 1,
            "source_uids": [
                self._method_source_uid(session)
                for session in unit.sessions_to_inject
            ],
            # Retained for readers of version-1 snapshots; values are source UIDs.
            "session_ids": [
                self._method_source_uid(session)
                for session in unit.sessions_to_inject
            ],
            "memory_build_time": memory_build_time,
            "memory_build_metrics": copy.deepcopy(memory_build_metrics or {}),
            "memory_build_telemetry": snapshot_build_telemetry,
            "usage_ledger_operations": copy.deepcopy(
                (memory_build_telemetry or {}).get("usage_ledger_operations", [])
                if memory_build_telemetry is not None
                else next((
                    log.get("usage_ledger_operations", [])
                    for log in reversed(getattr(self, "_memory_build_logs", []))
                    if log.get("context_id") == unit.context_id
                    and log.get("unit_id") == unit.unit_id
                ), [])
            ),
            "feature_configuration": self._method_feature_configuration(),
            "created_at": datetime.now().isoformat(),
            "memory_state": state,
        }
        payload = self._write_snapshot_payload(payload, path)
        # Sidecars and JSON are durable first. Validate the complete export
        # before publishing the manifest record that commits this unit.
        self._read_snapshot_payload(
            path,
            self._memory_snapshot_manifest,
            unit,
            require_current_config=True,
        )
        memory_size = copy.deepcopy(payload.get("memory_size"))
        snapshot_record = {
            "unit_id": unit.unit_id,
            "context_id": unit.context_id,
            "path": path.name,
            "integrity_hash": payload["integrity_hash"],
            "memory_state_sha256": payload["memory_state_sha256"],
            "semantic_content_sha256": payload["semantic_content_sha256"],
            "embedding_sha256": self._snapshot_embedding_sha256(payload),
            "session_count": len(unit.sessions_to_inject),
            "memory_build_time": memory_build_time,
            "memory_build_metrics": copy.deepcopy(memory_build_metrics or {}),
            "memory_size": memory_size,
        }
        snapshots = self._memory_snapshot_manifest["snapshots"]
        snapshots[:] = [
            item for item in snapshots
            if not (
                item.get("context_id") == unit.context_id
                and item.get("unit_id") == unit.unit_id
            )
        ]
        snapshots.append(snapshot_record)
        snapshots.sort(key=lambda item: item["unit_id"])
        for log in reversed(getattr(self, "_memory_build_logs", [])):
            if (
                log.get("unit_id") == unit.unit_id
                and log.get("context_id") == unit.context_id
            ):
                log["memory_size"] = copy.deepcopy(memory_size)
                break
        if memory_build_telemetry is not None:
            memory_build_telemetry["memory_size"] = copy.deepcopy(memory_size)
            memory_build_telemetry["memory_snapshot"] = str(path)
        self._write_memory_snapshot_manifest()
        return path

    @staticmethod
    def _find_memory_snapshot_record(
        unit: EvaluationUnit,
        manifest: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        matches = [
            item for item in manifest.get("snapshots", [])
            if isinstance(item, dict)
            and item.get("context_id") == unit.context_id
            and item.get("unit_id") == unit.unit_id
        ]
        if len(matches) > 1:
            raise ValueError(
                f"Memory manifest contains duplicate records for unit {unit.unit_id}"
            )
        return matches[0] if matches else None

    def _read_memory_snapshot(
        self,
        unit: EvaluationUnit,
        *,
        require_current_config: bool = True,
    ) -> Optional[Dict[str, Any]]:
        path = self._memory_snapshot_path(unit)
        if self._memory_snapshot_manifest is None:
            raise RuntimeError(
                f"{self._memory_method_label()} memory snapshot manifest has not been loaded"
            )
        record = self._find_memory_snapshot_record(
            unit,
            self._memory_snapshot_manifest,
        )
        memfolio_commit = self._is_memfolio_method()
        if memfolio_commit and record is None:
            # A snapshot file without its manifest commit record is an orphan.
            return None
        if not path.exists():
            if memfolio_commit and record is not None:
                raise ValueError(
                    f"{self._memory_method_label()} manifest commits a missing snapshot: {path}"
                )
            return None
        payload = self._read_snapshot_payload(
            path,
            self._memory_snapshot_manifest,
            unit,
            require_current_config=require_current_config,
            snapshot_record=(record if memfolio_commit else None),
        )
        return payload

    def _restore_memory_snapshot(self, unit: EvaluationUnit) -> Path:
        """Reload the just-written state before retrieval starts."""
        payload = self._read_memory_snapshot(unit)
        if payload is None:
            raise RuntimeError(
                f"{self._memory_method_label()} snapshot is unavailable for unit {unit.unit_id}"
            )
        self.agent_manager.import_memory_state(
            payload["memory_state"],
            context_id=unit.context_id,
        )
        return self._memory_snapshot_path(unit)

    def _save_and_restore_unit_memory(
        self,
        unit: EvaluationUnit,
        memory_build_time: float = 0.0,
        memory_build_metrics: Optional[Dict[str, Any]] = None,
        memory_build_telemetry: Optional[Dict[str, Any]] = None,
    ) -> Optional[Path]:
        if (
            self.dry_run
            or getattr(self, "_memory_snapshot_manifest", None) is None
            or not self._supports_memory_snapshots()
        ):
            return None
        self._log("    --- Memory Snapshot Start ---")
        path = self._write_memory_snapshot(
            unit,
            memory_build_time=memory_build_time,
            memory_build_metrics=memory_build_metrics,
            memory_build_telemetry=memory_build_telemetry,
        )
        self._restore_memory_snapshot(unit)
        self._log(f"      Saved and restored retrieval state: {path}")
        self._log("    --- Memory Snapshot Done ---")
        return path

    def _restore_completed_unit_for_resume(
        self,
        unit: EvaluationUnit,
    ) -> Optional[Dict[str, Any]]:
        if (
            not (
                getattr(self, "resume", False)
                or getattr(self, "force_resume", False)
            )
            or self.dry_run
            or getattr(self, "_memory_snapshot_manifest", None) is None
            or not self._supports_memory_snapshots()
        ):
            return None
        payload = self._read_memory_snapshot(unit)
        if payload is None:
            return None
        self.agent_manager.import_memory_state(
            payload["memory_state"],
            context_id=unit.context_id,
        )
        self._log(
            f"      [Resume] Restored completed unit state from "
            f"{self._memory_snapshot_path(unit)}"
        )
        return payload

    def _batch_manifest_config_hash(self) -> str:
        """Namespace manifests by checkpoint so only --resume reuses a run."""
        checkpoint_manager = getattr(self, "_checkpoint_manager", None)
        checkpoint = getattr(checkpoint_manager, "_checkpoint", None)
        preserved = checkpoint.judge_refresh.get("answer_batch_manifest_config_hash") if checkpoint else None
        if preserved:
            return preserved
        config_hash = self._batch_config_hash()
        method = getattr(self, "method_config", None)
        query_model = getattr(method, "model", None)
        build_model = getattr(method, "memorize_model", None) or query_model
        judge_model = getattr(self, "resolved_judge_model", None)
        roles = tuple(
            getattr(model, "batch", True)
            for model in (query_model, build_model, judge_model)
        )
        if roles != (True, True, True):
            config_hash += hashlib.sha256(repr(roles).encode()).hexdigest()[:12]
        checkpoint_manager = getattr(self, "_checkpoint_manager", None)
        scope = (
            checkpoint_manager.get_batch_manifest_scope()
            if checkpoint_manager
            else ""
        )
        # Older checkpoints have no scope and retain their legacy manifest path.
        return f"{config_hash}{scope.replace('-', '')}" if scope else config_hash

    def _batch_manifest_path(self, stem: str, model: str) -> Path:
        """Keep manifests isolated when different methods share one output directory."""
        return scoped_manifest_path(
            self.output_dir / "batch",
            stem,
            model=model,
            config_hash=self._batch_manifest_config_hash(),
        )

    def _deferred_judge_state_paths(self) -> List[Path]:
        batch_dir = self.output_dir / "batch"
        return sorted(batch_dir.glob(
            f"medmemorybench_deferred_judges-*-{self._judge_batch_config_hash()}.json"
        ))

    def _save_deferred_judges(self, judge_client) -> None:
        """Persist judge inputs before submitting so resume never regenerates them."""
        path = scoped_manifest_path(
            self.output_dir / "batch",
            "medmemorybench_deferred_judges",
            model=judge_client.model,
            config_hash=self._judge_batch_config_hash(),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "config_hash": self._judge_batch_config_hash(),
            "judge_model": judge_client.model,
            "items": self._deferred_judges,
        }
        atomic_dump_json(path, payload)

    def _load_deferred_judges(self) -> None:
        """Restore submitted-or-ready judge work before rebuilding evaluation units."""
        paths = self._deferred_judge_state_paths()
        expected_hash = self._judge_batch_config_hash()
        old_judge = False
        if not paths and getattr(self, "refresh_judge", False):
            original = self._checkpoint_manager._checkpoint.judge_refresh.get("original_judge_configuration")
            run_config = json.loads((self.output_dir / "run_config.json").read_text(encoding="utf-8"))
            previous_judges = [entry["from_configuration"] for entry in reversed(run_config.get("judge_refresh_history", []))]
            if original:
                previous_judges.append(original)
            for previous_judge in previous_judges:
                expected_hash = self._judge_batch_config_hash(previous_judge)
                paths = sorted((self.output_dir / "batch").glob(
                    f"medmemorybench_deferred_judges-*-{expected_hash}.json"
                ))
                if paths:
                    old_judge = expected_hash != self._judge_batch_config_hash()
                    break
        if not paths:
            return
        if len(paths) != 1:
            raise VertexBatchError(
                "Found multiple deferred-judge state files for this configuration. "
                "Use a separate output directory to resume safely."
            )
        path = paths[0]
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise VertexBatchError(
                f"Cannot read deferred judge state {path}: {truncate_error_message(exc)}"
            ) from exc
        if (
            payload.get("version") != 1
            or payload.get("config_hash") != expected_hash
        ):
            raise VertexBatchError(f"Deferred judge state does not match this evaluator: {path}")
        items = payload.get("items")
        if not isinstance(items, list):
            raise VertexBatchError(f"Deferred judge state is invalid: {path}")
        # Older deferred-state files did not carry the unit identity. Recover
        # it from the immutable dataset order so ledger IDs remain identical
        # to the original query result rather than creating an ``unknown``
        # duplicate operation on resume.
        unit_by_query = {
            (unit.context_id, query.query_id): unit.unit_id
            for unit in self._get_evaluation_units()
            for query in unit.queries_to_evaluate
        }
        for item in items:
            if isinstance(item, dict) and item.get("unit_id") is None:
                item["unit_id"] = unit_by_query.get(
                    (item.get("persona_id"), item.get("query_id"))
                )
        if old_judge:
            queries = {(unit.context_id, query.query_id): query
                       for unit in self._get_evaluation_units() for query in unit.queries_to_evaluate}
            self._deferred_judges = []
            for item in items:
                if self._checkpoint_manager.is_query_completed(item["query_id"], persona_id=item["persona_id"]):
                    continue
                # Rebuild judge prompts from immutable dataset gold and the
                # saved method answer, never from an old judge's batch output.
                query = queries[(item["persona_id"], item["query_id"])]
                scored = self._score_agent_response(
                    query, {"output": item["model_output"], "query_time": item["query_time"],
                            "retrieved_memories": item["retrieved_memories"], "retrieved_count": item["retrieved_count"],
                            "extra": item.get("response_extra", {})},
                    context_id=item["persona_id"], unit_id=item["unit_id"],
                    memory_construction_time=item["memory_construction_time"],
                    execution_usage={key: value for key, value in (item.get("execution_usage") or {}).items()
                                     if not key.startswith("judge")},
                    artifact_references={key: value for key, value in (item.get("artifact_references") or {}).items()
                                         if key != "judge"},
                    saved_details={"metric_groups": {RETRIEVAL_QUALITY_GROUP: item.get("retrieval_quality")},
                                   "planner": item.get("planner")},
                )
                if scored is not None:
                    self._checkpoint_manager.mark_query_completed(scored.query_id, scored.to_dict(), persona_id=item["persona_id"])
            return
        # Keep the full request set: a submitted batch manifest fingerprints
        # every request, including results already journaled locally.
        self._deferred_judges = items
        self._log(f"[Batch] Restored {len(self._deferred_judges):,} deferred LLM-judge request(s) from {path}.")

    def _clear_deferred_judges(self) -> None:
        for path in self._deferred_judge_state_paths():
            path.unlink(missing_ok=True)
        self._deferred_judges = []

    def _is_deferred_judge_query(self, query_id: str, persona_id: Optional[int] = None) -> bool:
        return any(
            item.get("query_id") == query_id
            and (persona_id is None or item.get("persona_id") == persona_id)
            for item in getattr(self, "_deferred_judges", [])
        )

    def _flush_query_checkpoint(self) -> None:
        """Flush supported checkpoint managers without constraining test adapters."""
        checkpoint_manager = getattr(self, "_checkpoint_manager", None)
        flush = getattr(checkpoint_manager, "flush_query_progress", None)
        if callable(flush):
            flush(force=True)

    def _cumulative_active_runtime(self, invocation_seconds: float) -> float:
        """Return logical active time without depending on full initialization."""
        resumed = max(float(getattr(self, "_resumed_runtime_seconds", 0.0) or 0.0), 0.0)
        return resumed + max(float(invocation_seconds or 0.0), 0.0)

    def _persist_active_runtime(self, invocation_seconds: float) -> float:
        """Persist active time when the configured checkpoint supports it."""
        total = self._cumulative_active_runtime(invocation_seconds)
        manager = getattr(self, "_checkpoint_manager", None)
        persist = getattr(manager, "set_accumulated_runtime", None)
        if callable(persist):
            persist(total)
        return total

    def evaluate(self) -> EvaluationReport:
        start_time = datetime.now()

        get_usage_tracker().reset()

        self._init_dataset()

        if self.execution_stage != "all" and not self._supports_configured_memory_snapshots():
            raise ValueError(
                "Separated memory/query execution requires a snapshot-backed method"
            )
        if getattr(self, "append", False):
            if not self._supports_configured_memory_snapshots():
                raise ValueError("--append requires a snapshot-backed method")
            self._prepare_append_plan()

        resumed = False
        if self.resume and self._checkpoint_enabled:
            resumed = self._try_resume_from_checkpoint()

        if self.execution_stage == "query":
            self._load_memory_snapshot_manifest()
        elif not self.dry_run and (
            self.method_config.method_name.lower() == "memfolio"
            or self.execution_stage == "memory"
            or getattr(self, "append", False)
        ) and self._supports_configured_memory_snapshots():
            self._start_memory_snapshot_manifest(resume_existing=resumed)

        # Deferred judge inputs belong to the loaded checkpoint namespace.
        # Do not attach a fresh run to an older namespace when no checkpoint
        # was successfully resumed.
        if resumed and self.batch_api and not self.dry_run:
            self._load_deferred_judges()

        # Query-only runs still submit batch work, so they need the same unique
        # checkpoint-backed manifest scope as full runs. Without this, a fresh
        # query invocation falls back to the config-only legacy manifest name.
        if not resumed and self._checkpoint_enabled:
            self._create_new_checkpoint()

        try:
            try:
                self._run_evaluation_loop()
            finally:
                self._finish_query_progress()

            self._flush_query_checkpoint()
            self._persist_active_runtime((datetime.now() - start_time).total_seconds())

            if (
                self.execution_stage in {"all", "memory"}
                and not self.dry_run
                and self.method_config.method_name.lower() == "memfolio"
            ):
                self._complete_memory_snapshot_manifest()

            if (
                self._checkpoint_manager
                and self.execution_stage in {"all", "query"}
                and self._all_selected_queries_completed()
            ):
                # Final artifacts are published below while recovery state is
                # still present.  Deletion happens only after publication.
                pass
            elif self._checkpoint_manager and self.execution_stage == "memory":
                pass
        except BaseException:
            try:
                self._persist_active_runtime((datetime.now() - start_time).total_seconds())
            except Exception:
                pass
            try:
                self._flush_query_checkpoint()
            except Exception as checkpoint_error:
                self._log(
                    "Unable to save MedMemoryBench query checkpoint: "
                    f"{truncate_error_message(checkpoint_error)}",
                    level="WARNING",
                    terminal=False,
                )
            try:
                self._persist_memory_build_checkpoint(start_time)
            except Exception as checkpoint_error:
                self._log(
                    "Unable to save memory build checkpoint: "
                    f"{truncate_error_message(checkpoint_error)}",
                    level="WARNING",
                    terminal=False,
                )
            raise

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        total_duration = self._persist_active_runtime(duration)
        report = self._generate_report(start_time, end_time, total_duration)

        if self._checkpoint_manager and (
            self.execution_stage == "memory"
            or self._all_selected_queries_completed()
        ):
            # The outer run still has to commit run_config.json. Leave the
            # checkpoint and full journal intact until that commit is durable.
            self._log("Benchmark artifacts published; awaiting outer run commit")

        return report

    def _run_evaluation_loop(self) -> None:
        current_context_id = None

        units = self._get_evaluation_units()
        if getattr(self, "append", False) and self._append_target_index is not None:
            units = units[: self._append_target_index + 1]
        elif self.execution_stage == "query" and self._memory_unit_ids is not None:
            units = [unit for unit in units if unit.unit_id in self._memory_unit_ids]

        self._configure_query_progress(units)

        if self.execution_stage == "query" and self._query_worker_count() > 1 and len(units) > 1:
            try:
                self._start_query_progress()
                self._run_query_stage_parallel(units)
            finally:
                self._finish_query_progress()
            return

        with progress_iter(self, units, "Evaluation units", unit="unit") as progress_items:
            for unit in progress_items:
                persona_id = unit.context_id

                if self._checkpoint_manager and self._checkpoint_manager.is_persona_completed(persona_id):
                    self._log(f"Skipping completed Persona: {persona_id}")
                    continue

                if persona_id != current_context_id:
                    if current_context_id is not None and self.batch_api and getattr(self, "batch_mode", "combined") == "sequential":
                        self._complete_persona_batches(current_context_id)
                    if current_context_id is not None and self._checkpoint_manager and not self.batch_api and self._persona_queries_completed(current_context_id):
                        self._checkpoint_manager.complete_persona(current_context_id)

                    if current_context_id is not None:
                        self._log(f"\nSwitching Persona: {current_context_id} -> {persona_id}")

                    if not self.dry_run:
                        self._init_agent_for_context(
                            context_id=persona_id,
                            force_new=(self.dataset_config.evaluation_mode == "independent")
                        )

                    current_context_id = persona_id

                    if self._checkpoint_manager:
                        preserve_progress = (
                            self._session_level_force_resume()
                            and persona_id == getattr(self, "_force_resume_persona_id", None)
                        )
                        self._checkpoint_manager.start_persona(
                            persona_id,
                            preserve_progress=preserve_progress,
                        )

                if getattr(self, "execution_stage", "all") == "query":
                    snapshot_payload = self._read_memory_snapshot(unit)
                    if snapshot_payload is None:
                        raise FileNotFoundError(
                            f"No compatible {self._memory_method_label()} snapshot for evaluation unit {unit.unit_id}: "
                            f"{self._memory_snapshot_path(unit)}"
                        )
                    if not self._supports_memory_snapshots():
                        raise RuntimeError(
                            f"Method {self.method_config.method_name} does not support query-only snapshots"
                        )
                    self.agent_manager.import_memory_state(
                        snapshot_payload["memory_state"],
                        context_id=unit.context_id,
                    )
                    self._record_source_build_metrics(unit, snapshot_payload)
                    self._log(
                        f"\n  Evaluation Unit {unit.unit_id}: restored query-stage memory "
                        f"from {self._memory_snapshot_path(unit)}"
                    )
                    unit_results = self._evaluate_unit_queries(
                        unit,
                        total_memory_time=float(snapshot_payload.get("memory_build_time", 0.0)),
                    )
                elif getattr(self, "append", False):
                    unit_results = self._evaluate_append_unit(unit)
                else:
                    unit_results = self._evaluate_unit_with_checkpoint(unit)

                for result in unit_results:
                    self.aggregator.add_result(result)
                    self.result_collector.add_result(result, persona_id)

        if getattr(self, "execution_stage", "all") == "memory":
            self._finish_query_progress()
            return

        if self.batch_api and getattr(self, "batch_mode", "combined") == "sequential":
            if current_context_id is not None:
                self._complete_persona_batches(current_context_id)
            self._finish_query_progress()
            return

        for item in self._complete_combined_batch_queries():
            result = item["result"]
            persona_id = item["persona_id"]
            self.aggregator.add_result(result)
            self.result_collector.add_result(result, persona_id)
            if self._checkpoint_manager:
                self._checkpoint_manager.mark_query_completed(
                    result.query_id,
                    result.to_dict(),
                    persona_id=persona_id,
                )

        # Query-answer work is complete. Judge batches are a separate stage and
        # should not leave a completed query bar mounted while they run.
        self._finish_query_progress()

        had_deferred_judges = bool(self._deferred_judges)
        for item in self._complete_deferred_judges():
            result = item["result"]
            persona_id = item["persona_id"]
            self.aggregator.add_result(result)
            self.result_collector.add_result(result, persona_id)
            if self._checkpoint_manager:
                self._checkpoint_manager.mark_query_completed(
                    result.query_id,
                    result.to_dict(),
                    persona_id=persona_id,
                )
        if had_deferred_judges:
            self._clear_deferred_judges()

        if self._checkpoint_manager and self.batch_api:
            for persona_id in self.dataset.get_persona_ids():
                if self._persona_queries_completed(persona_id):
                    self._checkpoint_manager.complete_persona(persona_id)
        elif current_context_id is not None and self._checkpoint_manager:
            if self._persona_queries_completed(current_context_id):
                self._checkpoint_manager.complete_persona(current_context_id)
        self._finish_query_progress()

    def _complete_persona_batches(self, persona_id) -> None:
        """Durably finish one persona after all its units have prepared requests."""
        for item in self._complete_combined_batch_queries(persona_id):
            result = item["result"]
            self.aggregator.add_result(result)
            self.result_collector.add_result(result, persona_id)
            if self._checkpoint_manager:
                self._checkpoint_manager.mark_query_completed(
                    result.query_id, result.to_dict(), persona_id=persona_id,
                )
        for item in self._complete_deferred_judges(persona_id):
            result = item["result"]
            self.aggregator.add_result(result)
            self.result_collector.add_result(result, persona_id)
            if self._checkpoint_manager:
                self._checkpoint_manager.mark_query_completed(
                    result.query_id, result.to_dict(), persona_id=persona_id,
                )
        self._deferred_judges = [
            item for item in self._deferred_judges if item["persona_id"] != persona_id
        ]
        if not self._deferred_judges:
            self._clear_deferred_judges()
        if self._checkpoint_manager and self._persona_queries_completed(persona_id):
            self._checkpoint_manager.complete_persona(persona_id)
        self._flush_query_checkpoint()

    def _run_query_stage_parallel(self, units: List[EvaluationUnit]) -> None:
        """Evaluate snapshot-backed units concurrently with isolated agents.

        Query-stage snapshots are immutable and independent, but ``AgentManager``
        keeps mutable active-memory state. Each task therefore owns a manager;
        shared report/checkpoint state is merged by this coordinator in dataset
        order after the workers finish.
        """
        if not hasattr(self, "_pending_batch_queries"):
            self._pending_batch_queries = []
        if not hasattr(self, "_pending_query_plan_requests"):
            self._pending_query_plan_requests = []
        if not hasattr(self, "_compiler_cache_hits"):
            self._compiler_cache_hits = 0
        if not hasattr(self, "_compiler_cache_misses"):
            self._compiler_cache_misses = 0
        if not hasattr(self, "_api_failures"):
            self._api_failures = []
        pending_units: List[tuple[EvaluationUnit, Dict[str, Any]]] = []
        deferred_query_ids = {
            item.get("query_id") for item in self._deferred_judges
        }
        for unit in units:
            if (
                self._checkpoint_manager
                and self._checkpoint_manager.is_persona_completed(unit.context_id)
            ):
                self._log(f"Skipping completed Persona: {unit.context_id}")
                continue
            payload = self._read_memory_snapshot(unit)
            if payload is None:
                raise FileNotFoundError(
                    f"No compatible {self._memory_method_label()} snapshot for evaluation unit {unit.unit_id}: "
                    f"{self._memory_snapshot_path(unit)}"
                )
            self._record_source_build_metrics(unit, payload)
            queries = [
                query
                for query in unit.queries_to_evaluate
                if not (
                    self._checkpoint_manager
                    and self._checkpoint_manager.is_query_completed(
                        query.query_id,
                        persona_id=unit.context_id,
                    )
                )
                and query.query_id not in deferred_query_ids
            ]
            pending_units.append((
                EvaluationUnit(
                    unit_id=unit.unit_id,
                    sessions_to_inject=unit.sessions_to_inject,
                    queries_to_evaluate=queries,
                    context_id=unit.context_id,
                    metadata={
                        **unit.metadata,
                        # Resume may omit completed queries from this worker,
                        # but memory-build time must retain the serial run's
                        # original per-query attribution.
                        "_query_stage_original_query_count": len(
                            unit.queries_to_evaluate
                        ),
                    },
                ),
                payload,
            ))

        if not pending_units:
            return

        # Batch completion/finalization uses the coordinator's manager. Worker
        # managers are independent and never mutate this active manager state.
        if self.batch_api:
            self._init_agent_for_context(
                context_id=pending_units[0][0].context_id,
                force_new=True,
            )
            if self._supports_batch_queries():
                self._get_batch_client()

        def create_worker(item: tuple[EvaluationUnit, Dict[str, Any]]) -> Dict[str, Any]:
            unit, payload = item
            worker = copy.copy(self)
            # The outer executor owns the complete worker budget. Never let an
            # isolated unit create a nested per-query executor.
            worker.workers = 1
            worker.query_workers = 1
            worker.agent_manager = AgentManager(
                method_config=self.method_config,
                dataset_config=self.dataset_config,
                batch_api=getattr(self, "memorize_batch_enabled", self.batch_api),
                batch_gcs_uri=getattr(self, "batch_gcs_uri", None),
                batch_wait=getattr(self, "batch_wait", False),
                workers=1,
                batch_manifest_dir=self.output_dir / "batch",
                batch_config_hash=self._batch_manifest_config_hash(),
                batch_progress_callback=self._log,
                query_only=self.execution_stage == "query",
            )
            # The checkpoint manager is a synchronized single-writer facade,
            # so workers may commit answer/judge/query-state boundaries
            # directly.  Leaving it unset creates a crash window in which a
            # worker has completed an answer but the coordinator has not yet
            # published the final MetricResult.
            worker._checkpoint_manager = self._checkpoint_manager
            worker._memory_build_logs = []
            worker._source_memory_build_logs = []
            worker._pending_batch_queries = []
            # A shallow evaluator copy would otherwise share this list with
            # the coordinator and sibling query-unit workers.
            worker._pending_query_plan_requests = []
            worker._deferred_judges = []
            worker._api_failures = []
            worker._api_failure_duration_seconds = 0.0
            worker._api_failure_lock = threading.Lock()
            worker._batch_fallback_logged = True
            worker._judge_batch_fallback_logged = True
            worker._batch_client = getattr(self, "_batch_client", None)
            worker._judge_batch_client = getattr(self, "_judge_batch_client", None)
            worker.agent_manager.import_memory_state(
                payload["memory_state"],
                context_id=unit.context_id,
            )
            return {
                "unit": unit,
                "payload": payload,
                "worker": worker,
                "results": [],
            }

        context_worker_count = min(self._query_worker_count(), len(pending_units))
        self._log(
            f"[Workers] Initializing {len(pending_units):,} isolated query-unit "
            f"contexts with up to {context_worker_count} workers."
        )
        with ThreadPoolExecutor(max_workers=context_worker_count) as executor:
            with progress_iter(
                self, executor.map(create_worker, pending_units), "Snapshot restore",
                total=len(pending_units), unit="unit",
            ) as restored_units:
                worker_results = list(restored_units)

        try:
            if self._supports_batch_queries():
                # Batch final-answer transport has one combined dispatch below.
                # Unit preparation is bounded by the same global worker budget.
                with ThreadPoolExecutor(max_workers=context_worker_count) as executor:
                    for item, results in zip(
                        worker_results,
                        executor.map(
                            lambda item: item["worker"]._evaluate_unit_queries(
                                item["unit"],
                                total_memory_time=float(
                                    item["payload"].get("memory_build_time", 0.0)
                                ),
                            ),
                            worker_results,
                        ),
                    ):
                        item["results"] = results
            else:
                query_jobs = [
                    (item, query)
                    for item in worker_results
                    for query in item["unit"].queries_to_evaluate
                ]
                query_worker_count = min(self._query_worker_count(), len(query_jobs))
                self._log(
                    f"[Workers] Running {len(query_jobs):,} real-time queries across "
                    f"{len(worker_results):,} query units with {query_worker_count} "
                    "workers total."
                )

                def evaluate_query_job(job):
                    item, query = job
                    unit = item["unit"]
                    worker = item["worker"]
                    try:
                        memory_time = float(
                            item["payload"].get("memory_build_time", 0.0)
                        ) / int(
                            unit.metadata.get(
                                "_query_stage_original_query_count",
                                len(unit.queries_to_evaluate),
                            )
                        )
                        if worker._supports_staged_queries():
                            result = worker._evaluate_query_staged(
                                query,
                                unit.context_id,
                                memory_time_per_query=memory_time,
                                unit_id=unit.unit_id,
                            )
                        else:
                            result = worker._evaluate_query(
                                query,
                                unit.context_id,
                                memory_time_per_query=memory_time,
                                unit_id=unit.unit_id,
                            )
                        return item, result
                    finally:
                        self._advance_query_progress(
                            query.query_id,
                            context_id=unit.context_id,
                        )

                if query_jobs:
                    with ThreadPoolExecutor(max_workers=query_worker_count) as executor:
                        futures = [executor.submit(evaluate_query_job, job) for job in query_jobs]
                        for future in as_completed(futures):
                            item, result = future.result()
                            # Journal completion order for crash recovery; the
                            # per-unit result list remains in dataset order.
                            if result is not None and self._checkpoint_manager:
                                self._checkpoint_manager.mark_query_completed(
                                    result.query_id,
                                    result.to_dict(),
                                    persona_id=item["unit"].context_id,
                                )
                            if result is not None:
                                item["results"].append(result)
                    # Restore deterministic report ordering after concurrent
                    # durable commits.
                    for item in worker_results:
                        item["results"].sort(
                            key=lambda result: next(
                                (index for index, query in enumerate(item["unit"].queries_to_evaluate)
                                 if query.query_id == result.query_id),
                                len(item["unit"].queries_to_evaluate),
                            )
                        )
        finally:
            for item in worker_results:
                worker = item["worker"]
                # Merge failure and pending-operation journals even when a
                # worker future raises.  Otherwise an exception during a
                # parallel query can discard terminal failure accounting
                # before the outer evaluator persists the checkpoint.
                self._api_failures.extend(worker._api_failures)
                self._api_failure_duration_seconds = (
                    getattr(self, "_api_failure_duration_seconds", 0.0)
                    + worker._api_failure_duration_seconds
                )
                self._pending_batch_queries.extend(worker._pending_batch_queries)
                self._pending_query_plan_requests.extend(
                    worker._pending_query_plan_requests
                )
                self._compiler_cache_hits += getattr(worker, "_compiler_cache_hits", 0)
                self._compiler_cache_misses += getattr(worker, "_compiler_cache_misses", 0)
                self._deferred_judges.extend(worker._deferred_judges)
                worker.agent_manager.reset()

        for item in worker_results:
            for result in item["results"]:
                self.aggregator.add_result(result)
                self.result_collector.add_result(result, item["unit"].context_id)
                if (
                    self._checkpoint_manager
                    and not self._uses_final_result_query_checkpoint()
                ):
                    self._checkpoint_manager.mark_query_completed(
                        result.query_id,
                        result.to_dict(),
                        persona_id=item["unit"].context_id,
                    )

        for item in self._complete_combined_batch_queries():
            result = item["result"]
            persona_id = item["persona_id"]
            self.aggregator.add_result(result)
            self.result_collector.add_result(result, persona_id)
            if self._checkpoint_manager:
                self._checkpoint_manager.mark_query_completed(
                    result.query_id,
                    result.to_dict(),
                    persona_id=persona_id,
                )

        self._finish_query_progress()

        had_deferred_judges = bool(self._deferred_judges)
        for item in self._complete_deferred_judges():
            result = item["result"]
            persona_id = item["persona_id"]
            self.aggregator.add_result(result)
            self.result_collector.add_result(result, persona_id)
            if self._checkpoint_manager:
                self._checkpoint_manager.mark_query_completed(
                    result.query_id,
                    result.to_dict(),
                    persona_id=persona_id,
                )
        if had_deferred_judges:
            self._clear_deferred_judges()

        if self._checkpoint_manager and self.batch_api:
            for persona_id in self.dataset.get_persona_ids():
                if self._persona_queries_completed(persona_id):
                    self._checkpoint_manager.complete_persona(persona_id)
        elif self._checkpoint_manager:
            for unit, _ in pending_units:
                if self._persona_queries_completed(unit.context_id):
                    self._checkpoint_manager.complete_persona(unit.context_id)

    def _evaluate_append_unit(self, unit: EvaluationUnit) -> List[MetricResult]:
        """Reuse a carried-forward snapshot or build the next missing unit."""
        snapshot_payload = self._read_memory_snapshot(unit)
        if snapshot_payload is not None:
            if not self._supports_memory_snapshots():
                raise RuntimeError(
                    f"Method {self.method_config.method_name} does not support append snapshots"
                )
            self.agent_manager.import_memory_state(
                snapshot_payload["memory_state"],
                context_id=unit.context_id,
            )
            self._record_source_build_metrics(unit, snapshot_payload)
            self._log(
                f"\n  Evaluation Unit {unit.unit_id}: restored append memory from "
                f"{self._memory_snapshot_path(unit)}"
            )
            if self.execution_stage == "memory":
                return []
            return self._evaluate_unit_queries(
                unit,
                total_memory_time=float(snapshot_payload.get("memory_build_time", 0.0)),
            )
        return self._evaluate_unit_with_checkpoint(unit)

    def _evaluate_unit_with_checkpoint(self, unit: EvaluationUnit) -> List[MetricResult]:
        """Evaluate unit with checkpoint support."""
        atomic_memfolio = self._uses_unit_atomic_memory_checkpoint()
        unit_usage_before = (
            get_usage_tracker().get_stats() if atomic_memfolio else {}
        )
        source_integrity = self._validate_unit_source_integrity(unit)
        self._log(
            f"\nUnit {unit.unit_id} | persona={unit.context_id} | "
            f"sessions={len(unit.sessions_to_inject)} | queries={len(unit.queries_to_evaluate)}"
        )

        results = []

        self._log(f"  Memory build started ({len(unit.sessions_to_inject)} sessions)")

        memory_build_failed = False
        total_memory_time = 0.0
        staged_build_wall_time = None
        session_build_results = []  # Store per-session build results
        total_passages = 0
        restored_payload = self._restore_completed_unit_for_resume(unit)
        restored_completed_unit = restored_payload is not None
        restored_build_log = None
        if restored_payload is not None:
            total_memory_time = float(restored_payload.get("memory_build_time", 0.0))
            snapshot_log = restored_payload.get("memory_build_telemetry")
            if not isinstance(snapshot_log, dict) or not snapshot_log:
                snapshot_log = next(
                    (
                        item for item in reversed(
                            getattr(self, "_source_memory_build_logs", [])
                        )
                        if item.get("context_id") == unit.context_id
                        and item.get("unit_id") == unit.unit_id
                    ),
                    None,
                )
            if isinstance(snapshot_log, dict):
                restored_build_log = copy.deepcopy(snapshot_log)
                session_build_results = copy.deepcopy(
                    restored_build_log.get("session_builds") or []
                )

        if self.dry_run:
            self._log(f"    [Dry Run] Skipping memory build")
        else:
            total_sessions = len(unit.sessions_to_inject)
            session_ids = []

            method_name = str(getattr(getattr(self, "method_config", None), "method_name", "")).lower()
            pending_sessions = list(unit.sessions_to_inject)
            if self._session_level_force_resume() and not self._supports_memory_snapshots() and self._checkpoint_manager:
                pending_sessions = [
                    session for session in pending_sessions
                    if not self._checkpoint_manager.is_session_injected(self._method_source_uid(session), persona_id=unit.context_id)
                ]
            supports_staged_memory = getattr(self.agent_manager, "supports_staged_memory", None)
            staged_memfolio = "memfolio" in method_name and len(pending_sessions) > 1 and callable(supports_staged_memory) and supports_staged_memory()
            use_session_markers = not atomic_memfolio
            sessions_to_process = unit.sessions_to_inject
            if staged_memfolio and not restored_completed_unit:
                # Extraction and embedding are independent per source session;
                # the returned preparations are committed below in source order.
                staged_items = []
                pending_ids = {self._method_source_uid(session) for session in pending_sessions}
                for idx, session in enumerate(unit.sessions_to_inject):
                    source_uid = self._method_source_uid(session)
                    if source_uid not in pending_ids:
                        continue
                    session_ids.append(source_uid)
                    session_scope = normalize_scope(explicit=session.conversation_scope)
                    source_messages = session.metadata.get("messages", []) or [{"speaker": "Unknown", "content": session.content, "source_turn_id": None}]
                    for turn_index, item in enumerate(source_messages):
                        staged_item = dict(item)
                        staged_item.setdefault("source_session_id", source_uid)
                        staged_item.setdefault("source_uid", source_uid)
                        staged_item.setdefault("source_session_index", idx)
                        staged_item.setdefault("source_turn_id", item.get("turn_id", item.get("dia_id", turn_index)))
                        staged_item.setdefault("source_event_id", session.metadata.get("event_id"))
                        staged_item.setdefault("timestamp", session.timestamp)
                        staged_item.setdefault("conversation_scope", session_scope)
                        staged_items.append(staged_item)
                    marker = getattr(self._checkpoint_manager, "mark_session_started", None)
                    if use_session_markers and callable(marker):
                        marker(source_uid, unit.unit_id)
                staged_start = time.perf_counter()
                staged_usage_before = get_usage_tracker().get_stats()
                try:
                    # Each session has an independent preparation step and a
                    # stateful ordered commit step.
                    self._start_memory_progress(len(pending_sessions))
                    staged_text = "\n\n".join(session.to_memory_text() for session in pending_sessions)
                    prepared = self.agent_manager.prepare_memory_sessions(
                        message=staged_text,
                        context_id=unit.context_id,
                        memory_items=staged_items,
                        timestamp=None,
                        progress_callback=self._advance_memory_progress,
                    )
                    if atomic_memfolio:
                        expected_ids = [
                            self._method_source_uid(session)
                            for session in pending_sessions
                        ]
                        prepared_ids = [
                            item.session.get("source_session_id")
                            for item in prepared
                        ]
                        if prepared_ids != expected_ids:
                            raise RuntimeError(
                                "MemFolio preparation did not return every source session in order"
                            )
                    total_memory_time += time.perf_counter() - staged_start
                    self._finish_memory_progress()
                    with progress_iter(
                        self, prepared, f"Memory commit [context {unit.context_id}]",
                        unit="session",
                    ) as progress_items:
                        for prepared_session in progress_items:
                            session_start = time.perf_counter()
                            memory_result = self.agent_manager.commit_prepared_memory(
                                [prepared_session],
                                text=prepared_session.session.get("text", ""),
                                context_id=unit.context_id,
                            )
                            if atomic_memfolio and (
                                not isinstance(memory_result, MemoryBuildResult)
                                or not memory_result.success
                            ):
                                raise RuntimeError(
                                    "MemFolio commit returned an incomplete memory result"
                                )
                            session_id = prepared_session.session.get("source_session_id")
                            session_index = prepared_session.session.get("source_session_index")
                            session_build_results.append({
                                "source_uid": session_id,
                                "session_index": session_index,
                                "build_result": memory_result.to_dict(),
                                "wall_time_seconds": time.perf_counter() - session_start,
                                "build_metrics": {"wall_time_seconds": time.perf_counter() - session_start, "usage": {}},
                            })
                            total_memory_time += time.perf_counter() - session_start
                            if use_session_markers and self._checkpoint_manager:
                                self._checkpoint_manager.mark_session_injected(session_id)
                    if session_build_results and not atomic_memfolio:
                        staged_usage = diff_usage_stats(
                            get_usage_tracker().get_stats(), staged_usage_before
                        )
                        session_build_results[0]["build_metrics"]["usage"] = staged_usage
                        if self._checkpoint_manager:
                            usage_operation_id = (
                                f"memory:{unit.context_id}:{unit.unit_id}:staged_build"
                            )
                            self._checkpoint_manager.record_usage(
                                usage_operation_id,
                                phase="memory",
                                operation="build_staged",
                                usage=staged_usage,
                                provider=getattr(getattr(self.method_config, "model", None), "provider", None),
                                model=getattr(getattr(self.method_config, "model", None), "name", None),
                            )
                            session_build_results[0]["usage_operation_id"] = usage_operation_id
                    staged_build_wall_time = time.perf_counter() - staged_start
                    sessions_to_process = []
                except Exception as exc:
                    memory_build_failed = True
                    self._log(
                        f"        [ERROR] MemFolio staged preparation failed: {truncate_error_message(exc)}",
                        level="ERROR",
                    )
                    if atomic_memfolio:
                        if isinstance(exc, LLMAPIError):
                            failures = self._drain_memory_api_failures(unit.context_id)
                            if not failures:
                                failures = [exc]
                            for failure in failures:
                                self._record_api_failure(
                                    "memory_build",
                                    failure,
                                    unit_id=unit.unit_id,
                                    context_id=unit.context_id,
                                    affected_query_ids=[
                                        query.query_id
                                        for query in unit.queries_to_evaluate
                                    ],
                                )
                        raise RuntimeError(
                            f"MemFolio memory unit {unit.unit_id} failed before snapshot commit"
                        ) from exc
                    rollback_incomplete = getattr(
                        self._checkpoint_manager,
                        "rollback_incomplete_session",
                        None,
                    )
                    if callable(rollback_incomplete):
                        rollback_incomplete()
                    if not isinstance(exc, LLMAPIError):
                        raise
                    sessions_to_process = []
                finally:
                    self._finish_memory_progress()

            with progress_iter(
                self, enumerate(sessions_to_process),
                f"Memory build [context {unit.context_id}]", total=len(sessions_to_process),
                unit="session",
            ) as progress_items:
                for idx, session in progress_items:
                    source_uid = self._method_source_uid(session)
                    session_ids.append(source_uid)
                    if restored_completed_unit:
                        self._log(
                            f"      [Resume] Session {source_uid} restored from snapshot; skipping"
                        )
                        continue
                    if (
                        self._session_level_force_resume()
                        and not self._supports_memory_snapshots()
                        and self._checkpoint_manager
                        and self._checkpoint_manager.is_session_injected(
                            source_uid,
                            persona_id=unit.context_id,
                        )
                    ):
                        self._log(
                            f"      [Resume] Session {source_uid} already injected; skipping"
                        )
                        continue
                    session_succeeded = False
                    memory_text = session.to_memory_text()

                    formatted_text = self.prompt_manager.format_memorize(
                        context=memory_text,
                        timestamp=None,
                    )

                    is_last_session = (idx == total_sessions - 1)

                    mark_session_started = getattr(
                        self._checkpoint_manager,
                        "mark_session_started",
                        None,
                    )
                    if use_session_markers and callable(mark_session_started):
                        mark_session_started(source_uid, unit.unit_id)

                    usage_tracker = get_usage_tracker()
                    usage_before = usage_tracker.get_stats()
                    session_started_at = time.perf_counter()
                    session_build_record: Dict[str, Any] = {
                        "source_uid": source_uid,
                        "session_index": idx,
                    }
                    try:
                        # Generic source semantics are available to every adapter;
                        # benchmark gold IDs and distractor labels remain private.
                        source_metadata = {
                            "source_session_id": source_uid,
                            "source_uid": source_uid,
                            "source_session_index": idx,
                            "source_event_id": session.metadata.get("event_id"),
                            "conversation_scope": session.conversation_scope,
                        }
                        memory_result = self._run_api_call(
                            self.agent_manager.send_message,
                            message=formatted_text,
                            memorizing=True,
                            context_id=unit.context_id,
                            is_last_session=is_last_session,
                            timestamp=session.timestamp,
                            memory_items=session.metadata.get("messages", []),
                            **source_metadata,
                        )

                        if atomic_memfolio and not isinstance(
                            memory_result, MemoryBuildResult
                        ):
                            raise RuntimeError(
                                f"MemFolio session {source_uid} returned no memory build result"
                            )

                        if memory_result is not None and isinstance(memory_result, MemoryBuildResult):
                            if not memory_result.success:
                                raise RuntimeError(
                                    f"Memory build returned an incomplete result for session {source_uid}: "
                                    f"{memory_result.extra.get('failures', memory_result.extraction_result)}"
                                )
                            session_succeeded = True
                            total_memory_time += memory_result.time_cost

                            for failure in memory_result.extra.get("api_failures", []):
                                self._record_api_failure(
                                    "memory_build",
                                    failure,
                                    unit_id=unit.unit_id,
                                    context_id=unit.context_id,
                                    session_id=source_uid,
                                    session_index=idx,
                                )

                            passages_count = len(memory_result.all_passages) if memory_result.all_passages else memory_result.extra.get("inserted_count", 0)
                            self._log(
                                f"  Session {source_uid} complete | "
                                f"passages={passages_count} | time={memory_result.time_cost:.2f}s"
                            )

                            session_build_record["build_result"] = memory_result.to_dict()

                    except LLMAPIError as e:
                        session_build_record["error"] = truncate_error_message(e)
                        self._log(
                            f"        [API ERROR] Session {source_uid} failed: {truncate_error_message(e)}",
                            level="ERROR"
                        )
                        memory_build_failed = True
                        memory_failures = self._drain_memory_api_failures(unit.context_id)
                        if not memory_failures:
                            memory_failures = [{}]
                        for failure in memory_failures:
                            self._record_api_failure(
                                "memory_build",
                                failure if failure else e,
                                unit_id=unit.unit_id,
                                context_id=unit.context_id,
                                session_id=source_uid,
                                session_index=idx,
                                affected_query_ids=[
                                    query.query_id for query in unit.queries_to_evaluate
                                ],
                            )
                        if atomic_memfolio:
                            raise RuntimeError(
                                f"MemFolio memory unit {unit.unit_id} failed before snapshot commit"
                            ) from e
                        rollback_incomplete = getattr(
                            self._checkpoint_manager,
                            "rollback_incomplete_session",
                            None,
                        )
                        if callable(rollback_incomplete):
                            rollback_incomplete()
                    finally:
                        session_wall_time = time.perf_counter() - session_started_at
                        session_build_record["wall_time_seconds"] = session_wall_time
                        session_build_record["build_metrics"] = {
                            "wall_time_seconds": session_wall_time,
                            "usage": (
                                {}
                                if atomic_memfolio
                                else diff_usage_stats(
                                    usage_tracker.get_stats(), usage_before
                                )
                            ),
                        }
                        if (
                            session_succeeded
                            and self._checkpoint_manager
                            and not atomic_memfolio
                        ):
                            usage_operation_id = (
                                f"memory:{unit.context_id}:{unit.unit_id}:{source_uid}:build"
                            )
                            self._checkpoint_manager.record_usage(
                                usage_operation_id,
                                phase="memory",
                                operation="build_session",
                                usage=session_build_record["build_metrics"]["usage"],
                                provider=getattr(getattr(self.method_config, "model", None), "provider", None),
                                model=getattr(getattr(self.method_config, "model", None), "name", None),
                            )
                            session_build_record["usage_operation_id"] = usage_operation_id
                        session_build_results.append(session_build_record)

                    if use_session_markers and self._checkpoint_manager and session_succeeded:
                        self._checkpoint_manager.mark_session_injected(source_uid)
                    if memory_build_failed:
                        break

            # Log summary
            total_passages = sum(
                len(r.get("build_result", {}).get("all_passages", []))
                for r in session_build_results if "build_result" in r
            )
            self._log(f"      [Summary] Total passages stored: {total_passages}")

            if restored_payload is not None:
                unit_build_metrics = copy.deepcopy(
                    restored_payload.get("memory_build_metrics") or {
                        "wall_time_seconds": total_memory_time,
                        "usage": {},
                    }
                )
            else:
                unit_usage = (
                    diff_usage_stats(
                        get_usage_tracker().get_stats(),
                        unit_usage_before,
                    )
                    if atomic_memfolio
                    else merge_usage_stats(*[
                        record.get("build_metrics", {}).get("usage", {})
                        for record in session_build_results
                    ])
                )
                unit_build_metrics = {
                    "wall_time_seconds": staged_build_wall_time if staged_build_wall_time is not None else sum(
                        float(record.get("wall_time_seconds", 0.0) or 0.0)
                        for record in session_build_results
                    ),
                    "usage": unit_usage,
                }
            if atomic_memfolio:
                unit_build_metrics["candidate_gate_telemetry"] = (
                    self._candidate_gate_metrics_for_unit(
                        session_build_results,
                        unit_build_metrics.get("candidate_gate_telemetry"),
                    )
                )
                state_assignment = self._state_assignment_metrics_for_unit(
                    session_build_results,
                    unit_build_metrics.get("state_assignment"),
                )
                unit_build_metrics["state_assignment"] = state_assignment
                unit_build_metrics["classifier_payload_size_telemetry"] = copy.deepcopy(
                    state_assignment.get(
                        "classifier_payload_size_telemetry",
                        empty_classifier_payload_size_telemetry(),
                    )
                )
                # Keep decision samples only in the unit aggregate so the
                # checkpoint and snapshot carry at most one bounded sample.
                # Joint bins and sparse cells likewise live only in the complete
                # unit aggregate, not redundantly in every source-session record.
                for session_record in session_build_results:
                    build_result = session_record.get("build_result", {})
                    session_gate = (
                        build_result.get("candidate_gate_telemetry")
                        if isinstance(build_result, dict) else None
                    )
                    if isinstance(session_gate, dict):
                        session_gate["samples"] = []
                        session_gate["feature_cells"] = []
                        session_gate["joint_histograms"] = {
                            name: {decision_class: {} for decision_class in (
                                "direct_new", "obvious_different_dimension_new",
                                "other_classified_new", "reconciliation",
                            )}
                            for name in ("slot_x_full", "slot_x_margin", "slot_x_jaccard")
                        }

            # Store all session build results
            if restored_build_log is not None:
                memory_build_log = restored_build_log
                memory_build_log["memory_size"] = copy.deepcopy(
                    restored_payload.get("memory_size")
                    or restored_build_log.get("memory_size")
                )
                memory_build_log["memory_snapshot"] = str(
                    self._memory_snapshot_path(unit)
                )
                memory_build_log["restored_from_snapshot"] = True
                # Recomputed MemFolio aggregates supersede stale checkpoint
                # values when committed per-session records are available.
                memory_build_log["build_metrics"] = unit_build_metrics
                memory_build_log.setdefault("session_builds", session_build_results)
                memory_build_log.setdefault(
                    "usage_ledger_operations",
                    copy.deepcopy(restored_payload.get("usage_ledger_operations") or []),
                )
            else:
                memory_build_log = {
                    "unit_id": unit.unit_id,
                    "context_id": unit.context_id,
                    "session_ids": session_ids,
                    "mixed_source_integrity": {
                        **source_integrity,
                        "source_records_ingested_count": len(session_build_results),
                    },
                    "session_count": total_sessions,
                    "total_time": total_memory_time,
                    "total_passages": total_passages,
                    "session_builds": session_build_results,
                    "build_metrics": unit_build_metrics,
                    "usage_ledger_operations": (
                        []
                        if atomic_memfolio
                        else [
                            record["usage_operation_id"]
                            for record in session_build_results
                            if record.get("usage_operation_id")
                        ] or copy.deepcopy(
                            restored_payload.get("usage_ledger_operations") or []
                            if restored_payload is not None else []
                        )
                    ),
                    "feature_configuration": copy.deepcopy(
                        restored_payload.get("feature_configuration")
                        if restored_payload is not None
                        else self._method_feature_configuration()
                    ),
                    "restored_from_snapshot": restored_payload is not None,
                }
                if restored_payload is not None:
                    memory_build_log["memory_size"] = copy.deepcopy(
                        restored_payload.get("memory_size")
                    )
                    memory_build_log["memory_snapshot"] = str(
                        self._memory_snapshot_path(unit)
                    )
            if not atomic_memfolio:
                self._memory_build_logs.append(memory_build_log)
        self._log(
            f"  Memory build complete | passages={total_passages if not self.dry_run else 0} | "
            f"time={total_memory_time:.2f}s"
        )

        if memory_build_failed:
            self._log(
                "    [API ERROR] Skipping this unit's queries because memory construction "
                "did not complete; no metric results will be recorded.",
                level="ERROR",
            )
            return results

        # Snapshot boundaries are part of the staged MemFolio execution, but their
        # disk I/O is intentionally excluded from method construction/query time.
        snapshot_path = (
            self._memory_snapshot_path(unit)
            if restored_completed_unit
            and getattr(self, "_checkpoint_manager", None) is not None
            else self._save_and_restore_unit_memory(
                unit,
                memory_build_time=total_memory_time,
                memory_build_metrics=memory_build_log.get("build_metrics", {}),
                memory_build_telemetry=(
                    memory_build_log if atomic_memfolio else None
                ),
            )
        )
        if atomic_memfolio and not self.dry_run and snapshot_path is None:
            raise RuntimeError(
                f"MemFolio unit {unit.unit_id} completed without a durable snapshot commit"
            )
        if snapshot_path is not None:
            memory_build_log["memory_snapshot"] = str(snapshot_path)
        if atomic_memfolio:
            self._memory_build_logs.append(memory_build_log)
        if self._checkpoint_manager and self._memory_build_logs:
            self._checkpoint_manager.record_memory_build(
                self._memory_build_logs[-1]
            )

        if getattr(self, "execution_stage", "all") == "memory":
            self._log("  Query evaluation skipped (memory stage only)")
            return results

        return self._evaluate_unit_queries(unit, total_memory_time)

    def _evaluate_unit_queries(
        self,
        unit: EvaluationUnit,
        total_memory_time: float,
    ) -> List[MetricResult]:
        """Retrieve, answer, and score one unit from its active memory state."""
        results: List[MetricResult] = []
        checkpoint_manager = getattr(self, "_checkpoint_manager", None)

        total_query_time = 0.0
        self._log("  Query evaluation started")

        query_count = int(
            getattr(unit, "metadata", {}).get(
                "_query_stage_original_query_count",
                len(unit.queries_to_evaluate),
            )
        )
        memory_time_per_query = total_memory_time / query_count if query_count > 0 else 0.0

        pending_query_count = sum(
            1
            for query in unit.queries_to_evaluate
            if not (
                checkpoint_manager
                and checkpoint_manager.is_query_completed(
                    query.query_id,
                    persona_id=unit.context_id,
                )
            )
            and not self._is_deferred_judge_query(query.query_id, unit.context_id)
        )
        if not pending_query_count:
            self._log("  Query evaluation complete | no pending questions")
            return results

        self._start_query_progress()

        if pending_query_count and self._supports_batch_queries():
            batch_client = self._get_batch_client()
            combined_stage = scoped_batch_stage("query-final", unit.context_id, getattr(self, "batch_mode", "combined"))
            legacy_stage = f"query-unit-{unit.unit_id}"
            uses_query_compiler = bool(
                getattr(self, "agent_manager", None)
                and getattr(self.agent_manager, "uses_query_compiler", lambda: False)()
            )
            if (
                not uses_query_compiler
                and not batch_client.has_stage(combined_stage)
                and batch_client.has_stage(legacy_stage)
            ):
                query_results = self._evaluate_batch_queries(unit, memory_time_per_query)
            else:
                prepared_count = self._prepare_combined_batch_queries(
                    unit,
                    memory_time_per_query,
                )
                query_results = []
                self._log(
                    f"    [Batch] Prepared {prepared_count:,} request(s) for "
                    f"combined stage '{combined_stage}'."
                )
            for result in query_results:
                results.append(result)
                total_query_time += result.query_time
                if self._checkpoint_manager:
                    self._checkpoint_manager.mark_query_completed(
                        result.query_id,
                        result.to_dict(),
                        persona_id=unit.context_id,
                    )
        else:
            if getattr(self, "query_batch_enabled", self.batch_api) and not self.dry_run and not self._batch_fallback_logged:
                self._log(
                    "Batch API is unavailable for this adapter; "
                    "using real-time query execution.",
                    level="WARNING",
                )
                self._batch_fallback_logged = True

            pending_queries = []
            for query in unit.queries_to_evaluate:
                if (
                    self._checkpoint_manager
                    and self._checkpoint_manager.is_query_completed(
                        query.query_id,
                        persona_id=unit.context_id,
                    )
                ):
                    self._log(f"    [Skip] {query.query_id} (completed)")
                    continue
                if self._is_deferred_judge_query(query.query_id, unit.context_id):
                    self._log(f"    [Skip] {query.query_id} (awaiting saved Vertex judge result)")
                    continue
                pending_queries.append(query)

            for query, result in self._evaluate_realtime_queries(
                pending_queries,
                context_id=unit.context_id,
                memory_time_per_query=memory_time_per_query,
                unit_id=unit.unit_id,
                commit_completed_queries=self._is_memfolio_method(),
            ):
                if result is None:
                    continue
                results.append(result)
                total_query_time += result.query_time

                if self._checkpoint_manager and not self._is_memfolio_method():
                    self._checkpoint_manager.mark_query_completed(
                        query.query_id,
                        result.to_dict(),
                        persona_id=unit.context_id,
                    )

        self._log(f"  Query evaluation complete | time={total_query_time:.2f}s")

        return results

    def _evaluate_realtime_queries(
        self,
        queries: List[MedQuery],
        *,
        context_id: int,
        memory_time_per_query: float,
        unit_id: int,
        commit_completed_queries: bool = False,
    ) -> List[tuple[MedQuery, Optional[MetricResult]]]:
        """Run independent answer-and-score pairs with bounded concurrency."""
        def evaluate_one(query: MedQuery) -> tuple[MedQuery, Optional[MetricResult]]:
            try:
                if self._supports_staged_queries():
                    result = self._evaluate_query_staged(
                        query,
                        context_id,
                        memory_time_per_query=memory_time_per_query,
                        unit_id=unit_id,
                    )
                else:
                    result = self._evaluate_query(
                        query,
                        context_id,
                        memory_time_per_query=memory_time_per_query,
                        unit_id=unit_id,
                    )
                return query, result
            finally:
                self._advance_query_progress(
                    query.query_id,
                    context_id=context_id,
                )

        query_workers = self._query_worker_count()
        if len(queries) < 2 or query_workers == 1:
            completed = []
            for query in queries:
                pair = evaluate_one(query)
                completed.append(pair)
                if (
                    commit_completed_queries
                    and pair[1] is not None
                    and self._checkpoint_manager
                ):
                    self._checkpoint_manager.mark_query_completed(
                        pair[1].query_id,
                        pair[1].to_dict(),
                        persona_id=context_id,
                    )
            return completed

        worker_count = min(query_workers, len(queries))
        self._log(f"    [Workers] Running {len(queries):,} real-time queries with {worker_count} workers.")
        completed_by_query = {}
        first_error = None
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(evaluate_one, query): query for query in queries
            }
            for future in as_completed(futures):
                query = futures[future]
                try:
                    pair = future.result()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
                    continue
                completed_by_query[query.query_id] = pair
                if (
                    commit_completed_queries
                    and pair[1] is not None
                    and self._checkpoint_manager
                ):
                    self._checkpoint_manager.mark_query_completed(
                        pair[1].query_id,
                        pair[1].to_dict(),
                        persona_id=context_id,
                    )
        if first_error is not None:
            raise first_error
        # Futures finish nondeterministically; consumers receive dataset order.
        return [completed_by_query[query.query_id] for query in queries]

    def _supports_batch_queries(self) -> bool:
        return bool(
            getattr(self, "query_batch_enabled", self.batch_api)
            and self.agent_manager
            and self.agent_manager.supports_batch_queries()
        )

    def _get_batch_client(self) -> VertexBatchClient:
        if self._batch_client is None:
            if self.agent_manager is None:
                raise VertexBatchError("Agent manager is not initialized for batch execution.")
            llm_client = self.agent_manager.get_batch_llm_client()
            if llm_client is None:
                raise VertexBatchError("This method does not expose a managed batch client.")
            self._batch_client = create_batch_client(
                llm_client,
                gcs_uri=self.batch_gcs_uri,
                manifest_path=self._batch_manifest_path("medmemorybench_batch_manifest", llm_client.model),
                wait=self.batch_wait,
                config_hash=self._batch_manifest_config_hash(),
                progress_callback=self._log,
                vertex_batch_class=VertexBatchClient,
            )
        return self._batch_client

    def _query_batch_request_identity(
        self,
        phase: str,
        context_id: Any,
        unit_id: Any,
        query_id: Any,
        *,
        batch_client: Any = None,
        stage: Optional[str] = None,
    ) -> tuple[str, Optional[BatchChatRequest]]:
        """Return a persona-scoped batch ID and safely reuse a legacy request.

        Earlier manifests omitted context from answer/compiler request IDs. Keep
        those requests resumable when their metadata identifies this query. If
        an old request omitted context and the same unit/query pair exists in
        multiple personas, its owner is ambiguous; fail without submitting a
        second provider job.
        """
        method_name = getattr(self.method_config, "method_name", "medmemorybench")
        request_id = make_request_id(
            phase, f"{method_name}:{context_id}:{unit_id}:{query_id}"
        )
        if batch_client is None or stage is None:
            return request_id, None

        get_saved_request = getattr(batch_client, "get_saved_request", None)
        if not callable(get_saved_request):
            return request_id, None
        legacy_id = make_request_id(
            phase, f"{method_name}:{unit_id}:{query_id}"
        )
        # Lightweight/legacy adapters expose only direct request lookup. Keep
        # their historical identity; real manifest clients expose the stage
        # request index and use the persona-scoped identity below.
        if not callable(getattr(batch_client, "get_saved_requests", None)):
            saved = get_saved_request(stage, legacy_id)
            return (str(saved.request_id), saved) if saved is not None else (legacy_id, None)
        saved = get_saved_request(stage, request_id)
        if saved is not None:
            return str(saved.request_id), saved

        if legacy_id == request_id:
            return request_id, None
        saved = get_saved_request(stage, legacy_id)
        if saved is None:
            return request_id, None

        metadata = getattr(saved, "metadata", {})
        metadata = metadata if isinstance(metadata, dict) else {}
        if str(metadata.get("query_id", "")) != str(query_id) or str(
            metadata.get("unit_id", "")
        ) != str(unit_id):
            raise VertexBatchError(
                f"Legacy batch request {legacy_id!r} does not identify query "
                f"{query_id!r} in unit {unit_id!r}; preserve and reconcile its manifest."
            )
        saved_context = metadata.get("context_id", metadata.get("persona_id"))
        if saved_context is not None and str(saved_context) != str(context_id):
            return request_id, None
        if saved_context is None:
            evaluation_units = getattr(self, "_evaluation_units", None) or []
            contexts = {
                str(unit.context_id)
                for unit in evaluation_units
                if str(unit.unit_id) == str(unit_id)
                and any(str(query.query_id) == str(query_id) for query in unit.queries_to_evaluate)
            }
            if len(contexts) > 1:
                raise VertexBatchError(
                    f"Legacy batch request {legacy_id!r} has no persona metadata and "
                    "matches multiple personas. Its provider job was not resubmitted."
                )
        return str(saved.request_id), saved

    def _query_unit_batch_stage(
        self, batch_client: Any, context_id: Any, unit_id: Any,
        query_ids: List[Any],
    ) -> str:
        """Namespace independent per-unit batches by persona, with old-stage reuse."""
        stage = f"query-unit-{context_id}-{unit_id}"
        legacy_stage = f"query-unit-{unit_id}"
        get_saved_requests = getattr(batch_client, "get_saved_requests", None)
        if not callable(get_saved_requests):
            return legacy_stage
        saved_requests = get_saved_requests(legacy_stage)
        method_name = getattr(self.method_config, "method_name", "medmemorybench")
        legacy_ids = {
            make_request_id("query", f"{method_name}:{unit_id}:{query_id}")
            for query_id in query_ids
        }
        matching = [
            request for request in saved_requests
            if str(getattr(request, "request_id", "")) in legacy_ids
        ]
        for request in matching:
            metadata = getattr(request, "metadata", {})
            metadata = metadata if isinstance(metadata, dict) else {}
            saved_context = metadata.get("context_id", metadata.get("persona_id"))
            if saved_context is None or str(saved_context) == str(context_id):
                return legacy_stage
        return stage

    def _get_judge_batch_client(self, judge_client) -> VertexBatchClient:
        """Create an independent manifest because judge and agent models may differ."""
        if self._judge_batch_client is None:
            self._judge_batch_client = create_batch_client(
                judge_client,
                gcs_uri=self.batch_gcs_uri,
                manifest_path=scoped_manifest_path(
                    self.output_dir / "batch",
                    "medmemorybench_judge_batch_manifest",
                    model=judge_client.model,
                    config_hash=self._judge_batch_config_hash(),
                ),
                wait=self.batch_wait,
                config_hash=self._judge_batch_config_hash(),
                progress_callback=self._log,
                vertex_batch_class=VertexBatchClient,
            )
        return self._judge_batch_client

    def _evaluate_batch_queries(
        self,
        unit: EvaluationUnit,
        memory_time_per_query: float,
    ) -> List[MetricResult]:
        """Prepare local retrieval for a unit, then batch its final generations."""
        prepared_by_id: Dict[str, tuple[Any, BatchChatRequest, Optional[Dict[str, Any]]]] = {}
        requests: List[BatchChatRequest] = []
        results: List[MetricResult] = []
        batch_client = self._get_batch_client()
        stage = self._query_unit_batch_stage(
            batch_client, unit.context_id, unit.unit_id,
            [query.query_id for query in unit.queries_to_evaluate],
        )
        checkpoint_manager = getattr(self, "_checkpoint_manager", None)

        for query in unit.queries_to_evaluate:
            if (
                checkpoint_manager
                and checkpoint_manager.is_query_completed(
                    query.query_id,
                    persona_id=unit.context_id,
                )
            ):
                self._log(f"    [Skip] {query.query_id} (completed)")
                continue
            try:
                deferred_query = self._is_deferred_judge_query(query.query_id, unit.context_id)
            except TypeError:
                # Compatibility with lightweight adapters written against the
                # original single-argument helper.
                deferred_query = self._is_deferred_judge_query(query.query_id)
            if deferred_query:
                self._log(f"    [Skip] {query.query_id} (awaiting saved Vertex judge result)")
                continue
            request_id, saved_request = self._query_batch_request_identity(
                "query", unit.context_id, unit.unit_id, query.query_id,
                batch_client=batch_client, stage=stage,
            )
            prepared = restore_prepared_query(saved_request) if saved_request else None
            state_key = f"{unit.context_id}:{unit.unit_id}:{query.query_id}"
            persisted_state = (
                checkpoint_manager.get_query_states().get(state_key)
                if checkpoint_manager is not None else None
            )
            persisted_payload = (
                persisted_state.get("payload", {})
                if isinstance(persisted_state, dict) else {}
            )
            if prepared is None and isinstance(persisted_state, dict) and persisted_state.get("state") == "QUERY_PREPARED":
                prepared = persisted_payload.get("prepared_query")
            legacy_prepared = None
            batch_request_time = (
                persisted_payload.get("batch_request_time")
                if isinstance(persisted_payload.get("batch_request_time"), str)
                else None
            )
            if prepared is None:
                # Reuse a persisted display timestamp for legacy manifests that
                # predate prepared-query snapshots. New manifests do not rerun
                # retrieval at all when collecting a completed stage.
                batch_request_time = (
                    saved_request.metadata.get("batch_request_time")
                    if saved_request is not None
                    else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                )
                formatted_question = self._format_query_prompt(
                    question=query.question,
                    query_type=query.query_type,
                )
                try:
                    with get_usage_tracker().capture() as captured_preparation:
                        prepared = self._run_progress_call(
                            "Retrieval",
                            self.agent_manager.prepare_batch_query,
                            formatted_question,
                            query_id=query.query_id,
                            context_id=unit.context_id,
                            batch_request_time=batch_request_time,
                            **self._answer_query_kwargs(query),
                        )
                    preparation_usage = self._captured_usage(
                        captured_preparation,
                        "query",
                        "query.retrieval_preparation",
                    )
                    prepared_snapshot = snapshot_prepared_query(prepared)
                    if checkpoint_manager is not None:
                        checkpoint_manager.record_query_state(
                            state_key,
                            "QUERY_PREPARED",
                            {
                                "context_id": unit.context_id,
                                "unit_id": unit.unit_id,
                                "query_id": query.query_id,
                                "formatted_question": formatted_question,
                                "batch_request_time": batch_request_time,
                                "prepared_query": prepared_snapshot,
                                "preparation_usage": preparation_usage,
                            },
                        )
                    self._record_query_usage(
                        state_key,
                        {"query_preparation": preparation_usage},
                    )
                    if saved_request is not None:
                        # Preserve pre-snapshot manifest behavior for this
                        # short per-unit stage only.
                        legacy_prepared = prepared
                except LLMAPIError as e:
                    self._log(
                        f"    [API ERROR] {query.query_id}: query preparation failed; "
                        f"recording an unscored result. Error: {truncate_error_message(e)}",
                        level="ERROR",
                    )
                    self._record_api_failure(
                        "query_preparation",
                        e,
                        query_id=query.query_id,
                        query_type=query.query_type,
                        context_id=unit.context_id,
                        unit_id=unit.unit_id,
                    )
                    results.append(self._make_query_failure_result(
                        query,
                        stage="query_preparation",
                        error=e,
                        memory_construction_time=memory_time_per_query,
                    ))
                    self._advance_query_progress(
                        query.query_id,
                        context_id=unit.context_id,
                    )
                    continue
            elif isinstance(persisted_payload.get("preparation_usage"), dict):
                self._record_query_usage(
                    state_key,
                    {"query_preparation": persisted_payload["preparation_usage"]},
                )
            if saved_request is not None and restore_prepared_query(saved_request) is None:
                legacy_prepared = prepared

            if saved_request is not None:
                # Reuse the exact staged request. This protects a resume from
                # both timestamp changes and non-deterministic retrieval.
                request = saved_request
            else:
                snapshot = snapshot_prepared_query(prepared)
                request = BatchChatRequest(
                    request_id=request_id,
                    messages=snapshot["messages"],
                    temperature=self.method_config.model.temperature,
                    max_tokens=(
                        self.method_config.model.max_completion_tokens
                        or self.method_config.model.max_tokens
                    ),
                    phase="query",
                    metadata={
                        "query_id": query.query_id,
                        "unit_id": unit.unit_id,
                        "batch_request_time": batch_request_time,
                        PREPARED_QUERY_METADATA_KEY: snapshot,
                    },
                )
            requests.append(request)
            prepared_by_id[request_id] = (query, request, legacy_prepared)

        if not requests:
            return results

        self._log(
            f"    [Batch] Stage '{stage}': local preparation complete; "
            f"submitting {len(requests):,} final-answer request(s)."
        )
        get_saved_requests = getattr(batch_client, "get_saved_requests", None)
        saved_requests = get_saved_requests(stage) if callable(get_saved_requests) else []
        submitted_requests = saved_requests or requests
        tracker = get_usage_tracker()
        tracker.set_phase("query")
        with tracker.scope("query.answer_batch"):
            responses = run_batch_stage(self, batch_client, stage, submitted_requests, desc="Reader (batch)")
        for request_id, (query, request, legacy_prepared) in prepared_by_id.items():
            batch_response = responses.get(request_id)
            if batch_response is None or batch_response.status:
                error = batch_response.status if batch_response else "No output row returned"
                self._record_batch_api_failure(
                    query,
                    f"Batch request failed: {truncate_error_message(error)}",
                    failure_duration_seconds=(
                        getattr(batch_response, "duration_seconds", 0.0)
                        if batch_response is not None else 0.0
                    ),
                    context_id=unit.context_id,
                    unit_id=unit.unit_id,
                    dedupe_id=(
                        None
                        if getattr(
                            batch_response,
                            "per_request_latency_available",
                            False,
                        )
                        else self._batch_failure_dedupe_id(
                            batch_client, stage, request_id
                        )
                    ),
                )
                results.append(self._make_query_failure_result(
                    query,
                    stage="answer_batch",
                    error=error,
                    memory_construction_time=memory_time_per_query,
                    execution_usage={
                        "answer": self._batch_response_usage(
                            batch_response, transport="batch"
                        )
                    },
                ))
                self._advance_query_progress(
                    query.query_id,
                    context_id=unit.context_id,
                )
                continue
            self._record_query_usage(
                f"{unit.context_id}:{unit.unit_id}:{query.query_id}",
                {"answer": self._batch_response_usage(batch_response, transport="batch")},
            )
            prepared = restore_prepared_query(request) or legacy_prepared
            if prepared is None:
                raise VertexBatchError("Batch request is missing its prepared-query snapshot.")
            response = None
            try:
                response = self._run_api_call(
                    self.agent_manager.finalize_batch_query,
                    prepared,
                    batch_response.content,
                    input_tokens=batch_response.input_tokens,
                    output_tokens=batch_response.output_tokens,
                )
                result = self._run_api_call(
                    self._score_agent_response,
                    query,
                    response,
                    context_id=unit.context_id,
                    unit_id=unit.unit_id,
                    memory_construction_time=memory_time_per_query,
                    artifact_references=self._query_artifact_references(
                        context_id=unit.context_id,
                        unit_id=unit.unit_id,
                        answer_request_id=request_id,
                        answer_batch_client=batch_client,
                        answer_messages=prepared.get("messages"),
                    ),
                    execution_usage={
                        "answer": self._batch_response_usage(
                            batch_response, transport="batch"
                        ),
                    },
                    judge_state_callback=(
                        lambda completed: self._persist_judge_result_state(
                            completed,
                            context_id=unit.context_id,
                            unit_id=unit.unit_id,
                        )
                    ),
                )
            except LLMAPIError as e:
                self._log(
                    f"    [API ERROR] {query.query_id}: judge API call failed; "
                    f"recording an unscored result. Error: {truncate_error_message(e)}",
                    level="ERROR",
                )
                self._record_api_failure(
                    "judge",
                    e,
                    query_id=query.query_id,
                    query_type=query.query_type,
                    context_id=unit.context_id,
                    unit_id=unit.unit_id,
                )
                results.append(self._make_query_failure_result(
                    query,
                    stage="judge",
                    error=e,
                    memory_construction_time=memory_time_per_query,
                    response=response,
                    execution_usage={
                        "answer": self._batch_response_usage(
                            batch_response, transport="batch"
                        )
                    },
                ))
                self._advance_query_progress(
                    query.query_id,
                    context_id=unit.context_id,
                )
                continue
            # This bar tracks final-answer completion, not asynchronous judge
            # completion. A deferred judge already has its answer and belongs
            # to the subsequent judge stage.
            self._advance_query_progress(
                query.query_id,
                context_id=unit.context_id,
            )
            if result is not None:
                results.append(result)
        return results

    def _prepare_combined_batch_queries(
        self,
        unit: EvaluationUnit,
        memory_time_per_query: float,
    ) -> int:
        """Freeze this unit's prompts while its current memory snapshot is active."""
        stage = scoped_batch_stage("query-final", unit.context_id, getattr(self, "batch_mode", "combined"))
        batch_client = self._get_batch_client()
        checkpoint_manager = getattr(self, "_checkpoint_manager", None)
        prepared_count = 0

        # Query-compiler plans are a dependency of local retrieval, so final
        # prompts cannot be frozen until the shared query-plan stage completes.
        if self.agent_manager and getattr(self.agent_manager, "uses_query_compiler", lambda: False)():
            memfolio_snapshot = self._export_memfolio_for_transfer(
                self.agent_manager, unit.context_id,
            )
            plan_cache = self._load_query_compiler_plan_cache()
            for query in unit.queries_to_evaluate:
                if (
                    self._checkpoint_manager
                    and self._checkpoint_manager.is_query_completed(
                        query.query_id, persona_id=unit.context_id
                    )
                ):
                    self._log(f"    [Skip] {query.query_id} (completed)")
                    continue
                if self._is_deferred_judge_query(query.query_id, unit.context_id):
                    self._log(f"    [Skip] {query.query_id} (awaiting saved Vertex judge result)")
                    continue
                final_id, saved_final = self._query_batch_request_identity(
                    "query", unit.context_id, unit.unit_id, query.query_id,
                    batch_client=batch_client, stage=stage,
                )
                restored_final = restore_prepared_query(saved_final) if saved_final else None
                if restored_final is not None:
                    self._pending_batch_queries.append({
                        "request": saved_final, "query": query,
                        "persona_id": unit.context_id, "unit_id": unit.unit_id,
                        "memory_time_per_query": memory_time_per_query,
                        "compiler_usage": {"transport": "resume", "call_count": 0, "cache_hit": False},
                    })
                    prepared_count += 1
                    continue
                formatted_question = self._format_query_prompt(query.question, query.query_type)
                prepare_gate = getattr(
                    self.agent_manager, "prepare_query_compiler_gate", None,
                )
                if callable(prepare_gate):
                    gate = prepare_gate(
                        formatted_question, context_id=unit.context_id,
                        **self._answer_query_kwargs(query),
                    )
                else:
                    # Older MemFolio managers exposed the compiler request
                    # directly. Preserve that legacy batch contract instead of
                    # requiring the newer local retrieval gate API.
                    gate = {
                        "compiler": self.agent_manager.prepare_query_compiler(
                            formatted_question,
                        ),
                        "prepared": None,
                        "telemetry": {
                            "evaluated": False,
                            "compilation_triggered": True,
                            "trigger_reason": "legacy_no_gate",
                        },
                    }
                compiler = gate["compiler"]
                self._compiler_gate_evaluated = getattr(
                    self, "_compiler_gate_evaluated", 0,
                ) + int(gate["telemetry"].get("evaluated", False))
                self._compiler_gate_triggered = getattr(
                    self, "_compiler_gate_triggered", 0,
                ) + int(
                    gate["telemetry"].get("compilation_triggered", False)
                    and gate["telemetry"].get("evaluated", False)
                )
                reference_time = None
                fingerprint = self._query_compiler_cache_fingerprint(query.question, reference_time)
                cached = plan_cache.get(fingerprint) or self._legacy_query_compiler_cache_entry(
                    plan_cache, query.question, reference_time,
                )
                if compiler is not None:
                    self._compiler_cache_hits += int(cached is not None)
                    self._compiler_cache_misses += int(cached is None)
                plan_request = None
                if compiler is not None:
                    plan_request_id, saved_plan = self._query_batch_request_identity(
                        "query-plan", unit.context_id, unit.unit_id, query.query_id,
                        batch_client=batch_client, stage=scoped_batch_stage("query-plan", unit.context_id, getattr(self, "batch_mode", "combined")),
                    )
                    plan_request = saved_plan or BatchChatRequest(
                        request_id=plan_request_id,
                        messages=compiler["messages"], temperature=compiler["temperature"],
                        max_tokens=compiler["max_tokens"], response_format=compiler.get("response_format"),
                        phase="query-plan",
                        metadata={"query_id": query.query_id, "unit_id": unit.unit_id, "context_id": unit.context_id},
                    )
                self._pending_query_plan_requests.append({
                    "request": plan_request,
                    "query": query,
                    "question": formatted_question,
                    "raw_question": query.question,
                    "persona_id": unit.context_id,
                    "unit_id": unit.unit_id,
                    "memory_state": memfolio_snapshot,
                    "memory_time_per_query": memory_time_per_query,
                    "reference_time": reference_time,
                    "compiler_fingerprint": fingerprint,
                    "cached_plan": cached,
                    "gate_prepared": gate["prepared"],
                    "gate_telemetry": gate["telemetry"],
                })
                prepared_count += 1
            return prepared_count

        query_items = []
        for query in unit.queries_to_evaluate:
            if (
                checkpoint_manager
                and checkpoint_manager.is_query_completed(
                    query.query_id, persona_id=unit.context_id
                )
            ):
                self._log(f"    [Skip] {query.query_id} (completed)")
                continue
            if self._is_deferred_judge_query(query.query_id, unit.context_id):
                self._log(
                    f"    [Skip] {query.query_id} "
                    "(awaiting saved Vertex judge result)"
                )
                continue
            request_id, saved_request = self._query_batch_request_identity(
                "query", unit.context_id, unit.unit_id, query.query_id,
                batch_client=batch_client, stage=stage,
            )
            batch_request_time = (
                saved_request.metadata.get("batch_request_time")
                if saved_request is not None
                else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
            prepared = restore_prepared_query(saved_request) if saved_request else None
            query_items.append((query, request_id, saved_request, batch_request_time, prepared))

        def prepare_item(item):
            query, _, _, batch_request_time, prepared = item
            if prepared is not None:
                return prepared, None
            formatted_question = self._format_query_prompt(
                question=query.question,
                query_type=query.query_type,
            )
            try:
                return self._run_progress_call(
                    "Retrieval",
                    self.agent_manager.prepare_batch_query,
                    formatted_question,
                    query_id=query.query_id,
                    context_id=unit.context_id,
                    batch_request_time=batch_request_time,
                    **self._answer_query_kwargs(query),
                ), None
            except LLMAPIError as exc:
                return None, exc

        worker_count = self._query_worker_count()
        if worker_count > 1 and len(query_items) > 1:
            with ThreadPoolExecutor(max_workers=min(worker_count, len(query_items))) as executor:
                prepared_items = list(executor.map(prepare_item, query_items))
        else:
            prepared_items = [prepare_item(item) for item in query_items]

        for item, (prepared, preparation_error) in zip(query_items, prepared_items):
            query, request_id, saved_request, batch_request_time, _ = item
            if preparation_error is not None:
                self._log(
                    f"    [API ERROR] {query.query_id}: query preparation failed; "
                    f"recording an unscored result. Error: {preparation_error}",
                    level="ERROR",
                )
                self._record_api_failure(
                    "query_preparation",
                    preparation_error,
                    query_id=query.query_id,
                    query_type=query.query_type,
                    context_id=unit.context_id,
                    unit_id=unit.unit_id,
                )
                self._pending_batch_queries.append({
                    "request": None,
                    "query": query,
                    "persona_id": unit.context_id,
                    "unit_id": unit.unit_id,
                    "memory_time_per_query": memory_time_per_query,
                    "terminal_failure": {
                        "stage": "query_preparation",
                        "error": str(preparation_error),
                    },
                })
                self._advance_query_progress(
                    query.query_id,
                    context_id=unit.context_id,
                )
                continue

            if saved_request is not None:
                request = saved_request
            else:
                snapshot = snapshot_prepared_query(prepared)
                request = BatchChatRequest(
                    request_id=request_id,
                    messages=snapshot["messages"],
                    temperature=self.method_config.model.temperature,
                    max_tokens=(
                        self.method_config.model.max_completion_tokens
                        or self.method_config.model.max_tokens
                    ),
                    phase="query",
                    metadata={
                        "query_id": query.query_id,
                        "unit_id": unit.unit_id,
                        "context_id": unit.context_id,
                        "memory_time_per_query": memory_time_per_query,
                        "batch_request_time": batch_request_time,
                        PREPARED_QUERY_METADATA_KEY: snapshot,
                    },
                )
            self._pending_batch_queries.append({
                "request": request,
                "query": query,
                # Only legacy manifests that predate snapshots retain this
                # temporary finalization state.
                **({"legacy_prepared": prepared} if saved_request is not None and restore_prepared_query(request) is None else {}),
                "persona_id": unit.context_id,
                "unit_id": unit.unit_id,
                "memory_time_per_query": request.metadata.get(
                    "memory_time_per_query",
                    memory_time_per_query,
                ),
            })
            prepared_count += 1

        return prepared_count

    def _complete_combined_batch_queries(self, persona_id=None) -> List[Dict[str, Any]]:
        """Submit all frozen final-answer prompts in one provider batch job."""
        if any(persona_id is None or item["persona_id"] == persona_id
               for item in getattr(self, "_pending_query_plan_requests", [])):
            batch_client = self._get_batch_client()
            pending_plans = [item for item in self._pending_query_plan_requests if persona_id is None or item["persona_id"] == persona_id]
            self._pending_query_plan_requests = [
                item for item in self._pending_query_plan_requests
                if persona_id is not None and item["persona_id"] != persona_id
            ]
            plan_stage = scoped_batch_stage("query-plan", persona_id, getattr(self, "batch_mode", "combined"))
            misses = [item for item in pending_plans if item["cached_plan"] is None and item.get("request") is not None]
            saved_requests = batch_client.get_saved_requests(plan_stage) if misses else []
            expected_ids = {item["request"].request_id for item in misses}
            if saved_requests:
                saved_ids = {request.request_id for request in saved_requests}
                if not expected_ids.issubset(saved_ids):
                    raise VertexBatchError(
                        "Saved query-compiler batch does not cover every pending "
                        "request. Its manifest was preserved and no replacement job was submitted."
                    )
                # Collect the exact submitted stage, including requests whose
                # compiler outputs have already been cached locally. The batch
                # client uses that full request identity to reuse its job.
                requests = saved_requests
            else:
                requests = [item["request"] for item in misses]
            self._log(f"[Vertex] Stage 'query-plan': dispatching {len(requests):,} combined compiler request(s).")
            tracker = get_usage_tracker()
            tracker.set_phase("query")
            with tracker.scope("query.compiler_batch"):
                responses = run_batch_stage(self, batch_client, plan_stage, requests, desc="Query compiler (batch)") if requests else {}
            self._compiler_calls_this_run += len(requests)
            # A persona can own several evaluation units, each with a distinct
            # cumulative memory snapshot. Context ID alone therefore cannot
            # identify a stage-two retrieval worker.
            managers: Dict[tuple[Any, Any], AgentManager] = {}
            try:
                with progress_iter(
                    self, pending_plans, "Compiler results / retrieval",
                ) as progress_items:
                    for item in progress_items:
                        cached = item["cached_plan"]
                        batch_response = responses.get(item["request"].request_id) if item.get("request") is not None else None
                        content = cached["raw_model_output"] if cached is not None else (
                            batch_response.content if batch_response is not None and not batch_response.status else ""
                        )
                        context_id = item["persona_id"]
                        manager_key = (item["unit_id"], context_id)
                        manager = managers.get(manager_key)
                        if item.get("gate_prepared") is not None:
                            prepared = item["gate_prepared"]
                        elif manager is None:
                            manager = AgentManager(
                                method_config=self.method_config, dataset_config=self.dataset_config,
                                batch_api=getattr(self, "memorize_batch_enabled", self.batch_api), batch_gcs_uri=self.batch_gcs_uri,
                                batch_wait=self.batch_wait, workers=1,
                            )
                            manager.import_memory_state(item["memory_state"], context_id=context_id)
                            managers[manager_key] = manager
                        if item.get("gate_prepared") is None:
                            item["memory_state"] = None
                            prepared = manager.prepare_query_compiler_result(
                                item["question"], content, context_id=context_id,
                                query_compiler_gate_telemetry=item["gate_telemetry"],
                                **self._answer_query_kwargs(item["query"]),
                            )
                        diagnostics = prepared.get("extra", {}).get("query_compiler", {})
                        operation_id = (
                            f"query:{context_id}:{item['unit_id']}:"
                            f"{item['query'].query_id}:query_compiler"
                        )
                        get_usage_record = getattr(
                            self._checkpoint_manager, "get_usage_record", None
                        )
                        saved_usage = (
                            get_usage_record(operation_id)
                            if callable(get_usage_record) else None
                        )
                        if cached is not None and isinstance(saved_usage, dict):
                            compiler_usage = copy.deepcopy(saved_usage.get("usage") or {})
                        elif cached is None and item.get("gate_prepared") is None:
                            compiler_usage = (
                                self._batch_response_usage(
                                    batch_response, transport="batch"
                                )
                                if batch_response is not None and not batch_response.status
                                else {}
                            )
                            if compiler_usage:
                                compiler_usage["cache_hit"] = False
                        else:
                            compiler_usage = {
                                "transport": (
                                    "gate_skipped"
                                    if item.get("gate_prepared") is not None
                                    else "cache"
                                ),
                                "input_tokens": 0,
                                "output_tokens": 0,
                                "visible_output_tokens": 0,
                                "thinking_tokens": 0,
                                "total_tokens": 0,
                                "call_count": 0,
                                "successful_calls": 0,
                                "attempted_calls": 0,
                                "failed_attempts": 0,
                                "retry_count": 0,
                                "operation_count": 1,
                                "total_latency": 0.0,
                                "duration_seconds": None,
                                "per_request_latency_available": False,
                                "cache_hit": cached is not None,
                            }
                        if compiler_usage:
                            self._record_query_usage(
                                f"{context_id}:{item['unit_id']}:"
                                f"{item['query'].query_id}",
                                {"query_compiler": compiler_usage},
                            )
                        if (
                            cached is None
                            and item.get("gate_prepared") is None
                            and (batch_response is None or batch_response.status)
                        ):
                            error = (
                                batch_response.status
                                if batch_response is not None
                                else "No output row returned"
                            )
                            latency_available = bool(
                                getattr(
                                    batch_response,
                                    "per_request_latency_available",
                                    False,
                                )
                            )
                            self._record_api_failure(
                                "query_compiler",
                                {
                                    "error_type": "BatchRequestError",
                                    "error_message": truncate_error_message(error),
                                    "attempts": 1,
                                },
                                failure_duration_seconds=(
                                    getattr(batch_response, "duration_seconds", 0.0)
                                    if latency_available else 0.0
                                ),
                                query_id=item["query"].query_id,
                                query_type=getattr(item["query"], "query_type", None),
                                context_id=context_id,
                                unit_id=item["unit_id"],
                                dedupe_id=(
                                    None if latency_available
                                    else self._batch_failure_dedupe_id(
                                        batch_client,
                                        plan_stage,
                                        item["request"].request_id,
                                    )
                                ),
                            )
                        if cached is None and item.get("gate_prepared") is None and diagnostics.get("compiler_validation_success"):
                            retrieval = (getattr(self.method_config, "raw_config", {}) or {}).get("retrieval_config", {})
                            self._append_query_compiler_plan_cache({
                                "fingerprint": item["compiler_fingerprint"],
                                "question_sha256": hashlib.sha256(item["raw_question"].encode("utf-8")).hexdigest(),
                                "reference_time": item["reference_time"],
                                "provider": getattr(self.method_config.model, "provider", None),
                                "model": getattr(self.method_config.model, "name", None),
                                "prompt_version": "memfolio_query_compiler_v2", "schema_version": 2,
                                "max_searches": retrieval.get("query_compiler_max_searches", 3),
                                "query_compiler_max_tokens": retrieval.get("query_compiler_max_tokens", 256),
                                "temperature": retrieval.get("planner_temperature", 0.0),
                                "raw_model_output": content, "validated_plan": diagnostics.get("validated_plan"),
                                "parse_success": diagnostics.get("compiler_parse_success"),
                                "salvage_used": diagnostics.get("compiler_salvage_used"),
                                "warning_codes": diagnostics.get("compiler_warning_codes", []),
                            })
                        snapshot = snapshot_prepared_query(prepared)
                        final_request_id, _ = self._query_batch_request_identity(
                            "query", item["persona_id"], item["unit_id"],
                            item["query"].query_id,
                        )
                        final_request = BatchChatRequest(
                            request_id=final_request_id,
                            messages=snapshot["messages"], temperature=self.method_config.model.temperature,
                            max_tokens=(self.method_config.model.max_completion_tokens or self.method_config.model.max_tokens),
                            phase="query",
                            metadata={
                                "query_id": item["query"].query_id, "unit_id": item["unit_id"],
                                "context_id": context_id,
                                PREPARED_QUERY_METADATA_KEY: snapshot,
                            },
                        )
                        self._pending_batch_queries.append({
                            "request": final_request, "query": item["query"],
                            "persona_id": context_id, "unit_id": item["unit_id"],
                            "memory_time_per_query": item["memory_time_per_query"],
                            "compiler_usage": compiler_usage,
                        })
            finally:
                managers.clear()
                pending_plans.clear()
                if isinstance(responses, dict):
                    responses.clear()
                gc.collect()
            return self._complete_combined_batch_queries(persona_id)

        if not any(persona_id is None or item["persona_id"] == persona_id
                   for item in self._pending_batch_queries):
            return []

        stage = scoped_batch_stage("query-final", persona_id, getattr(self, "batch_mode", "combined"))
        batch_client = self._get_batch_client()
        saved_requests = batch_client.get_saved_requests(stage)
        pending_answers = [item for item in self._pending_batch_queries if persona_id is None or item["persona_id"] == persona_id]
        requests = saved_requests or [
            item["request"] for item in pending_answers
            if item.get("request") is not None
        ]
        self._log(
            f"[Vertex] Stage '{stage}': dispatching {len(requests):,} combined "
            "final-answer request(s) from all prepared units."
        )
        tracker = get_usage_tracker()
        tracker.set_phase("query")
        with tracker.scope("query.answer_batch"):
            responses = run_batch_stage(self, batch_client, stage, requests, desc="Reader (batch)") if requests else {}
        finalized: List[Dict[str, Any]] = []

        with progress_iter(self, pending_answers, "Reader results / metrics") as progress_items:
            for item in progress_items:
                query = item["query"]
                failure = item.get("terminal_failure")
                if failure is not None:
                    finalized.append({
                        "persona_id": item["persona_id"],
                        "result": self._make_query_failure_result(
                            query,
                            stage=failure["stage"],
                            error=failure["error"],
                            memory_construction_time=item["memory_time_per_query"],
                        ),
                    })
                    self._advance_query_progress(
                        query.query_id,
                        context_id=item["persona_id"],
                    )
                    continue
                request = item["request"]
                batch_response = responses.get(request.request_id)
                if batch_response is None or batch_response.status:
                    error = batch_response.status if batch_response else "No output row returned"
                    self._record_batch_api_failure(
                        query,
                        f"Batch request failed: {truncate_error_message(error)}",
                        failure_duration_seconds=(
                            getattr(batch_response, "duration_seconds", 0.0)
                            if batch_response is not None else 0.0
                        ),
                        context_id=item["persona_id"],
                        unit_id=item["unit_id"],
                        dedupe_id=(
                            None
                            if getattr(
                                batch_response,
                                "per_request_latency_available",
                                False,
                            )
                            else self._batch_failure_dedupe_id(
                                batch_client, stage, request.request_id
                            )
                        ),
                    )
                    finalized.append({
                        "persona_id": item["persona_id"],
                        "result": self._make_query_failure_result(
                            query,
                            stage="answer_batch",
                            error=error,
                            memory_construction_time=item["memory_time_per_query"],
                            execution_usage={
                                "answer": self._batch_response_usage(
                                    batch_response, transport="batch"
                                ),
                                **({"query_compiler": item["compiler_usage"]}
                                   if item.get("compiler_usage") else {}),
                            },
                        ),
                    })
                    self._advance_query_progress(
                        query.query_id,
                        context_id=item["persona_id"],
                    )
                    continue
                self._record_query_usage(
                    f"{item['persona_id']}:{item['unit_id']}:{query.query_id}",
                    {
                        "answer": self._batch_response_usage(batch_response, transport="batch"),
                        **({"query_compiler": item["compiler_usage"]} if item.get("compiler_usage") else {}),
                    },
                )
                response = None
                try:
                    prepared = restore_prepared_query(request) or item.get("legacy_prepared")
                    if prepared is None:
                        raise VertexBatchError("Batch request is missing its prepared-query snapshot.")
                    response = self._run_api_call(
                        self.agent_manager.finalize_batch_query,
                        prepared,
                        batch_response.content,
                        input_tokens=batch_response.input_tokens,
                        output_tokens=batch_response.output_tokens,
                    )
                    result = self._run_api_call(
                        self._score_agent_response,
                        query,
                        response,
                        context_id=item["persona_id"],
                        unit_id=item["unit_id"],
                        memory_construction_time=item["memory_time_per_query"],
                        artifact_references=self._query_artifact_references(
                            context_id=item["persona_id"],
                            unit_id=item["unit_id"],
                            answer_request_id=request.request_id,
                            answer_batch_client=batch_client,
                            answer_messages=prepared.get("messages"),
                        ),
                        execution_usage={
                            "answer": self._batch_response_usage(batch_response, transport="batch"),
                            **({"query_compiler": item["compiler_usage"]} if item.get("compiler_usage") else {}),
                        },
                        judge_state_callback=(
                            lambda completed: self._persist_judge_result_state(
                                completed,
                                context_id=item["persona_id"],
                                unit_id=item["unit_id"],
                            )
                        ),
                    )
                except LLMAPIError as e:
                    self._log(
                        f"[API ERROR] {query.query_id}: judge API call failed; "
                        f"recording an unscored result. Error: {truncate_error_message(e)}",
                        level="ERROR",
                    )
                    self._record_api_failure(
                        "judge",
                        e,
                        query_id=query.query_id,
                        query_type=query.query_type,
                        context_id=item["persona_id"],
                        unit_id=item["unit_id"],
                    )
                    finalized.append({
                        "persona_id": item["persona_id"],
                        "result": self._make_query_failure_result(
                            query,
                            stage="judge",
                            error=e,
                            memory_construction_time=item["memory_time_per_query"],
                            response=response,
                            execution_usage={
                                "answer": self._batch_response_usage(
                                    batch_response, transport="batch"
                                ),
                                **({"query_compiler": item["compiler_usage"]}
                                   if item.get("compiler_usage") else {}),
                            },
                        ),
                    })
                    self._advance_query_progress(
                        query.query_id,
                        context_id=item["persona_id"],
                    )
                    continue
                # The answer batch is complete even when metric scoring is queued
                # for the next judge batch.
                self._advance_query_progress(
                    query.query_id,
                    context_id=item["persona_id"],
                )
                if result is not None:
                    finalized.append({
                        "persona_id": item["persona_id"],
                        "result": result,
                    })

        self._pending_batch_queries = [
            item for item in self._pending_batch_queries
            if persona_id is not None and item["persona_id"] != persona_id
        ]
        return finalized

    def _format_query_prompt(
        self,
        question: str,
        query_type: Optional[str] = None,
    ) -> str:
        prompt_protocol = getattr(self, "prompt_protocol", "type_aware")
        try:
            return self.prompt_manager.format_query(
                question=question,
                query_type=query_type,
                prompt_protocol=prompt_protocol,
            )
        except TypeError:
            return self.prompt_manager.format_query(
                question=question,
                query_type=query_type,
            )

    @staticmethod
    def _serialize_query_response(response: Any) -> Dict[str, Any]:
        """Freeze an answer without losing the AgentResponse extra namespace."""
        if isinstance(response, AgentResponse):
            return {
                "kind": "agent_response",
                "output": response.output,
                "query_time": response.query_time,
                "retrieved_count": response.retrieved_count,
                "retrieved_memories": response.retrieved_memories,
                "extra": response.extra,
            }
        if isinstance(response, dict):
            return {"kind": "mapping", "value": response}
        raise TypeError(f"Unsupported query response type: {type(response).__name__}")

    @staticmethod
    def _deserialize_query_response(value: Dict[str, Any]) -> Any:
        if value.get("kind") == "agent_response":
            return AgentResponse(
                output=value["output"],
                query_time=value.get("query_time", 0.0),
                retrieved_count=value.get("retrieved_count", 0),
                retrieved_memories=value.get("retrieved_memories", []),
                extra=value.get("extra", {}),
            )
        if value.get("kind") == "mapping":
            return value["value"]
        raise ValueError("Persisted query response has an unsupported schema")

    @staticmethod
    def _captured_usage(captured: TokenUsage, phase: str, operation: str) -> Dict[str, Any]:
        name = {"memory": "memorize_phase", "query": "query_phase", "judge": "judge_phase"}[phase]
        value = captured.to_dict()
        return {
            name: value,
            "operations": {phase: {operation: value}},
        }

    def _record_query_usage(self, state_key: str, usage_by_operation: Dict[str, Any],
                            *, judge_fingerprint: Optional[str] = None) -> None:
        """Commit provider usage at the durable operation boundary."""
        if self._uses_final_result_query_checkpoint():
            # MemFolio realtime usage is committed together with its final
            # MetricResult. Intermediate calls are operational work until that
            # result row is fsynced.
            return
        manager = getattr(self, "_checkpoint_manager", None)
        if manager is None or not isinstance(usage_by_operation, dict):
            return
        parts = str(state_key).split(":", 2)
        if len(parts) != 3:
            return
        context_id, unit_id, query_id = parts
        for operation, usage in usage_by_operation.items():
            if isinstance(usage, dict):
                operation_name = str(operation)
                phase = "judge" if operation_name.startswith("judge") else "query"
                if phase == "judge":
                    judge = getattr(self, "resolved_judge_model", None) or resolve_judge_model_config(None, get_api_config())
                    provider = judge.provider
                    model = judge.name
                else:
                    model_config = getattr(self, "method_config", None)
                    model_config = getattr(model_config, "model", None)
                    provider = getattr(model_config, "provider", None)
                    model = getattr(model_config, "name", None)
                request_id = make_request_id(
                    "judge" if phase == "judge" else "query",
                    f"{getattr(getattr(self, 'method_config', None), 'method_name', 'medmemorybench')}:{context_id}:{unit_id}:{query_id}:{operation_name}",
                )
                fingerprint = (self._judge_fingerprint() if judge_fingerprint is None else judge_fingerprint) if phase == "judge" else ""
                suffix = f"judge:{fingerprint}:{operation}" if fingerprint else str(operation)
                manager.record_usage(
                    f"query:{context_id}:{unit_id}:{query_id}:{suffix}",
                    phase=phase, operation=operation_name, usage=usage,
                    request_id=request_id,
                    provider=provider,
                    model=model,
                    transport=usage.get("transport") if isinstance(usage, dict) else None,
                )

    @staticmethod
    def _make_realtime_failure_result(
        query: MedQuery,
        *,
        stage: str,
        error: Any,
        memory_time_per_query: float,
        execution_usage: Optional[Dict[str, Any]] = None,
        response: Any = None,
    ) -> MetricResult:
        """Represent a terminal MemFolio query failure as a committed result."""
        if isinstance(response, dict):
            model_output = response.get("output", "")
            query_time = response.get("query_time", 0.0)
            retrieved_memories = response.get("retrieved_memories", [])
            retrieved_count = response.get("retrieved_count", 0)
            response_extra = response.get("extra", {})
        else:
            model_output = getattr(response, "output", "") if response is not None else ""
            query_time = getattr(response, "query_time", 0.0) if response is not None else 0.0
            retrieved_memories = getattr(response, "retrieved_memories", []) if response is not None else []
            retrieved_count = getattr(response, "retrieved_count", 0) if response is not None else 0
            response_extra = getattr(response, "extra", {}) if response is not None else {}
        details: Dict[str, Any] = {
            "evaluation_status": "failed",
            "failure": {
                "stage": stage,
                "error": truncate_error_message(error),
            },
            "execution_usage": copy.deepcopy(execution_usage or {}),
        }
        if isinstance(response_extra, dict) and isinstance(response_extra.get("planner"), dict):
            details["planner"] = copy.deepcopy(response_extra["planner"])
        return MetricResult(
            query_id=query.query_id,
            query_type=query.query_type,
            score=None,
            is_correct=None,
            model_output=model_output,
            expected_answer=", ".join(query.get_correct_answers()),
            question=query.question,
            details=details,
            memory_construction_time=memory_time_per_query,
            query_time=query_time,
            retrieved_memories=copy.deepcopy(retrieved_memories or []),
            retrieved_count=int(retrieved_count or 0),
        )

    def _persist_judge_result_state(
        self,
        result: MetricResult,
        *,
        context_id: Any,
        unit_id: Any,
    ) -> None:
        """Durably capture a completed judge before a batch coordinator commits it."""
        manager = getattr(self, "_checkpoint_manager", None)
        if manager is None:
            return
        manager.record_query_state(
            f"{context_id}:{unit_id}:{result.query_id}",
            "JUDGE_COMPLETE",
            {"result": result.to_dict()},
        )

    def _evaluate_query(
        self,
        query,
        context_id: int,
        memory_time_per_query: float = 0.0,
        unit_id: Optional[int] = None,
    ) -> Optional[MetricResult]:
        if getattr(self, "retrieval_only", False):
            return self._evaluate_retrieval_only(
                query,
                context_id,
                memory_time_per_query=memory_time_per_query,
                unit_id=unit_id,
            )
        if self.dry_run:
            return MetricResult(
                query_id=query.query_id,
                query_type=query.query_type,
                score=0.0,
                is_correct=False,
                model_output="[DRY RUN]",
                expected_answer=", ".join(query.get_correct_answers()),
                question=query.question,
                details={"dry_run": True},
            )

        formatted_question = self._format_query_prompt(
            question=query.question,
            query_type=query.query_type,
        )

        state_key = f"{context_id}:{unit_id}:{query.query_id}"
        checkpoint_manager = getattr(self, "_checkpoint_manager", None)
        persisted_state = (
            checkpoint_manager.get_query_states().get(state_key)
            if checkpoint_manager is not None
            and not self._uses_final_result_query_checkpoint()
            else None
        )
        persisted_payload = persisted_state.get("payload", {}) if isinstance(persisted_state, dict) else {}
        if persisted_state is not None:
            self._record_query_usage(
                state_key,
                {
                    "query_preparation": persisted_payload.get("preparation_usage"),
                    "answer": persisted_payload.get("answer_usage"),
                },
            )
        if isinstance(persisted_state, dict) and persisted_state.get("state") == "RESULT_COMPLETE":
            result_payload = persisted_payload.get("result")
            if isinstance(result_payload, dict):
                self._record_query_usage(
                    state_key,
                    MetricResult.from_dict(result_payload).details.get("execution_usage", {}),
                )
                return MetricResult.from_dict(result_payload)
        response_payload = persisted_payload.get("response") if isinstance(persisted_state, dict) and persisted_state.get("state") in {"ANSWER_COMPLETE", "JUDGE_COMPLETE"} else None
        response = self._deserialize_query_response(response_payload) if isinstance(response_payload, dict) else None
        answer_usage = persisted_payload.get("answer_usage") if response is not None else None
        try:
            if response is None:
                with get_usage_tracker().capture() as captured_answer:
                    response = self._run_progress_call(
                        "Answer + retrieval",
                        self.agent_manager.send_message,
                        message=formatted_question,
                        memorizing=False,
                        query_id=query.query_id,
                        context_id=context_id,
                        **self._answer_query_kwargs(query),
                    )
                answer_usage = self._captured_usage(captured_answer, "query", "query.answer_realtime")
        except LLMAPIError as e:
            self._log(
                f"    [API ERROR] {query.query_id}: answer API call failed, "
                f"skipping this query. Error: {truncate_error_message(e)}",
                level="ERROR"
            )
            self._record_api_failure(
                "query",
                e,
                query_id=query.query_id,
                query_type=query.query_type,
                context_id=context_id,
                unit_id=unit_id,
            )
            if self._uses_final_result_query_checkpoint():
                failed_answer_usage = self._captured_usage(
                    captured_answer,
                    "query",
                    "query.answer_realtime",
                )
                return self._make_realtime_failure_result(
                    query,
                    stage="answer",
                    error=e,
                    memory_time_per_query=memory_time_per_query,
                    execution_usage={"answer": failed_answer_usage},
                )
            return None

        if checkpoint_manager is not None and persisted_state is None:
            checkpoint_manager.record_query_state(
                f"{context_id}:{unit_id}:{query.query_id}",
                "ANSWER_COMPLETE",
                {
                    "context_id": context_id,
                    "unit_id": unit_id,
                    "query_id": query.query_id,
                    "formatted_question": formatted_question,
                    "response": self._serialize_query_response(response),
                    "answer_usage": answer_usage,
                },
            )
            self._record_query_usage(state_key, {"answer": answer_usage} if answer_usage else {})

        if isinstance(persisted_state, dict) and persisted_state.get("state") == "JUDGE_COMPLETE":
            persisted_result = persisted_payload.get("result")
            if isinstance(persisted_result, dict):
                restored_result = MetricResult.from_dict(persisted_result)
                self._record_query_usage(
                    state_key,
                    restored_result.details.get("execution_usage", {})
                    if isinstance(restored_result.details, dict) else {},
                )
                return restored_result
        try:
            scored = self._run_api_call(
                self._score_agent_response,
                query,
                response,
                context_id=context_id,
                memory_construction_time=memory_time_per_query,
                artifact_references=self._query_artifact_references(
                    context_id=context_id,
                    unit_id=unit_id,
                    answer_request_id=(
                        self._query_batch_request_identity(
                            "query", context_id, unit_id, query.query_id
                        )[0]
                        if unit_id is not None else None
                    ),
                    answer_messages=[{"role": "user", "content": formatted_question}],
                ),
                execution_usage={"answer": answer_usage} if answer_usage else None,
                judge_state_callback=(
                    lambda result: checkpoint_manager.record_query_state(
                        state_key, "JUDGE_COMPLETE", {"result": result.to_dict()}
                    )
                    if checkpoint_manager is not None else None
                ),
            )
            if checkpoint_manager is not None and scored is not None:
                checkpoint_manager.record_query_state(
                    f"{context_id}:{unit_id}:{query.query_id}",
                    "JUDGE_COMPLETE",
                    {"result": scored.to_dict()},
                )
                self._record_query_usage(
                    state_key,
                    (scored.details.get("execution_usage", {}) if isinstance(scored.details, dict) else {}),
                )
            return scored
        except LLMAPIError as e:
            self._log(
                f"    [API ERROR] {query.query_id}: judge API call failed, "
                f"skipping this query. Error: {truncate_error_message(e)}",
                level="ERROR"
            )
            self._record_api_failure(
                "judge",
                e,
                query_id=query.query_id,
                query_type=query.query_type,
                context_id=context_id,
                unit_id=unit_id,
            )
            return None

    def _evaluate_query_staged(
        self,
        query,
        context_id: int,
        memory_time_per_query: float = 0.0,
        unit_id: Optional[int] = None,
    ) -> Optional[MetricResult]:
        """Run retrieval, final answering, and scoring as explicit stages."""
        if getattr(self, "retrieval_only", False):
            return self._evaluate_retrieval_only(
                query,
                context_id,
                memory_time_per_query=memory_time_per_query,
                unit_id=unit_id,
            )
        formatted_question = self._format_query_prompt(
            question=query.question,
            query_type=query.query_type,
        )
        state_key = f"{context_id}:{unit_id}:{query.query_id}"
        persisted_state = (
            self._checkpoint_manager.get_query_states().get(state_key)
            if self._checkpoint_manager is not None
            and not self._uses_final_result_query_checkpoint()
            else None
        )
        persisted_payload = persisted_state.get("payload", {}) if isinstance(persisted_state, dict) else {}
        preparation_usage = persisted_payload.get("preparation_usage")
        answer_usage = persisted_payload.get("answer_usage")
        if isinstance(persisted_state, dict) and persisted_state.get("state") in {"JUDGE_COMPLETE", "RESULT_COMPLETE"}:
            result_payload = persisted_payload.get("result")
            if isinstance(result_payload, dict):
                restored_result = MetricResult.from_dict(result_payload)
                self._record_query_usage(
                    state_key,
                    restored_result.details.get("execution_usage", {})
                    if isinstance(restored_result.details, dict) else {},
                )
                return restored_result
        try:
            failed_stage = "preparation"
            captured_preparation = None
            captured_answer = None
            if isinstance(persisted_state, dict) and persisted_state.get("state") == "ANSWER_COMPLETE":
                staged_query = persisted_payload["staged_query"]
                response = self._deserialize_query_response(persisted_payload["response"])
            else:
                if isinstance(persisted_state, dict) and persisted_state.get("state") == "QUERY_PREPARED":
                    staged_query = persisted_payload["staged_query"]
                else:
                    with get_usage_tracker().capture() as captured_preparation:
                        staged_query = self._run_progress_call(
                            "Retrieval",
                            self.agent_manager.prepare_query,
                            message=formatted_question,
                            query_id=query.query_id,
                            context_id=context_id,
                            **self._answer_query_kwargs(query),
                        )
                    preparation_usage = self._captured_usage(
                        captured_preparation, "query", "query.retrieval_preparation"
                    )
                    if self._checkpoint_manager is not None:
                        self._checkpoint_manager.record_query_state(
                            state_key, "QUERY_PREPARED", {
                                "staged_query": staged_query,
                                "preparation_usage": preparation_usage,
                            }
                        )
                        self._record_query_usage(state_key, {"query_preparation": preparation_usage})
                failed_stage = "answer"
                with get_usage_tracker().capture() as captured_answer:
                    response = self._run_progress_call(
                        "Reader",
                        self.agent_manager.answer_prepared_query,
                        staged_query,
                    )
                answer_usage = self._captured_usage(
                    captured_answer, "query", "query.answer_realtime"
                )
                if self._checkpoint_manager is not None:
                    self._checkpoint_manager.record_query_state(
                        state_key, "ANSWER_COMPLETE", {
                            "staged_query": staged_query,
                            "response": self._serialize_query_response(response),
                            "preparation_usage": preparation_usage,
                            "answer_usage": answer_usage,
                        }
                    )
                    self._record_query_usage(
                        state_key,
                        {"query_preparation": preparation_usage, "answer": answer_usage},
                )
        except LLMAPIError as e:
            self._log(
                f"    [API ERROR] {query.query_id}: {failed_stage} API call failed, "
                f"skipping this query. Error: {truncate_error_message(e)}",
                level="ERROR",
            )
            self._record_api_failure(
                "query",
                e,
                query_id=query.query_id,
                query_type=query.query_type,
                context_id=context_id,
                unit_id=unit_id,
            )
            if self._uses_final_result_query_checkpoint():
                failure_usage = {}
                if preparation_usage is None and captured_preparation is not None:
                    preparation_usage = self._captured_usage(
                        captured_preparation,
                        "query",
                        "query.retrieval_preparation",
                    )
                if answer_usage is None and captured_answer is not None:
                    answer_usage = self._captured_usage(
                        captured_answer,
                        "query",
                        "query.answer_realtime",
                    )
                if isinstance(preparation_usage, dict):
                    failure_usage["query_preparation"] = preparation_usage
                if isinstance(answer_usage, dict):
                    failure_usage["answer"] = answer_usage
                return self._make_realtime_failure_result(
                    query,
                    stage=failed_stage,
                    error=e,
                    memory_time_per_query=memory_time_per_query,
                    execution_usage=failure_usage,
                    response=locals().get("response"),
                )
            return None

        try:
            scored = self._run_api_call(
                self._score_agent_response,
                query,
                response,
                context_id=context_id,
                memory_construction_time=memory_time_per_query,
                artifact_references=self._query_artifact_references(
                    context_id=context_id,
                    unit_id=unit_id,
                    answer_request_id=(
                        self._query_batch_request_identity(
                            "query", context_id, unit_id, query.query_id
                        )[0]
                        if unit_id is not None else None
                    ),
                    answer_messages=staged_query.get("messages") if isinstance(staged_query, dict) else None,
                ),
                execution_usage={
                    "query_preparation": preparation_usage,
                    "answer": answer_usage,
                },
                judge_state_callback=(
                    lambda result: self._checkpoint_manager.record_query_state(
                        state_key, "JUDGE_COMPLETE", {"result": result.to_dict()}
                    )
                    if self._checkpoint_manager is not None else None
                ),
            )
            if self._checkpoint_manager is not None and scored is not None:
                self._checkpoint_manager.record_query_state(
                    state_key, "JUDGE_COMPLETE",
                    {"result": scored.to_dict()},
                )
                self._record_query_usage(
                    state_key,
                    (scored.details.get("execution_usage", {}) if isinstance(scored.details, dict) else {}),
                )
            return scored
        except LLMAPIError as e:
            self._log(
                f"    [API ERROR] {query.query_id}: judge API call failed, "
                f"skipping this query. Error: {truncate_error_message(e)}",
                level="ERROR",
            )
            self._record_api_failure(
                "judge",
                e,
                query_id=query.query_id,
                query_type=query.query_type,
                context_id=context_id,
                unit_id=unit_id,
            )
            if self._uses_final_result_query_checkpoint():
                return self._make_realtime_failure_result(
                    query,
                    stage="judge",
                    error=e,
                    memory_time_per_query=memory_time_per_query,
                    execution_usage={
                        "query_preparation": preparation_usage,
                        "answer": answer_usage,
                    },
                    response=response,
                )
            return None

    def _evaluate_retrieval_only(
        self,
        query,
        context_id: int,
        memory_time_per_query: float = 0.0,
        unit_id: Optional[int] = None,
    ) -> Optional[MetricResult]:
        """Run retrieval and evaluator-private retrieval metrics only."""
        formatted_question = self._format_query_prompt(
            question=query.question,
            query_type=query.query_type,
        )
        state_key = f"{context_id}:{unit_id}:{query.query_id}"
        checkpoint_manager = getattr(self, "_checkpoint_manager", None)
        persisted_state = (
            checkpoint_manager.get_query_states().get(state_key)
            if checkpoint_manager is not None
            and not self._uses_final_result_query_checkpoint()
            else None
        )
        persisted_payload = persisted_state.get("payload", {}) if isinstance(persisted_state, dict) else {}
        if isinstance(persisted_state, dict) and persisted_state.get("state") == "RESULT_COMPLETE":
            result_payload = persisted_payload.get("result")
            if isinstance(result_payload, dict):
                restored_result = MetricResult.from_dict(result_payload)
                self._record_query_usage(
                    state_key,
                    restored_result.details.get("execution_usage", {})
                    if isinstance(restored_result.details, dict) else {},
                )
                return restored_result
        response = None
        retrieval_usage = None
        if isinstance(persisted_state, dict) and persisted_state.get("state") == "ANSWER_COMPLETE":
            response_payload = persisted_payload.get("response")
            if isinstance(response_payload, dict):
                response = self._deserialize_query_response(response_payload)
                restored_usage = persisted_payload.get("answer_usage")
                if isinstance(restored_usage, dict):
                    retrieval_usage = restored_usage
                    self._record_query_usage(
                        state_key, {"query_retrieval": restored_usage}
                    )
        try:
            if response is None:
                with get_usage_tracker().capture() as captured_retrieval:
                    response = self._run_progress_call(
                        "Retrieval",
                        self.agent_manager.retrieve_query,
                        message=formatted_question,
                        query_id=query.query_id,
                        context_id=context_id,
                        **self._answer_query_kwargs(query),
                    )
                retrieval_usage = self._captured_usage(
                    captured_retrieval, "query", "query.retrieval_preparation"
                )
                if checkpoint_manager is not None:
                    checkpoint_manager.record_query_state(
                        state_key, "ANSWER_COMPLETE", {
                            "context_id": context_id,
                            "unit_id": unit_id,
                            "query_id": query.query_id,
                            "formatted_question": formatted_question,
                            "response": self._serialize_query_response(response),
                            "answer_usage": retrieval_usage,
                        },
                    )
                    self._record_query_usage(
                        state_key, {"query_retrieval": retrieval_usage}
                    )
        except LLMAPIError as exc:
            self._log(
                f"    [API ERROR] {query.query_id}: retrieval preparation failed, "
                f"skipping this query. Error: {truncate_error_message(exc)}",
                level="ERROR",
            )
            self._record_api_failure(
                "query",
                exc,
                query_id=query.query_id,
                query_type=query.query_type,
                context_id=context_id,
                unit_id=unit_id,
            )
            if self._uses_final_result_query_checkpoint():
                failed_usage = self._captured_usage(
                    captured_retrieval,
                    "query",
                    "query.retrieval_preparation",
                )
                return self._make_realtime_failure_result(
                    query,
                    stage="retrieval",
                    error=exc,
                    memory_time_per_query=memory_time_per_query,
                    execution_usage={"query_retrieval": failed_usage},
                )
            return None

        retrieved_memories = response.get("retrieved_memories", [])
        result = MetricResult(
            query_id=query.query_id,
            query_type=query.query_type,
            score=None,
            is_correct=None,
            model_output="",
            expected_answer=", ".join(query.get_correct_answers()),
            question=query.question,
            details={
                "evaluation_status": "retrieval_only",
                "retrieval_only": True,
                "method_retrieval": copy.deepcopy(response.get("extra", {})),
                "execution_usage": (
                    {"query_retrieval": retrieval_usage}
                    if isinstance(retrieval_usage, dict) else {}
                ),
            },
            memory_construction_time=memory_time_per_query,
            query_time=response.get("query_time", 0.0),
            retrieved_memories=retrieved_memories,
            retrieved_count=response.get("retrieved_count", 0),
        )
        self._attach_session_retrieval_quality(
            result,
            self._session_retrieval_quality(
                query, retrieved_memories, context_id
            ),
        )
        return result

    def _record_batch_api_failure(
        self,
        query,
        error_message: str,
        **context: Any,
    ) -> None:
        failure_duration_seconds = context.pop("failure_duration_seconds", None)
        self._log(
            f"    [API ERROR] {query.query_id}: {error_message}; "
            "recording an unscored result.",
            level="ERROR",
        )
        self._record_api_failure(
            "batch_query",
            VertexBatchError(error_message),
            query_id=query.query_id,
            query_type=query.query_type,
            failure_duration_seconds=failure_duration_seconds,
            **context,
        )

    def _make_query_failure_result(
        self,
        query: Any,
        *,
        stage: str,
        error: Any,
        memory_construction_time: float = 0.0,
        response: Any = None,
        execution_usage: Optional[Dict[str, Any]] = None,
    ) -> MetricResult:
        """Represent a terminal query failure as a durable unscored result."""
        if isinstance(response, dict):
            model_output = str(response.get("output", "") or "")
            query_time = float(response.get("query_time", 0.0) or 0.0)
            retrieved_memories = response.get("retrieved_memories", []) or []
            retrieved_count = int(response.get("retrieved_count", 0) or 0)
        else:
            model_output = str(getattr(response, "output", "") or "")
            query_time = float(getattr(response, "query_time", 0.0) or 0.0)
            retrieved_memories = getattr(response, "retrieved_memories", []) or []
            retrieved_count = int(getattr(response, "retrieved_count", 0) or 0)
        get_answers = getattr(query, "get_correct_answers", None)
        expected_answers = (
            get_answers()
            if callable(get_answers)
            else getattr(query, "expected_answers", [])
        ) or []
        return MetricResult(
            query_id=query.query_id,
            query_type=query.query_type,
            score=None,
            is_correct=None,
            model_output=model_output,
            expected_answer=", ".join(expected_answers),
            question=query.question,
            details={
                "evaluation_status": "failed",
                "failure": {
                    "stage": stage,
                    "error": truncate_error_message(error),
                },
                "execution_usage": copy.deepcopy(execution_usage or {}),
            },
            memory_construction_time=memory_construction_time,
            query_time=query_time,
            retrieved_memories=retrieved_memories,
            retrieved_count=retrieved_count,
        )

    def _score_agent_response(
        self,
        query,
        response: Any,
        context_id: Optional[int] = None,
        unit_id: Optional[int] = None,
        memory_construction_time: float = 0.0,
        artifact_references: Optional[Dict[str, Any]] = None,
        execution_usage: Optional[Dict[str, Any]] = None,
        judge_state_callback: Optional[Callable[[MetricResult], None]] = None,
        saved_details: Optional[Dict[str, Any]] = None,
    ) -> Optional[MetricResult]:
        """Score a normal or batch-finalized agent response with unchanged metrics."""
        answers_data = query.answers_data if isinstance(query, MedQuery) else None

        if isinstance(response, dict):
            model_output = response.get("output", "")
            query_time = response.get("query_time", 0.0)
            retrieved_memories = response.get("retrieved_memories", [])
            retrieved_count = response.get("retrieved_count", 0)
            response_usage = response.get("answer_usage")
            response_extra = response.get("extra", {})
        elif hasattr(response, "output"):
            model_output = response.output
            query_time = getattr(response, "query_time", 0.0)
            retrieved_memories = getattr(response, "retrieved_memories", [])
            retrieved_count = getattr(response, "retrieved_count", 0)
            response_usage = None
            response_extra = getattr(response, "extra", {})
        else:
            model_output = str(response)
            query_time = 0.0
            retrieved_memories = []
            retrieved_count = 0
            response_usage = None
            response_extra = {}

        resolved_execution_usage = copy.deepcopy(execution_usage or {})
        if isinstance(response_usage, dict) and "answer" not in resolved_execution_usage:
            resolved_execution_usage["answer"] = copy.deepcopy(response_usage)

        metric_kwargs = {
            "answers_data": answers_data,
            "metadata": query.metadata,
        }
        prepared_metric = None
        judge_client = None
        if getattr(self, "judge_batch_enabled", self.batch_api) and not self.dry_run:
            prepared_metric = self.metrics_calculator.prepare_batch(
                query_id=query.query_id,
                query_type=query.query_type,
                model_output=model_output,
                expected_answers=query.get_correct_answers(),
                question=query.question,
                **metric_kwargs,
            )
            if prepared_metric is not None:
                judge_client = self.metrics_calculator.get_batch_judge_client(query.query_type)

        if prepared_metric is not None and judge_client is not None:
            judge_payload = prepared_metric["prepared"]["judge_payload"]
            if "immediate" not in judge_payload:
                deferred_references = copy.deepcopy(artifact_references or {})
                deferred_references["retrieval"] = {
                    "payload_sha256": self._artifact_content_hash(retrieved_memories),
                    "memory_ids_sha256": self._artifact_content_hash([
                        memory.get("memory_id", memory.get("id"))
                        for memory in retrieved_memories
                        if isinstance(memory, dict)
                    ]),
                }
                deferred_judge = {
                    "query_id": query.query_id,
                    "unit_id": unit_id,
                    "persona_id": context_id,
                    "prepared_metric": prepared_metric,
                    "expected_answers": query.get_correct_answers(),
                    "metric_kwargs": metric_kwargs,
                    "query_time": query_time,
                    "question": query.question,
                    "model_output": model_output,
                    "response_extra": copy.deepcopy(response_extra) if isinstance(response_extra, dict) else {},
                    "memory_construction_time": memory_construction_time,
                    "retrieved_memories": retrieved_memories,
                    "retrieved_count": retrieved_count,
                    "retrieval_quality": ((saved_details.get("metric_groups") or {}).get(RETRIEVAL_QUALITY_GROUP) if saved_details is not None
                                          else self._session_retrieval_quality(query, retrieved_memories, context_id)),
                    "artifact_references": deferred_references,
                    "execution_usage": resolved_execution_usage,
                }
                if isinstance(response_extra, dict) and isinstance(response_extra.get("planner"), dict):
                    deferred_judge["planner"] = copy.deepcopy(response_extra["planner"])
                elif saved_details is not None and isinstance(saved_details.get("planner"), dict):
                    deferred_judge["planner"] = copy.deepcopy(saved_details["planner"])
                self._deferred_judges.append(deferred_judge)
                return None
            result = self.metrics_calculator.finalize_batch(prepared_metric, "")
        else:
            if prepared_metric is not None and not self._judge_batch_fallback_logged:
                self._log(
                    "Batch API cannot batch the configured LLM judge; "
                    "using its existing real-time client.",
                    level="WARNING",
                )
                self._judge_batch_fallback_logged = True
            tracker = get_usage_tracker()
            tracker.set_phase("judge")
            judge_error = None
            with tracker.capture() as judge_usage:
                with tracker.scope("judge.realtime"):
                    try:
                        with self._progress_operation("Judge / metrics"):
                            result = self.metrics_calculator.compute(
                                query_id=query.query_id,
                                query_type=query.query_type,
                                model_output=model_output,
                                expected_answers=query.get_correct_answers(),
                                question=query.question,
                                **metric_kwargs,
                            )
                    except LLMAPIError as error:
                        if not self._uses_final_result_query_checkpoint():
                            raise
                        judge_error = error
            resolved_execution_usage["judge"] = (
                self._captured_usage(judge_usage, "judge", "judge.realtime")
                if self._uses_final_result_query_checkpoint()
                else {"judge_phase": judge_usage.to_dict()}
            )
            if judge_error is not None:
                self._record_api_failure(
                    "judge",
                    judge_error,
                    query_id=query.query_id,
                    query_type=query.query_type,
                    context_id=context_id,
                    unit_id=unit_id,
                )
                result = MetricResult(
                    query_id=query.query_id,
                    query_type=query.query_type,
                    score=None,
                    is_correct=None,
                    model_output=model_output,
                    expected_answer=", ".join(query.get_correct_answers()),
                    question=query.question,
                    details={
                        "evaluation_status": "failed",
                        "failure": {
                            "stage": "judge",
                            "error": truncate_error_message(judge_error),
                        },
                    },
                )

        result.query_time = query_time
        result.memory_construction_time = memory_construction_time
        result.retrieved_memories = retrieved_memories
        result.retrieved_count = retrieved_count
        references = copy.deepcopy(artifact_references or {})
        references["retrieval"] = {
            "payload_sha256": self._artifact_content_hash(retrieved_memories),
            "memory_ids_sha256": self._artifact_content_hash([
                memory.get("memory_id", memory.get("id"))
                for memory in retrieved_memories
                if isinstance(memory, dict)
            ]),
        }
        answer_reference = references.get("answer")
        if isinstance(answer_reference, dict):
            answer_reference["response_sha256"] = self._artifact_content_hash(
                model_output
            )
        references.setdefault("judge", {"transport": "realtime"})
        self._attach_session_retrieval_quality(
            result,
            (saved_details.get("metric_groups") or {}).get(RETRIEVAL_QUALITY_GROUP) if saved_details is not None
            else self._session_retrieval_quality(query, retrieved_memories, context_id),
        )
        result.details["judge_fingerprint"] = self._judge_fingerprint()
        result.details["artifact_references"] = references
        result.details["execution_usage"] = resolved_execution_usage
        if isinstance(response_extra, dict) and isinstance(response_extra.get("planner"), dict):
            result.details["planner"] = copy.deepcopy(response_extra["planner"])
        elif saved_details is not None and isinstance(saved_details.get("planner"), dict):
            result.details["planner"] = copy.deepcopy(saved_details["planner"])

        # The scoring provider has returned and the canonical result is now
        # complete. Persist this boundary before returning to the evaluator so
        # a crash cannot force a completed judge call to be replayed.
        if judge_state_callback is not None:
            judge_state_callback(result)

        return result

    def _complete_deferred_judges(self, persona_id=None) -> List[Dict[str, Any]]:
        """Submit all independent MedMemoryBench judge prompts as one final stage."""
        deferred_judges = [item for item in self._deferred_judges if persona_id is None or item["persona_id"] == persona_id]
        if not deferred_judges:
            return []

        first_prepared = deferred_judges[0]["prepared_metric"]["prepared"]
        judge_client = self.metrics_calculator.get_batch_judge_client(first_prepared["query_type"])
        if judge_client is None:
            raise VertexBatchError(
                "Deferred LLM-judge work requires the original Gemini judge configuration."
            )
        # This is written before the remote submission.  If the process exits
        # afterward, resume can collect the same job without regenerating answers.
        self._save_deferred_judges(judge_client)
        requests: List[BatchChatRequest] = []
        by_id: Dict[str, Dict[str, Any]] = {}
        for item in deferred_judges:
            payload = item["prepared_metric"]["prepared"]["judge_payload"]
            request_id = make_request_id(
                "judge",
                f"{self.method_config.method_name}:{item['persona_id']}:{item['query_id']}",
            )
            requests.append(
                BatchChatRequest(
                    request_id=request_id,
                    messages=[{"role": "user", "content": payload["prompt"]}],
                    temperature=payload.get(
                        "temperature", getattr(get_api_config(), "judge_temperature", 1.0)
                    ),
                    max_tokens=payload["max_tokens"],
                    reasoning_effort=payload.get("reasoning_effort"),
                    response_format={"type": "json_object"},
                    phase="judge",
                    metadata={"query_id": item["query_id"], "phase": "judge"},
                )
            )
            by_id[request_id] = item

        stage = scoped_batch_stage("judge-final", persona_id, getattr(self, "batch_mode", "combined"))
        if any("refresh_result" in item for item in deferred_judges):
            revision = max(int((item["refresh_result"].get("details") or {}).get("result_revision", 0))
                           for item in deferred_judges if "refresh_result" in item) + 1
            stage = f"judge-refresh-{self._judge_fingerprint()}-revision-{revision}"
        self._log(f"[Batch] Stage '{stage}': prepared {len(requests):,} LLM-judge request(s).")
        judge_batch_client = self._get_judge_batch_client(judge_client)
        tracker = get_usage_tracker()
        tracker.set_phase("judge")
        checkpoint_manager = getattr(self, "_checkpoint_manager", None)
        current_results = {
            (persona_id, str(result["query_id"])): result
            for persona_id, results in (checkpoint_manager.get_completed_results() if checkpoint_manager else {}).items()
            for result in results
        }
        def committed(item):
            if "refresh_result" in item:
                saved = current_results.get((item["persona_id"], str(item["query_id"])))
                return saved is not None and self._judge_result_current(saved)
            return bool(checkpoint_manager and checkpoint_manager.is_query_completed(
                item["query_id"], persona_id=item["persona_id"]
            ))

        def commit_refresh(item, result):
            if "refresh_result" in item:
                self._commit_refreshed_judge(result, item["persona_id"], item["unit_id"], item["refresh_result"])

        pending_request_ids = {
            request_id for request_id, item in by_id.items()
            if not committed(item)
        }
        if not pending_request_ids:
            return []
        with tracker.scope("judge.batch"):
            if len(pending_request_ids) == len(requests):
                responses = run_batch_stage(self, judge_batch_client, stage, requests, desc="Judge (batch)")
            else:
                responses = run_batch_stage(self, judge_batch_client, stage, requests, desc="Judge (batch)",
                    account_request_ids=pending_request_ids)
        finalized: List[Dict[str, Any]] = []
        with progress_iter(self, by_id.items(), "Judge results") as progress_items:
            for request_id, item in progress_items:
                if committed(item):
                    continue
                response = responses.get(request_id)
                prepared = item["prepared_metric"]["prepared"]
                if response is None or response.status:
                    error = response.status if response else "No output row returned"
                    self._log(
                        f"[API ERROR] Batch judge failed for {item['query_id']}; "
                        f"no metric result recorded. Error: {truncate_error_message(error)}",
                        level="ERROR",
                    )
                    unit_id = item.get("unit_id", "unknown")
                    self._record_api_failure(
                        "batch_judge",
                        VertexBatchError(truncate_error_message(error)),
                        failure_duration_seconds=(
                            getattr(response, "duration_seconds", 0.0)
                            if response is not None else 0.0
                        ),
                        query_id=item["query_id"],
                        query_type=prepared["query_type"],
                        context_id=item["persona_id"],
                        unit_id=item.get("unit_id"),
                        dedupe_id=(
                            None
                            if getattr(response, "per_request_latency_available", False)
                            else self._batch_failure_dedupe_id(
                                judge_batch_client, stage, request_id
                            )
                        ),
                    )
                    failed_result = self._make_unscored_execution_result(item, error)
                    commit_refresh(item, failed_result)
                    finalized.append({"persona_id": item["persona_id"], "result": failed_result})
                    self._advance_query_progress(
                        item["query_id"],
                        context_id=item["persona_id"],
                    )
                    continue
                try:
                    result = self._run_api_call(
                        self.metrics_calculator.finalize_batch,
                        item["prepared_metric"],
                        response.content,
                    )
                    if "refresh_result" not in item:
                        self._record_query_usage(
                            f"{item['persona_id']}:{item.get('unit_id', 'unknown')}:{item['query_id']}",
                            {"judge": self._batch_response_usage(response, transport="batch")},
                        )
                except LLMAPIError as e:
                    self._log(
                        f"[API ERROR] Batch judge returned an unusable response for "
                        f"{item['query_id']}; no metric result recorded. Error: {truncate_error_message(e)}",
                        level="ERROR",
                    )
                    self._record_api_failure(
                        "batch_judge",
                        e,
                        query_id=item["query_id"],
                        query_type=prepared["query_type"],
                        context_id=item["persona_id"],
                        unit_id=item.get("unit_id"),
                    )
                    failed_result = self._make_unscored_execution_result(item, str(e))
                    commit_refresh(item, failed_result)
                    finalized.append({"persona_id": item["persona_id"], "result": failed_result})
                    self._advance_query_progress(
                        item["query_id"],
                        context_id=item["persona_id"],
                    )
                    continue
                result.query_time = item["query_time"]
                result.memory_construction_time = item["memory_construction_time"]
                result.retrieved_memories = item["retrieved_memories"]
                result.retrieved_count = item["retrieved_count"]
                self._attach_session_retrieval_quality(
                    result,
                    item.get("retrieval_quality"),
                )
                references = copy.deepcopy(item.get("artifact_references") or {})
                references["judge"] = self._batch_artifact_reference(
                    judge_batch_client, request_id
                )
                references["judge"]["prompt_sha256"] = self._artifact_content_hash(
                    prepared["judge_payload"]["prompt"]
                )
                references["judge"]["response_sha256"] = self._artifact_content_hash(
                    response.content
                )
                result.details["judge_fingerprint"] = self._judge_fingerprint()
                result.details["artifact_references"] = references
                execution_usage = copy.deepcopy(item.get("execution_usage") or {})
                execution_usage["judge"] = self._batch_response_usage(
                    response, transport="batch"
                )
                result.details["execution_usage"] = execution_usage
                if isinstance(item.get("planner"), dict):
                    result.details["planner"] = copy.deepcopy(item["planner"])
                commit_refresh(item, result)
                finalized.append({"persona_id": item["persona_id"], "result": result})
                self._advance_query_progress(
                    item["query_id"],
                    context_id=item["persona_id"],
                )
        return finalized

    def _make_unscored_execution_result(self, item: Dict[str, Any], judge_error: str) -> MetricResult:
        """Preserve a completed answer/retrieval when only the judge failed."""
        details: Dict[str, Any] = {
            "evaluation_status": "judge_failed",
            "judge_fingerprint": self._judge_fingerprint(),
            "judge_failure": {"error": truncate_error_message(judge_error)},
            "artifact_references": copy.deepcopy(item.get("artifact_references") or {}),
            "execution_usage": copy.deepcopy(item.get("execution_usage") or {}),
        }
        result = MetricResult(
            query_id=item["query_id"], query_type=item["prepared_metric"]["prepared"]["query_type"],
            score=None, is_correct=None, model_output=item.get("model_output", ""),
            expected_answer="\n".join(item.get("expected_answers", [])), question=item.get("question", ""),
            details=details, query_time=item.get("query_time", 0.0), memory_construction_time=item.get("memory_construction_time", 0.0),
            retrieved_memories=item.get("retrieved_memories", []), retrieved_count=item.get("retrieved_count", 0),
        )
        self._attach_session_retrieval_quality(result, item.get("retrieval_quality"))
        if isinstance(item.get("planner"), dict):
            result.details["planner"] = copy.deepcopy(item["planner"])
        return result

    def _build_report(
        self,
        start_time: datetime,
        end_time: datetime,
        duration: float,
    ) -> EvaluationReport:
        self._canonicalize_final_result_order()
        summary = self.aggregator.get_summary()
        if self.dataset_config.dataset_name == "medmemorybench":
            summary["paper_avg"] = _medmemorybench_paper_avg(summary)

        memory_build_summary = self._summarize_memory_builds()
        build_metrics = self._build_metrics_report()

        ledger_usage = self._ledger_usage_report()
        if self._is_memfolio_method():
            # MemFolio's logical accounting follows the same atomic
            # boundaries as its snapshots and final MetricResults. Legacy
            # ledgers and process-local failed attempts cannot override it.
            llm_usage = self._memfolio_committed_usage()
        elif ledger_usage:
            # Rows already committed to the logical ledger are authoritative;
            # the helper carries forward only tracker operations with no ledger
            # row yet.
            llm_usage = merge_usage_stats(
                ledger_usage,
            )
        else:
            llm_usage = merge_usage_stats(
                getattr(self, "_resumed_usage", {}) or {},
                get_usage_tracker().get_stats(),
            )
        stage_usage = self._stage_usage_report(llm_usage)
        retry_failure_duration = self._retry_failure_duration(llm_usage)
        historical_api_failed_query_ids = set()
        for failure in self._api_failures:
            if failure.get("query_id") is not None:
                historical_api_failed_query_ids.add(str(failure["query_id"]))
            historical_api_failed_query_ids.update(
                str(query_id) for query_id in failure.get("affected_query_ids", [])
            )
        expected_queries = self._expected_query_count()
        executed_queries = len(self.aggregator.results)
        scored_queries = sum(
            1 for result in self.aggregator.results
            if result.score is not None and result.is_correct is not None
        )
        final_failed_query_ids = {
            str(result.query_id)
            for result in self.aggregator.results
            if result.query_id is not None
            and isinstance(result.details, dict)
            and result.details.get("evaluation_status") in {"failed", "judge_failed"}
        }
        successful_final_query_ids = {
            str(result.query_id)
            for result in self.aggregator.results
            if result.query_id is not None
            and str(result.query_id) not in final_failed_query_ids
        }
        current_api_failed_query_ids = (
            historical_api_failed_query_ids - successful_final_query_ids
        ) | final_failed_query_ids
        operational_api_failures = (
            self._api_failures if self._is_memfolio_method() else []
        )
        retrieval_evaluated_queries = sum(
            1 for result in self.aggregator.results
            if isinstance(result.details.get("metric_groups"), dict)
            and RETRIEVAL_QUALITY_GROUP in result.details.get("metric_groups", {})
        )
        retrieval_only = getattr(self, "retrieval_only", False)
        current_invocation_seconds = max((end_time - start_time).total_seconds(), 0.0)
        calendar_elapsed_seconds = current_invocation_seconds
        checkpoint = getattr(self, "_checkpoint_manager", None)
        checkpoint_data = getattr(checkpoint, "_checkpoint", None)
        created_at = getattr(checkpoint_data, "created_at", None)
        if isinstance(created_at, str):
            try:
                calendar_elapsed_seconds = max(
                    (end_time - datetime.fromisoformat(created_at)).total_seconds(),
                    0.0,
                )
            except ValueError:
                pass
        evaluation_coverage = {
            "expected_queries": expected_queries,
            "scored_queries": scored_queries,
            "executed_queries": executed_queries,
            "unscored_queries": max(executed_queries - scored_queries, 0),
            "pending_queries": max(expected_queries - executed_queries, 0),
            "query_execution_coverage": executed_queries / expected_queries if expected_queries else 1.0,
            "retrieval_evaluation_queries": retrieval_evaluated_queries,
            "retrieval_evaluation_coverage": retrieval_evaluated_queries / expected_queries if expected_queries else 1.0,
            "omitted_queries": max(
                expected_queries
                - (executed_queries if retrieval_only else scored_queries),
                0,
            ),
            # Keep failures without a result, but clear superseded API events.
            "api_failed_queries": len(current_api_failed_query_ids),
            "failed_queries": len(final_failed_query_ids),
            "api_failure_events": len(self._api_failures),
            "coverage": (
                (executed_queries if retrieval_only else scored_queries)
                / expected_queries if expected_queries > 0 else 1.0
            ),
            "complete": (
                executed_queries == expected_queries
                if retrieval_only
                else scored_queries == expected_queries
            ),
            "evaluation_mode": (
                "retrieval_only" if retrieval_only else "answer"
            ),
            "answer_scoring_enabled": not retrieval_only,
        }

        report = EvaluationReport(
            method_name=self.method_config.method_name,
            model_name=self.method_config.model.name,
            dataset_name=self.dataset_config.dataset_name,
            start_time=start_time.isoformat(),
            end_time=end_time.isoformat(),
            duration_seconds=duration,
            summary=summary,
            detailed_results=self.aggregator.get_detailed_results(),
            config={
                "method_config": sanitize_behavior_config(self.method_config.raw_config, drop_keys=False),
                "dataset_config": self.dataset_config.raw_config,
                "judge_config": judge_configuration_snapshot(
                    getattr(self, "resolved_judge_model", None)
                    or resolve_judge_model_config(getattr(self, "method_config", None), get_api_config())
                ),
                "dry_run": self.dry_run,
                "prompt_protocol": self.prompt_protocol,
            },
            metadata={
                "prompt_protocol": self.prompt_protocol,
                "query_type_aware_prompting": self.prompt_protocol == "type_aware",
                "evaluation_mode": self.dataset_config.evaluation_mode,
                "evaluation_interval": self.dataset_config.evaluation_interval,
                "total_personas": len(self.result_collector.get_context_ids()),
                "memory_build_summary": memory_build_summary,
                "build_metrics": build_metrics,
                "memory_size": build_metrics["memory_size"],
                "feature_configuration": build_metrics["feature_configuration"],
                "llm_usage": llm_usage,
                "timing_semantics": {
                    "logical_execution_seconds": float(duration),
                    "cumulative_active_invocation_seconds": float(duration),
                    "current_invocation_seconds": float(current_invocation_seconds),
                    "calendar_elapsed_seconds": float(calendar_elapsed_seconds),
                    "committed_memory_build_seconds": float(
                        (build_metrics.get("totals") or {}).get(
                            "wall_time_seconds", 0.0
                        ) or 0.0
                    ),
                    "committed_memory_build_scope": (
                        "sum of completed unit snapshot telemetry; excludes failed "
                        "uncommitted MemFolio unit attempts"
                    ),
                    "active_runtime_scope": (
                        "elapsed evaluator runtime across invocations, including "
                        "work later repeated after an interrupted atomic action"
                    ),
                },
                "stage_usage": stage_usage,
                "evaluation_coverage": evaluation_coverage,
                "api_failures": self._api_failures,
                "operational_api_failures": operational_api_failures,
                "api_failure_duration_seconds": retry_failure_duration,
                "operational_api_failure_duration_seconds": getattr(
                    self, "_api_failure_duration_seconds", 0.0
                ),
                "embedding_reindex": {
                    "enabled": getattr(self, "reindex_embedding", False),
                    "source_snapshots_immutable": True,
                    "records": copy.deepcopy(self._embedding_reindex_records),
                },
            }
        )

        return report

    def _persist_memory_build_checkpoint(self, start_time: datetime) -> None:
        """Preserve completed memory telemetry when a later stage aborts the run."""
        build_logs = self._combined_memory_build_logs()
        if (
            getattr(self, "_memory_build_checkpoint_saved", False)
            or self.execution_stage == "query"
            or not build_logs
        ):
            return
        end_time = datetime.now()
        report = self._build_report(
            start_time,
            end_time,
            (end_time - start_time).total_seconds(),
        )
        report.metadata["memory_build_artifact_status"] = "checkpoint"
        _, memory_build_path, _ = self.result_collector.save_reports(
            report=report,
            output_dir=self.output_dir,
            memory_build_logs=build_logs,
            include_result=False,
            include_memory_build=True,
            include_query_answer=False,
            include_api_failures=False,
            use_method_subdir=not getattr(self, "run_scoped_output", False),
            artifact_prefix=(
                f"medmemorybench_{self.output_dir.name}"
                if getattr(self, "run_scoped_output", False) else None
            ),
        )
        self._memory_build_checkpoint_saved = True
        self._log(
            f"Memory build checkpoint saved to: {memory_build_path}",
            terminal=False,
        )

    def _generate_report(
        self,
        start_time: datetime,
        end_time: datetime,
        duration: float,
    ) -> EvaluationReport:
        report = self._build_report(start_time, end_time, duration)
        execution_stage = getattr(self, "execution_stage", "all")
        memory_build_logs = self._combined_memory_build_logs()
        result_path, memory_build_path, query_answer_path = self.result_collector.save_reports(
            report=report,
            output_dir=self.output_dir,
            memory_build_logs=memory_build_logs,
            include_result=execution_stage in {"all", "query"},
            include_memory_build=(
                execution_stage in {"all", "memory"}
                or (execution_stage == "query" and bool(memory_build_logs))
            ),
            include_query_answer=execution_stage in {"all", "query"},
            include_api_failures=True,
            use_method_subdir=not getattr(self, "run_scoped_output", False),
            artifact_prefix=(
                f"medmemorybench_{self.output_dir.name}"
                if getattr(self, "run_scoped_output", False) else None
            ),
        )
        # Keep the full result journal available through the outer run commit;
        # its rows remain the authoritative recovery source until then.
        checkpoint = getattr(self, "_checkpoint_manager", None)
        if checkpoint is not None and checkpoint._checkpoint is not None:
            checkpoint._checkpoint.finalization = {
                "version": 1,
                "state": "ARTIFACTS_PUBLISHED",
                "artifact_manifest": "artifact_manifest.json",
            }
            checkpoint.save()

        if result_path is not None:
            self._log(f"Results saved to: {result_path}", terminal=False)
        if memory_build_path is not None:
            self._log(
                f"Memory build details saved to: {memory_build_path}",
                terminal=False,
            )
        if query_answer_path is not None:
            self._log(
                f"Query answer details saved to: {query_answer_path}",
                terminal=False,
            )
        if self.result_collector.last_api_failure_path is not None:
            self._log(
                f"API failure details saved separately to: "
                f"{self.result_collector.last_api_failure_path}"
            )

        return report

    def _retry_failure_duration(self, llm_usage: Dict[str, Any]) -> float:
        """Return recovered retry time plus terminal API failure time."""
        recovered_retry_duration = float(
            llm_usage.get("total", {}).get("failure_duration_seconds", 0.0) or 0.0
        )
        if self._uses_final_result_query_checkpoint():
            # Committed query failures carry their own retry duration in the
            # result row. Memory attempts without a unit commit are operational
            # failures and must not enter logical query usage.
            return recovered_retry_duration
        manager = getattr(self, "_checkpoint_manager", None)
        if manager is not None and getattr(manager, "get_usage_ledger", lambda: [])():
            # Terminal failures are ledger rows as well as failure-journal
            # entries.  The ledger is authoritative, so adding the in-memory
            # failure scalar here would count those durations twice.
            return recovered_retry_duration
        return recovered_retry_duration + self._api_failure_duration_seconds

    def _expected_query_count(self) -> int:
        """Return coverage denominator for the units selected by this run."""
        units = self._get_evaluation_units()
        if getattr(self, "append", False) and self._append_target_index is not None:
            units = units[: self._append_target_index + 1]
            return sum(len(unit.queries_to_evaluate) for unit in units)
        if self.execution_stage == "query" and self._memory_unit_ids is not None:
            units = [unit for unit in units if unit.unit_id in self._memory_unit_ids]
        return sum(len(unit.queries_to_evaluate) for unit in units)

    def _summarize_memory_builds(self) -> Dict[str, Any]:
        build_logs = self._combined_memory_build_logs()
        if not build_logs:
            return {"total_builds": 0}

        total_units = len(build_logs)

        total_sessions = sum(
            log.get("session_count", 0)
            for log in build_logs
        )

        # New structure: sum time from each unit's total_time
        total_time = sum(
            log.get("total_time", 0)
            for log in build_logs
        )

        # Count total passages from session_builds
        total_passages = sum(
            log.get("total_passages", 0)
            for log in build_logs
        )

        # Count memory entries from session builds
        total_memory_entries = 0
        methods = {}

        for log in build_logs:
            session_builds = log.get("session_builds", [])
            for sb in session_builds:
                build_result = sb.get("build_result", {})
                total_memory_entries += len(build_result.get("memory_entries", []))

                method = build_result.get("method", "unknown")
                if method not in methods:
                    methods[method] = {"count": 0, "time_cost": 0, "passages": 0}
                methods[method]["count"] += 1
                methods[method]["time_cost"] += build_result.get("time_cost", 0)
                methods[method]["passages"] += len(build_result.get("all_passages", []))

        return {
            "total_units": total_units,
            "total_sessions": total_sessions,
            "total_time": total_time,
            "avg_time_per_session": total_time / total_sessions if total_sessions > 0 else 0,
            "total_passages": total_passages,
            "total_memory_entries": total_memory_entries,
            "by_method": methods,
        }


@register_evaluator("medmemorybench")
def evaluate_medmemorybench(
    method_config: MethodConfig,
    dataset_config: DatasetConfig,
    output_dir: Path,
    dry_run: bool = False,
    verbose: bool = True,
    logger: Optional[logging.Logger] = None,
    resume: bool = False,
    force_resume: bool = False,
    refresh_judge: bool = False,
    execution_stage: str = "all",
    retrieval_only: bool = False,
    reindex_embedding: bool = False,
    memory_run: Optional[str] = None,
    append: bool = False,
    append_persona: Optional[int] = None,
    append_unit: Optional[int] = None,
    memory_source_run_dir: Optional[Path] = None,
    memory_run_explicit: bool = False,
    run_scoped_output: bool = False,
    batch_api: bool = False,
    batch_gcs_uri: Optional[str] = None,
    batch_wait: bool = False,
    workers: int = 1,
    query_workers: int = 5,
    **kwargs
) -> EvaluationReport:
    """MedMemoryBench evaluation entry point."""
    evaluator = MedMemoryBenchEvaluator(
        method_config=method_config,
        dataset_config=dataset_config,
        output_dir=output_dir,
        dry_run=dry_run,
        verbose=verbose,
        logger=logger,
        resume=resume,
        force_resume=force_resume,
        refresh_judge=refresh_judge,
        execution_stage=execution_stage,
        retrieval_only=retrieval_only,
        reindex_embedding=reindex_embedding,
        memory_run=memory_run,
        append=append,
        append_persona=append_persona,
        append_unit=append_unit,
        memory_source_run_dir=memory_source_run_dir,
        memory_run_explicit=memory_run_explicit,
        run_scoped_output=run_scoped_output,
        batch_api=batch_api,
        batch_gcs_uri=batch_gcs_uri,
        batch_wait=batch_wait,
        workers=workers,
        query_workers=query_workers,
    )
    return evaluator.evaluate()
