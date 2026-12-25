import os
import json
import sys
import subprocess
import hashlib
from src.method_identity import normalize_method_name
import logging
import re
from dataclasses import asdict, is_dataclass
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Optional, Callable, Dict, Any, List, Tuple

from src.config import (
    MethodConfig,
    DatasetConfig,
    ConfigLoader,
    PROJECT_ROOT,
    get_api_config,
    resolve_judge_model_config,
    judge_configuration_snapshot,
)
from src.result import EvaluationReport, ResultCollector
from utils.llm_client import (
    is_batch_provider,
    is_google_ai_studio_provider,
    is_vertex_batch_provider,
)
from utils.logger import get_eval_logger, format_limited_traceback, truncate_error_message
from utils.json_artifacts import dump_json_artifact
from utils.vertex_batch import VertexBatchPending


# {dataset_name: evaluate_function}
DATASET_EVALUATOR_REGISTRY: Dict[str, Callable] = {}


def _locomo_batch_stage_capabilities(
    method_config, dataset_config, execution_stage: str, retrieval_only: bool,
    resolved_judge_model,
) -> Dict[str, bool]:
    """Return Batch-capable Native-Unified LoCoMo stages that can execute."""
    evaluation = (getattr(dataset_config, "raw_config", {}) or {}).get("evaluation", {}) or {}
    native_unified = (
        getattr(dataset_config, "dataset_name", "").lower() == "locomo"
        and evaluation.get("locomo_protocol") == "official_shared_reader"
    )
    if not native_unified:
        return {
            "native_unified": False,
            "retrieval_preparation": False,
            "reader": False,
            "judge": False,
        }
    query_model = getattr(method_config, "query_model", None) or method_config.model
    query_active = native_unified and execution_stage != "memory"
    scored_query = query_active and not retrieval_only
    retrieval_config = getattr(method_config, "retrieval_config", {}) or {}
    method_name = str(getattr(method_config, "method_name", "")).lower()
    has_retrieval_preparation = (
        (method_name == "memfolio" and retrieval_config.get("planner_mode") == "query_compiler")
    )
    query_transport_capable = bool(
        query_model.batch and is_batch_provider(query_model.provider)
    )
    query_role_batch_capable = bool(
        query_transport_capable
        and getattr(query_model, "think", None) is None
        and getattr(query_model, "nim_thinking_enabled", None) is None
        and getattr(query_model, "nim_reasoning_budget", None) is None
    )
    judge_role_batch_capable = bool(
        resolved_judge_model.batch
        and is_batch_provider(resolved_judge_model.provider)
        and getattr(resolved_judge_model, "think", None) is None
        and getattr(resolved_judge_model, "nim_thinking_enabled", None) is None
        and getattr(resolved_judge_model, "nim_reasoning_budget", None) is None
    )
    return {
        "native_unified": native_unified,
        "retrieval_preparation": bool(query_active and has_retrieval_preparation and query_transport_capable),
        "reader": bool(scored_query and query_role_batch_capable),
        "judge": bool(scored_query and judge_role_batch_capable),
    }


def register_evaluator(dataset_name: str):
    """
    Example:
        @register_evaluator("medmemorybench")
        def evaluate_medmemorybench(method_config, dataset_config, **kwargs):
            ...
    """
    def decorator(func: Callable):
        DATASET_EVALUATOR_REGISTRY[dataset_name.lower()] = func
        return func
    return decorator


class Evaluator:

    @staticmethod
    def _read_valid_medmemorybench_artifact_manifest(
        run_dir: Path,
        execution_stage: str,
    ) -> Dict[str, Any]:
        """Verify a deterministic artifact set against its published hashes."""
        manifest_path = run_dir / "artifact_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("MedMemoryBench artifact manifest is missing or invalid") from exc
        entries = manifest.get("artifacts")
        if manifest.get("status") != "published" or not isinstance(entries, list):
            raise RuntimeError("MedMemoryBench artifact manifest is incomplete")
        roles = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise RuntimeError("MedMemoryBench artifact entry is invalid")
            name = entry.get("filename")
            role = entry.get("role")
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or not isinstance(role, str)
                or role in roles
            ):
                raise RuntimeError("MedMemoryBench artifact identity is invalid")
            path = run_dir / name
            raw = path.read_bytes()
            if len(raw) != entry.get("bytes") or hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
                raise RuntimeError(f"MedMemoryBench artifact hash mismatch: {name}")
            roles.add(role)
        required = {"memory_build"} if execution_stage == "memory" else {"result", "query_answer"}
        if execution_stage == "all":
            required.add("memory_build")
        if not required.issubset(roles):
            raise RuntimeError("MedMemoryBench final artifact set is incomplete")
        return manifest

    def _validate_medmemorybench_artifacts(self) -> Dict[str, Any]:
        """Verify the complete deterministic artifact set before run commit."""
        return self._read_valid_medmemorybench_artifact_manifest(
            self.output_dir,
            self.execution_stage,
        )

    @staticmethod
    def _has_valid_medmemorybench_completion(
        run_dir: Path,
        run_config: Dict[str, Any],
        checkpoint: Dict[str, Any],
    ) -> bool:
        """Return whether the outer run, checkpoint, and receipt all committed."""
        finalization = checkpoint.get("finalization")
        if (
            checkpoint.get("status") != "completed"
            or not isinstance(finalization, dict)
            or finalization.get("state") != "COMPLETE"
        ):
            return False
        try:
            stage = (run_config.get("execution") or {}).get("stage", "all")
            Evaluator._read_valid_medmemorybench_artifact_manifest(run_dir, stage)
            manifest_path = run_dir / "artifact_manifest.json"
            manifest_bytes = manifest_path.read_bytes()
            method_name = (
                run_config["method_config"]["method_name"]
                .replace("/", "-").replace("\\", "-")
            )
            model_name = (
                run_config["method_config"]["model"]["name"]
                .replace("/", "-").replace("\\", "-")
            )
            checkpoint_path = (
                run_dir / "checkpoints" / "medmemorybench"
                / f"{method_name}_{model_name}" / "checkpoint.json"
            )
            receipt = json.loads(
                checkpoint_path.with_name("completion_receipt.json").read_text(
                    encoding="utf-8"
                )
            )
            usage_path = checkpoint_path.with_name("usage_ledger.jsonl")
            usage_hash = (
                hashlib.sha256(usage_path.read_bytes()).hexdigest()
                if usage_path.exists() else ""
            )
            return bool(
                receipt.get("status") == "completed"
                and receipt.get("checkpoint_id") == checkpoint.get("checkpoint_id")
                and receipt.get("result_count") == checkpoint.get("completed_query_count")
                and receipt.get("finalization") == finalization
                and receipt.get("usage_ledger_sha256") == usage_hash
                and receipt.get("artifact_manifest_sha256")
                == hashlib.sha256(manifest_bytes).hexdigest()
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError):
            return False

    def _complete_medmemorybench_checkpoint(self) -> None:
        from benchmarks.medmemorybench.checkpoint import MedMemoryBenchCheckpointManager

        manager = MedMemoryBenchCheckpointManager(
            self.method_config.method_name,
            self.method_config.model.name,
            self.output_dir / "checkpoints",
        )
        if manager.load() is None:
            return
        manager.mark_completed()
        manifest_bytes = (self.output_dir / "artifact_manifest.json").read_bytes()
        manager.write_completion_receipt(hashlib.sha256(manifest_bytes).hexdigest())

    def _mark_medmemorybench_artifacts_published(self) -> None:
        """Persist the inner publication boundary before outer run commit."""
        from benchmarks.medmemorybench.checkpoint import MedMemoryBenchCheckpointManager

        manager = MedMemoryBenchCheckpointManager(
            self.method_config.method_name,
            self.method_config.model.name,
            self.output_dir / "checkpoints",
        )
        if manager.load() is None:
            return
        manifest = self.output_dir / "artifact_manifest.json"
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else ""
        manager.mark_artifacts_published(digest)

    def __init__(
        self,
        method_config: MethodConfig,
        dataset_config: DatasetConfig,
        output_dir: Optional[Path] = None,
        dry_run: bool = False,
        verbose: bool = True,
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
        method_config_name: Optional[str] = None,
        dataset_config_name: Optional[str] = None,
        method_config_path: Optional[Path] = None,
        dataset_config_path: Optional[Path] = None,
        config_inference: Optional[Dict[str, Any]] = None,
        memory_source_run_dir: Optional[Path] = None,
        batch_api: bool = False,
        batch_gcs_uri: Optional[str] = None,
        batch_wait: bool = False,
        batch_mode: str = "combined",
        workers: int = 1,
        query_workers: int = 5,
    ):
        self.method_config = method_config
        self.dataset_config = dataset_config
        self.dry_run = dry_run
        self.verbose = verbose
        self.resume = resume
        self.force_resume = force_resume
        self.refresh_judge = bool(refresh_judge)
        if self.refresh_judge and (not resume or dataset_config.dataset_name.lower() != "medmemorybench"
                                   or execution_stage == "memory" or retrieval_only or dry_run
                                   or dataset_config.evaluation_mode != "independent"):
            raise ValueError("--refresh-judge requires --resume and a scored MedMemoryBench evaluation")
        self.execution_stage = execution_stage
        self.retrieval_only = bool(retrieval_only)
        if self.retrieval_only and self.execution_stage != "query":
            raise ValueError("retrieval_only requires execution_stage='query'")
        self.reindex_embedding = bool(reindex_embedding)
        if self.reindex_embedding and self.execution_stage != "query":
            raise ValueError("reindex_embedding requires execution_stage='query'")
        if self.reindex_embedding:
            from src.agent import AgentManager

            if not AgentManager.supports_configured_embedding_reindex(method_config):
                raise ValueError(
                    f"{method_config.method_name} does not support embedding reindexing"
                )
        self.memory_run = memory_run
        self.memory_run_explicit = memory_run is not None
        self.append = bool(append)
        self.append_persona = append_persona
        self.append_unit = append_unit
        self.method_config_name = method_config_name
        self.dataset_config_name = dataset_config_name
        self.method_config_path = method_config_path
        self.dataset_config_path = dataset_config_path
        self.config_inference = (
            self._redact_secrets(dict(config_inference))
            if config_inference
            else None
        )
        self.resolved_judge_model = resolve_judge_model_config(method_config, get_api_config())
        judge_provider = self.resolved_judge_model.provider
        locomo_batch_stages = _locomo_batch_stage_capabilities(
            method_config, dataset_config, self.execution_stage, self.retrieval_only,
            self.resolved_judge_model,
        )
        native_unified_reader = locomo_batch_stages["native_unified"]
        self.cli_batch_api = bool(batch_api)
        if batch_mode not in {"combined", "sequential"}:
            raise ValueError(f"Invalid batch mode: {batch_mode}")
        if batch_api and batch_mode == "sequential" and not batch_wait:
            raise ValueError("--batch-mode sequential requires --batch-wait")
        self.batch_mode = batch_mode if batch_api else "combined"
        build_model = method_config.memorize_model or method_config.model
        self.query_batch_enabled = bool(
            batch_api and method_config.model.batch
            and is_batch_provider(method_config.model.provider)
            and self.execution_stage != "memory" and not self.retrieval_only
        )
        if native_unified_reader:
            # The method query model powers the common reader. Count that
            # answer call once, through the Native-Unified reader stage.
            self.query_batch_enabled = False
        self.memorize_batch_enabled = bool(
            batch_api and build_model.batch and is_batch_provider(build_model.provider)
            and self.execution_stage != "query"
        )
        self.judge_batch_enabled = bool(
            batch_api and self.resolved_judge_model.batch
            and is_batch_provider(judge_provider)
            and dataset_config.dataset_name.lower() == "medmemorybench"
            and self.execution_stage != "memory" and not self.retrieval_only
        )
        from src.agent import AgentManager
        query_batch_stage = (
            self.query_batch_enabled
            and AgentManager.supports_configured_batch_queries(method_config)
        )
        build_batch_stage = (
            self.memorize_batch_enabled
            and AgentManager.supports_configured_batch_build(method_config)
        )
        method_batch_supported = is_batch_provider(method_config.model.provider)
        native_reader_batch_supported = locomo_batch_stages["reader"]
        native_judge_batch_supported = locomo_batch_stages["judge"]
        native_retrieval_batch_supported = locomo_batch_stages["retrieval_preparation"]
        judge_batch_supported = self.judge_batch_enabled
        self._ai_studio_batch_skipped = bool(
            batch_api and is_google_ai_studio_provider(method_config.model.provider)
        )
        self._method_batch_skipped = bool(batch_api and not method_batch_supported)
        self.batch_api = bool(
            query_batch_stage or self.judge_batch_enabled or build_batch_stage
            or (batch_api and (
                native_reader_batch_supported or native_judge_batch_supported
                or native_retrieval_batch_supported
            ))
        )
        uses_vertex_batch = (
            query_batch_stage and is_vertex_batch_provider(method_config.model.provider)
        ) or (
            build_batch_stage and is_vertex_batch_provider(build_model.provider)
        ) or (
            judge_batch_supported and is_vertex_batch_provider(judge_provider)
        ) or (
            native_reader_batch_supported and is_vertex_batch_provider(method_config.model.provider)
        ) or (
            native_judge_batch_supported and is_vertex_batch_provider(self.resolved_judge_model.provider)
        ) or (
            native_retrieval_batch_supported and is_vertex_batch_provider(method_config.model.provider)
        )
        configured_batch_gcs_uri = batch_gcs_uri or os.environ.get(
            "GOOGLE_BATCH_GCS_URI"
        )
        self.requested_batch_gcs_uri = configured_batch_gcs_uri
        self._batch_gcs_skipped = bool(
            self.batch_api and configured_batch_gcs_uri and not uses_vertex_batch
        )
        self.batch_gcs_uri = (
            configured_batch_gcs_uri
            if self.batch_api and uses_vertex_batch
            else None
        )
        self.batch_wait = batch_wait if self.batch_api else False
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if query_workers < 1:
            raise ValueError("query_workers must be at least 1")
        self.workers = workers
        self.query_workers = 1 if self.batch_api and self.batch_mode == "sequential" else query_workers
        if self.query_workers != query_workers:
            print("[Batch] Sequential mode limits query preparation to one worker.")

        self.base_output_dir = output_dir or (PROJECT_ROOT / "outputs")
        self.base_output_dir.mkdir(parents=True, exist_ok=True)
        safe_method = method_config.method_name.replace("/", "-").replace("\\", "-")
        safe_model = method_config.model.name.replace("/", "-").replace("\\", "-")
        self.experiment_dir = self.base_output_dir / f"{safe_method}_{safe_model}"
        legacy_experiment = self.base_output_dir / f"event_state_{safe_model}"
        if resume and legacy_experiment.is_dir() and not self.experiment_dir.exists():
            raise ValueError(
                "Only a legacy run was found. Resume with its original code version or use "
                "--stage query --memory-run TIMESTAMP to query a compatible snapshot."
            )
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.memory_source_run_dir = self._resolve_memory_source_run_dir(
            memory_source_run_dir
        )
        self.run_container_dir = (
            self.memory_source_run_dir / "query_runs"
            if self.memory_source_run_dir is not None
            else self.experiment_dir
        )
        self.run_container_dir.mkdir(parents=True, exist_ok=True)
        self.run_started_at = datetime.now()
        self._selected_run_config: Dict[str, Any] = {}
        self.run_id, self.output_dir = self._select_run_directory()
        if resume and (self._selected_run_config.get("method_config") or {}).get("method_name") == "event_state":
            raise ValueError(
                "This legacy run requires its original code version to resume. "
                "Use --stage query --memory-run TIMESTAMP to query a compatible snapshot "
                "or scripts/migrate_memfolio_snapshot.py to create a validated copy."
            )
        self._validate_pending_judge_refresh()
        if self._selected_run_config.get("started_at"):
            try:
                self.run_started_at = datetime.fromisoformat(
                    self._selected_run_config["started_at"]
                )
            except (TypeError, ValueError):
                pass
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = get_eval_logger(
            method_config.method_name,
            dataset_config.dataset_name,
            log_dir=self.output_dir,
            log_filename="evaluation.log",
        )

        self.result_collector = ResultCollector()
        self._write_run_config(status="running", append_invocation=True)

    @staticmethod
    def _redact_secrets(value: Any) -> Any:
        from utils.credentials import sanitize_behavior_config
        return sanitize_behavior_config(value, drop_keys=False)

    def _config_value(self, value: Any) -> Any:
        if is_dataclass(value):
            value = asdict(value)
        return self._redact_secrets(value)

    def _method_config_snapshot(self) -> Dict[str, Any]:
        """Capture source settings plus the kwargs actually sent to the adapter."""
        from src.agent import AgentManager

        method_key, init_params = AgentManager.resolve_effective_init_params(
            self.method_config,
            self.dataset_config,
            batch_api=self.memorize_batch_enabled,
            batch_gcs_uri=self.batch_gcs_uri,
            batch_wait=self.batch_wait,
            batch_manifest_dir=self.output_dir / "batch",
            query_only=self.execution_stage == "query",
            workers=self.workers,
        )
        snapshot = self._config_value(self.method_config)
        resolved_params = self._config_value(init_params)
        snapshot["effective_agent"] = {
            "adapter": method_key,
            "constructor_params": resolved_params,
        }

        agent_params = snapshot.get("agent_params")
        derived_agent_params = {
            **snapshot.get("build_config", {}),
            **snapshot.get("retrieval_config", {}),
        }
        if agent_params == derived_agent_params:
            # The two scoped configurations remain independently auditable.
            snapshot.pop("agent_params", None)
        return snapshot

    def _judge_configuration(self=None) -> Dict[str, Any]:
        """Persist only evaluation settings that affect judge behavior."""
        judge = getattr(self, "resolved_judge_model", None)
        return judge_configuration_snapshot(judge or resolve_judge_model_config(None, get_api_config()))

    def _new_run_id(self) -> str:
        base = self.run_started_at.strftime("%Y%m%d_%H%M%S")
        candidate = base
        counter = 2
        while (self.run_container_dir / candidate).exists():
            candidate = f"{base}_{counter}"
            counter += 1
        return candidate

    def _resolve_memory_source_run_dir(
        self,
        configured_source: Optional[Path],
    ) -> Optional[Path]:
        """Resolve and validate the parent memory run for an explicit query."""
        if not self.memory_run or (self.execution_stage != "query" and not self.append):
            return None
        if self.memory_run == "legacy":
            if self.append:
                raise ValueError("--append cannot use the legacy memory layout")
            return None

        source_run = (
            Path(configured_source).resolve()
            if configured_source is not None
            else (self.experiment_dir / self.memory_run).resolve()
        )
        if source_run.name != self.memory_run:
            raise ValueError(
                "Memory source directory does not match --memory-run: "
                f"{source_run}"
            )

        dataset_config = getattr(self, "dataset_config", None)
        native_unified = bool(
            dataset_config is not None
            and dataset_config.dataset_name.lower() == "locomo"
            and dataset_config.raw_config.get("evaluation", {}).get("locomo_protocol") == "official_shared_reader"
        )
        if native_unified:
            snapshot_manifest = source_run / "native_unified_memory_manifest.json"
            if not snapshot_manifest.is_file():
                raise FileNotFoundError(
                    f"Native-Unified memory snapshot manifest not found for run '{self.memory_run}': {snapshot_manifest}"
                )
            # The protocol evaluator verifies its source/build identity after
            # loading the canonical LoCoMo source; generic manifests cannot.
            return source_run

        manifest_path = source_run / "memory" / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Memory manifest not found for run '{self.memory_run}': "
                f"{manifest_path}"
            ) from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Cannot read memory manifest {manifest_path}: {truncate_error_message(exc)}"
            ) from exc

        from benchmarks.medmemorybench.checkpoint import (
            compute_config_hash,
            is_supported_memory_manifest,
            is_manifest_query_compatible,
            is_manifest_build_compatible,
        )

        if self.execution_stage == "query":
            compatibility_kwargs = (
                {"allow_embedding_reindex": True}
                if getattr(self, "reindex_embedding", False)
                else {}
            )
            config_compatible = is_manifest_query_compatible(
                manifest,
                self.method_config,
                self.dataset_config,
                manifest_path,
                **compatibility_kwargs,
            )
        else:
            config_compatible = is_manifest_build_compatible(
                manifest,
                compute_config_hash(self.method_config, self.dataset_config),
                manifest_path,
            )

        allow_building_memfolio_query = (
            self.execution_stage == "query"
            and self.method_config.method_name.lower() == "memfolio"
            and self.dataset_config.dataset_name.lower() in {"locomo", "medmemorybench"}
        )
        compatible = (
            is_supported_memory_manifest(manifest)
            and manifest.get("status") in (
                {"complete", "building"}
                if self.append or allow_building_memfolio_query
                else {"complete"}
            )
            and normalize_method_name(manifest.get("method_name")) == normalize_method_name(self.method_config.method_name)
            and config_compatible
        )
        if not compatible:
            raise ValueError(
                f"Memory run '{self.memory_run}' is unavailable or incompatible "
                "with the selected method and dataset configuration"
            )
        return source_run

    def _resume_identity(self) -> Dict[str, Any]:
        """Return the configuration fields that must agree for a safe resume."""
        identity = {
            "method_config_name": self.method_config_name,
            "dataset_config_name": self.dataset_config_name,
            "api_config": self._config_value(get_api_config()),
            "stage": self.execution_stage,
            "retrieval_only": self.retrieval_only,
            "reindex_embedding": self.reindex_embedding,
            "append": self.append,
            "append_persona": self.append_persona,
            "append_unit": self.append_unit,
            "dry_run": self.dry_run,
            "memory_run": self.memory_run,
            "batch_api": self.batch_api,
            **({"batch_mode": self.batch_mode} if self.batch_mode != "combined" else {}),
            "batch_gcs_uri": self.batch_gcs_uri,
            "resume_identity_version": 2,
        }
        build_model = self.method_config.memorize_model or self.method_config.model
        permissions = (
            self.method_config.model.batch,
            build_model.batch,
            self.resolved_judge_model.batch,
        )
        native_unified_locomo = (
            self.dataset_config.dataset_name.lower() == "locomo"
            and self.dataset_config.raw_config.get("evaluation", {}).get("locomo_protocol") == "official_shared_reader"
        )
        if permissions != (True, True, True) and not native_unified_locomo:
            identity["batch_permissions"] = {
                "query": permissions[0],
                "memorize": permissions[1],
                "judge": permissions[2],
            }
        if self.execution_stage != "memory" and self.dataset_config.dataset_name.lower() == "medmemorybench":
            judge_identity = self._judge_configuration()
            judge_identity.pop("local_cache", None)
            if judge_identity.get("batch") is True:
                judge_identity.pop("batch")  # Keep legacy default-true identity.
            identity["judge_configuration"] = judge_identity
        if self.execution_stage == "query":
            from benchmarks.medmemorybench.checkpoint import compute_query_config_hash

            # Query resumes must not be invalidated by build-only YAML edits.
            identity["query_config_hash"] = compute_query_config_hash(
                self.method_config, self.dataset_config
            )
            if (
                self.dataset_config.dataset_name.lower() == "locomo"
                and self.dataset_config.raw_config.get("evaluation", {}).get("locomo_protocol") == "official_shared_reader"
            ):
                def semantic_transport_free(value):
                    if isinstance(value, dict):
                        return {key: semantic_transport_free(item) for key, item in value.items() if key not in {"batch", "local_cache"}}
                    if isinstance(value, list):
                        return [semantic_transport_free(item) for item in value]
                    return value
                identity["native_unified_reader_judge"] = semantic_transport_free({
                    "reader_role": "method query_model",
                    "reader": self._config_value(self.method_config.query_model or self.method_config.model),
                    "judge_role": "resolved method judge_model",
                    "judge": self._config_value(self.resolved_judge_model),
                })
        else:
            method_identity = self._config_value(self.method_config)
            for section in (method_identity, method_identity.get("raw_config", {})):
                if not isinstance(section, dict):
                    continue
                for role in ("model", "query_model", "memorize_model", "judge_model"):
                    model = section.get(role)
                    if isinstance(model, dict):
                        model.pop("local_cache", None)
                    if isinstance(model, dict) and (
                        model.get("batch") is True or native_unified_locomo
                    ):
                        model.pop("batch")
            if self.execution_stage == "memory":
                method_identity.pop("judge_model", None)
                if isinstance(method_identity.get("raw_config"), dict):
                    method_identity["raw_config"].pop("judge_model", None)
            identity["method_config"] = method_identity
            dataset_identity = self._config_value(self.dataset_config)
            identity["dataset_config"] = dataset_identity
        return identity

    @staticmethod
    def _identity_hash(identity: Dict[str, Any]) -> str:
        encoded = json.dumps(
            identity,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        import hashlib
        return hashlib.sha256(encoded).hexdigest()

    def _resume_run_candidates(self) -> List[Path]:
        candidates = []
        completed_candidates = []
        for path in self.run_container_dir.iterdir():
            config_path = path / "run_config.json"
            if not path.is_dir() or not config_path.exists():
                continue
            try:
                payload = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            completed = payload.get("status") == "complete"
            if completed:
                if self.dataset_config.dataset_name.lower() != "medmemorybench":
                    continue
                method = self.method_config.method_name.replace("/", "-").replace("\\", "-")
                model = self.method_config.model.name.replace("/", "-").replace("\\", "-")
                checkpoint = path / "checkpoints" / "medmemorybench" / f"{method}_{model}" / "checkpoint.json"
                if not checkpoint.is_file():
                    continue
                # A fully committed run is not a resume candidate. If its
                # receipt or artifact set is missing/stale, resume the
                # completed checkpoint to republish and finish the receipt.
                try:
                    checkpoint_payload = json.loads(checkpoint.read_text(encoding="utf-8"))
                    if self._has_valid_medmemorybench_completion(
                        path, payload, checkpoint_payload
                    ):
                        continue
                except (OSError, json.JSONDecodeError, AttributeError):
                    continue
            expected_hash = self._identity_hash(self._resume_identity())
            matches = payload.get("resume_identity_hash") == expected_hash
            if not matches and payload.get("resume_identity_version") != 2:
                matches = self._legacy_resume_semantics_match(payload)
            if not matches and self.resume and getattr(self, "refresh_judge", False):
                matches = self._judge_refresh_resume_compatible(payload)
            if (
                not matches
                and self.force_resume
                and not getattr(self, "refresh_judge", False)
            ):
                matches = (
                    payload.get("method_config_name") == self.method_config_name
                    and payload.get("dataset_config_name") == self.dataset_config_name
                    and payload.get("execution", {}).get("stage") == self.execution_stage
                )
            if not matches:
                continue
            (completed_candidates if completed else candidates).append(path)
        return (
            sorted(candidates, key=lambda path: path.name, reverse=True)
            + sorted(completed_candidates, key=lambda path: path.name, reverse=True)
        )

    def _judge_refresh_resume_compatible(self, payload: Dict[str, Any]) -> bool:
        from benchmarks.medmemorybench.checkpoint import judge_refresh_configs_compatible
        return (
            judge_refresh_configs_compatible(payload, self.method_config, self.dataset_config, self.execution_stage)
            and self._legacy_resume_semantics_match(
                payload, include_judge=False, require_method_config_name=False
            )
        )

    def _validate_pending_judge_refresh(self) -> None:
        """Reject a judge switch before recording it as accepted run provenance."""
        if not (self.resume and self.refresh_judge and self._selected_run_config
                and self.dataset_config.dataset_name.lower() == "medmemorybench"):
            return
        from benchmarks.medmemorybench.checkpoint import (
            MedMemoryBenchCheckpointManager, compute_judge_config_hash,
        )
        manager = MedMemoryBenchCheckpointManager(
            self.method_config.method_name, self.method_config.model.name,
            self.output_dir / "checkpoints",
        )
        if not manager.exists():
            return
        checkpoint = manager.load()
        if checkpoint is None:
            raise RuntimeError(
                "Checkpoint and previous-good backup are unavailable or corrupted; "
                "recovery data was preserved and must be repaired or quarantined"
            )
        if (checkpoint.judge_refresh.get("pending")
                and checkpoint.judge_refresh.get("judge_fingerprint")
                != compute_judge_config_hash(self._judge_configuration())):
            raise ValueError("Finish the pending judge refresh with its configured judge before changing judges again")

    def _legacy_resume_semantics_match(
        self, payload: Dict[str, Any], *, include_judge: bool = True,
        require_method_config_name: bool = True,
    ) -> bool:
        """Recognize old execution-policy hashes only with full stored semantics."""
        if require_method_config_name and payload.get("method_config_name") != self.method_config_name:
            return False
        if payload.get("dataset_config_name") != self.dataset_config_name:
            return False
        execution = payload.get("execution")
        if not isinstance(execution, dict):
            return False
        for key, expected in (
            ("stage", self.execution_stage),
            ("retrieval_only", self.retrieval_only),
            ("reindex_embedding", self.reindex_embedding),
            ("append", self.append),
            ("append_persona", self.append_persona),
            ("append_unit", self.append_unit),
            ("dry_run", self.dry_run),
            ("batch_api", self.batch_api),
            ("batch_mode", getattr(self, "batch_mode", "combined")),
            ("batch_gcs_uri", self.batch_gcs_uri),
            ("memory_run", self.memory_run),
            ("memory_source_run_dir", str(self.memory_source_run_dir) if self.memory_source_run_dir is not None else None),
        ):
            if not include_judge and key in {"batch_api", "batch_gcs_uri"}:
                # A judge provider/permission change may deactivate batch or
                # Cloud Storage. Require unchanged requested transport policy.
                if (execution.get("cli_batch_api", execution.get("batch_api"))
                        == getattr(self, "cli_batch_api", self.batch_api)
                        and execution.get("requested_batch_gcs_uri", execution.get("batch_gcs_uri"))
                        == getattr(self, "requested_batch_gcs_uri", self.batch_gcs_uri)):
                    continue
            if execution.get(key, "combined" if key == "batch_mode" else None) != expected:
                return False
        try:
            from benchmarks.medmemorybench.checkpoint import (
                compute_build_config_hash, compute_query_config_hash,
            )
            from src.config import method_config_from_snapshot, dataset_config_from_snapshot
            stored_method = method_config_from_snapshot(payload["method_config"])
            stored_dataset = dataset_config_from_snapshot(payload["dataset_config"])
            if self.execution_stage == "all" and (
                compute_build_config_hash(stored_method, stored_dataset)
                != compute_build_config_hash(self.method_config, self.dataset_config)
            ):
                return False
            if self.execution_stage != "memory" and (
                compute_query_config_hash(stored_method, stored_dataset, include_judge=include_judge)
                != compute_query_config_hash(self.method_config, self.dataset_config, include_judge=include_judge)
            ):
                return False
        except (KeyError, TypeError, ValueError):
            return False
        if not include_judge:
            return True
        stored_judge = payload.get("judge_configuration")
        if isinstance(stored_judge, dict) and "batch" not in stored_judge:
            stored_judge = {**stored_judge, "batch": True}
        if self.execution_stage != "memory" and stored_judge != self._judge_configuration():
            return False
        return True

    def _select_run_directory(self) -> Tuple[str, Path]:
        if self.resume:
            for candidate in self._resume_run_candidates():
                config_path = candidate / "run_config.json"
                try:
                    self._selected_run_config = json.loads(
                        config_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError):
                    continue
                return candidate.name, candidate
        run_id = self._new_run_id()
        return run_id, self.run_container_dir / run_id

    def _run_config_payload(self, status: str, **updates: Any) -> Dict[str, Any]:
        dataset_snapshot = self._config_value(self.dataset_config)
        # ``inject_noise`` belongs to MedMemoryBench's mixed-data pipeline and
        # must not appear as an active LoCoMo option through dataclass defaults.
        if getattr(self.dataset_config, "dataset_name", "") == "locomo":
            dataset_snapshot.pop("inject_noise", None)
        git_metadata = self._git_metadata()
        relevant_untracked = self._relevant_untracked_paths(git_metadata)
        method_snapshot = self._method_config_snapshot()
        config_content = None
        if self.method_config_path is not None:
            try:
                config_content = self.method_config_path.read_bytes()
            except OSError:
                pass
        native_unified = (
            getattr(self.dataset_config, "dataset_name", "") == "locomo"
            and self.dataset_config.raw_config.get("evaluation", {}).get("locomo_protocol") == "official_shared_reader"
        )
        effective_prompt_mode = (
            "benchmark_type_aware" if getattr(self.dataset_config, "prompt_protocol", "type_aware") == "type_aware"
            else "neutral"
        )
        if native_unified:
            effective_prompt_mode = "native_unified_common_reader"
        # MemFolio's final system layer is intentionally only the data
        # boundary when a benchmark or neutral contract owns answer wording.
        system_prompt = ""
        if self.method_config.method_name.lower() == "memfolio":
            from methods.memfolio.prompts import build_effective_answer_system_prompt
            from utils.templates import effective_prompt_contract_sha256, get_prompt_manager
            prompt_manager = get_prompt_manager(self.dataset_config.dataset_name)
            # Match AgentManager exactly: type-aware wording is in the
            # evaluator-owned user template, so MemFolio receives no extra
            # answer system message; neutral mode supplies its declared
            # system contract as answer_system_prompt.
            runtime_system_message = (
                prompt_manager.get_query_system_prompt("neutral")
                if effective_prompt_mode == "neutral" else None
            )
            system_prompt = build_effective_answer_system_prompt(
                runtime_system_message, neutral_answer_contract=True,
            )
            prompt_contracts = {}
            for query_type in self.dataset_config.query_types:
                variant = query_type.name
                template_key, template = prompt_manager.answer_contract_template(
                    variant, getattr(self.dataset_config, "prompt_protocol", "type_aware"),
                )
                prompt_contracts[variant] = effective_prompt_contract_sha256(
                    system_instruction=system_prompt, template_key=template_key,
                    template=template,
                    prompt_protocol=getattr(self.dataset_config, "prompt_protocol", "type_aware"),
                )
        payload = {
            "format": "medmemorybench.run_config",
            "version": 2,
            "run_id": self.run_id,
            "status": status,
            "started_at": self.run_started_at.isoformat(),
            "updated_at": datetime.now().isoformat(),
            "method_config_name": self.method_config_name,
            "dataset_config_name": self.dataset_config_name,
            "method_config": method_snapshot,
            "dataset_config": dataset_snapshot,
            "prompt_protocol": (
                "native_unified_common_reader" if native_unified else getattr(
                    self.dataset_config, "prompt_protocol", "type_aware"
                )
            ),
            "query_type_aware_prompting": False if native_unified else getattr(
                self.dataset_config, "prompt_protocol", "type_aware"
            ) == "type_aware",
            "source_revision": {
                "commit_sha": git_metadata["git_commit_sha"],
                "dirty": git_metadata["git_dirty"],
                "branch": git_metadata["git_branch"],
                "git_dirty_paths": git_metadata["git_dirty_paths"],
                "git_untracked_paths": git_metadata["git_untracked_paths"],
                "git_tracked_diff_sha256": git_metadata["git_tracked_diff_sha256"],
                "git_untracked_sha256": git_metadata["git_untracked_sha256"],
                "git_tracked_diff_patch": git_metadata["git_tracked_diff_patch"],
            },
            "judge_configuration": (
                self._config_value(self.resolved_judge_model)
                if native_unified else self._judge_configuration()
            ),
            "config_sources": {
                "method": str(self.method_config_path) if self.method_config_path else None,
                "dataset": str(self.dataset_config_path) if self.dataset_config_path else None,
            },
            "reproducibility": {
                "effective_config_sha256": hashlib.sha256(
                    config_content if config_content is not None else json.dumps(method_snapshot, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest(),
                "effective_answer_contract_mode": effective_prompt_mode,
                "system_prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
                "effective_prompt_contract_sha256_by_query_type": prompt_contracts if self.method_config.method_name.lower() == "memfolio" else {},
            },
            "resume_identity_hash": self._identity_hash(self._resume_identity()),
            "resume_identity_version": 2,
            "execution": {
                "stage": self.execution_stage,
                "retrieval_only": self.retrieval_only,
                "reindex_embedding": self.reindex_embedding,
                "append": self.append,
                "append_persona": self.append_persona,
                "append_unit": self.append_unit,
                "dry_run": self.dry_run,
                "resume": self.resume,
                "force_resume": self.force_resume,
                "refresh_judge": getattr(self, "refresh_judge", False),
                "memory_run": self.memory_run,
                "memory_source_run_dir": (
                    str(self.memory_source_run_dir)
                    if self.memory_source_run_dir is not None
                    else None
                ),
                "batch_api": self.batch_api,
                "cli_batch_api": self.cli_batch_api,
                "requested_batch_gcs_uri": self.requested_batch_gcs_uri,
                "batch_mode": self.batch_mode,
                "batch_gcs_uri": self.batch_gcs_uri,
                "batch_wait": self.batch_wait,
                "workers": self.workers,
                "query_workers": self.query_workers,
            },
        }
        if self.memory_source_run_dir is not None:
            provenance = self._memory_source_provenance()
            payload["source_memory_provenance"] = provenance
            if not provenance.get("canonical", False):
                payload.setdefault("provenance_warnings", []).append(
                    "HIGH: imported memory provenance is incomplete; this query run is non-canonical."
                )
        if self.config_inference:
            payload["config_inference"] = self.config_inference
        payload.update(updates)
        if native_unified:
            from benchmarks.locomo.native_unified.reader import ANSWER_PROMPT_PROFILE

            evaluation = self.dataset_config.raw_config.get("evaluation", {})
            payload["native_unified"] = {
                "locomo_protocol": "native_unified",
                "answer_prompt_profile": ANSWER_PROMPT_PROFILE,
                "reader_role": "method query_model",
                "reader": self._config_value(self.method_config.query_model or self.method_config.model),
                "judge_role": "resolved method judge_model",
                "effective_judge_configuration": self._config_value(self.resolved_judge_model),
                "primary_categories": evaluation.get("primary_categories", [1, 2, 3, 4]),
                "context_budget_tokens": evaluation.get("context_budget_tokens"),
            }
        return payload

    def _memory_source_provenance(self) -> Dict[str, Any]:
        """Record imported memory identity without substituting this checkout."""
        source = Path(self.memory_source_run_dir)
        run_config_path = source / "run_config.json"
        dataset_config = getattr(self, "dataset_config", None)
        native_unified = bool(
            dataset_config is not None
            and dataset_config.dataset_name.lower() == "locomo"
            and dataset_config.raw_config.get("evaluation", {}).get("locomo_protocol") == "official_shared_reader"
        )
        manifest_path = source / (
            "native_unified_memory_manifest.json" if native_unified else "memory/manifest.json"
        )
        run_config: Dict[str, Any] = {}
        manifest: Dict[str, Any] = {}
        warnings: List[str] = []
        try:
            run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            warnings.append("source run_config.json is unavailable or invalid")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            warnings.append("source memory manifest is unavailable or invalid")
        revision = run_config.get("source_revision", {}) if isinstance(run_config, dict) else {}
        source_method = run_config.get("method_config", {}) if isinstance(run_config, dict) else {}
        effective = (source_method.get("effective_agent", {}).get("constructor_params", {})
                     if isinstance(source_method, dict) else {})
        source_build = source_method.get("build_config", {}) if isinstance(source_method, dict) else {}
        source_embedding = source_method.get("embedding", {}) if isinstance(source_method, dict) else {}
        embedding = (effective.get("embedding_model") or effective.get("embedding")
                     or (source_embedding.get("model") if isinstance(source_embedding, dict) else None))
        manifest_sha256 = (
            hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            if manifest_path.is_file() else None
        )
        snapshots = [item for item in manifest.get("snapshots", []) if isinstance(item, dict)]
        snapshot_hashes = [
            str(snapshot.get("integrity_hash") or snapshot.get("sha256"))
            for snapshot in snapshots
            if snapshot.get("integrity_hash") or snapshot.get("sha256")
        ]
        snapshot_integrity_verified = bool(snapshots)
        if native_unified:
            artifact_sha256 = manifest.get("memory_artifact_sha256") or manifest_sha256
        else:
            artifact_sha256 = (
                hashlib.sha256(json.dumps([
                    {"context_id": str(snapshot.get("context_id")), "sha256": str(snapshot.get("sha256"))}
                    for snapshot in sorted(snapshots, key=lambda item: str(item.get("context_id")))
                    if snapshot.get("sha256")
                ], sort_keys=True).encode("utf-8")).hexdigest()
                if snapshot_hashes else manifest_sha256
            )
        provenance = {
            "source_memory_run_id": run_config.get("run_id") or source.name,
            "source_memory_run_path": str(source),
            "source_memory_manifest_path": str(manifest_path),
            "source_commit_sha": revision.get("commit_sha") or revision.get("git_commit_sha"),
            "source_branch": revision.get("branch") or revision.get("git_branch"),
            "source_dirty": revision.get("dirty") if "dirty" in revision else revision.get("git_dirty"),
            "source_tracked_diff_sha256": revision.get("git_tracked_diff_sha256"),
            "memory_configuration_hash": manifest.get("build_identity") if native_unified else (manifest.get("build_config_hash") or manifest.get("config_hash")),
            "memory_artifact_sha256": artifact_sha256,
            "memory_manifest_sha256": manifest_sha256,
            "memory_snapshot_integrity_hashes": snapshot_hashes,
            "memory_semantic_version": effective.get("memfolio_semantic_version") or effective.get("event_state_semantic_version") or (
                (source_build.get("memfolio_semantic_version") or source_build.get("event_state_semantic_version"))
                if isinstance(source_build, dict) else None
            ),
            "memory_schema_version": manifest.get("schema_version", manifest.get("version")),
            "embedding_model_identity": embedding,
            "warnings": warnings,
        }
        if native_unified:
            provenance["memory_configuration_hash"] = manifest.get("build_identity")
            provenance["memory_integrity_verified"] = snapshot_integrity_verified
            provenance["canonical"] = not warnings and bool(manifest.get("build_identity"))
            return provenance
        required = (
            "source_commit_sha", "source_branch", "source_dirty",
            "source_tracked_diff_sha256", "memory_configuration_hash",
            "memory_artifact_sha256", "memory_schema_version", "embedding_model_identity",
        )
        provenance["canonical"] = not warnings and all(provenance.get(key) is not None for key in required)
        return provenance

    @staticmethod
    def _git_metadata() -> Dict[str, Any]:
        """Best-effort local source identity; evaluation never depends on Git."""
        def run(*args: str) -> Optional[str]:
            try:
                value = subprocess.run(
                    ["git", *args], cwd=PROJECT_ROOT, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    check=True,
                ).stdout.strip()
                return value or None
            except (OSError, subprocess.CalledProcessError):
                return None
        def paths(*args: str, limit: Optional[int] = 128) -> Optional[List[str]]:
            value = run(*args)
            if value is None:
                return None
            result = value.splitlines()
            return result if limit is None else result[:limit]

        # ``diff HEAD`` includes staged and unstaged tracked edits, but excludes
        # untracked/ignored experiment inputs. Hash untracked files without
        # serializing their content; tracked patches are persisted only after a
        # conservative secret scan in _write_run_config.
        tracked_diff = run("diff", "--no-ext-diff", "--binary", "HEAD")
        tracked_paths = paths("diff", "--name-only", "HEAD")
        # Do not truncate untracked paths: a source file after an arbitrary
        # cutoff must still prevent a false reproducibility claim.
        untracked_paths = paths("ls-files", "--others", "--exclude-standard", limit=None)
        untracked_hashes = {}
        for relative in untracked_paths or []:
            candidate = PROJECT_ROOT / relative
            try:
                if candidate.is_file():
                    untracked_hashes[relative] = hashlib.sha256(candidate.read_bytes()).hexdigest()
            except OSError:
                continue
        return {
            "git_commit_sha": run("rev-parse", "HEAD"),
            "git_branch": run("branch", "--show-current"),
            "git_dirty": None if tracked_paths is None else bool(tracked_paths or untracked_paths),
            "git_dirty_paths": tracked_paths,
            "git_untracked_paths": untracked_paths,
            "git_tracked_diff_sha256": (
                hashlib.sha256(tracked_diff.encode("utf-8")).hexdigest()
                if tracked_diff is not None else None
            ),
            "git_untracked_sha256": untracked_hashes,
            "git_tracked_diff_patch": tracked_diff,
        }

    def _relevant_untracked_paths(self, git_metadata: Dict[str, Any]) -> List[str]:
        """Return untracked files that can affect this evaluator invocation.

        Keep hashes for every untracked file in ``source_revision``.  Only
        executable source trees and the selected YAML files block source-state
        reconstruction, however: an unused experiment profile or AGENTS.md
        must not make an otherwise persisted run non-reproducible.
        """
        git_metadata = git_metadata if isinstance(git_metadata, dict) else {}
        candidates = {
            str(path).replace("\\", "/").lstrip("./")
            for path in (git_metadata.get("git_untracked_paths") or [])
        }
        selected = set()
        for config_path in (self.method_config_path, self.dataset_config_path):
            if config_path is None:
                continue
            try:
                selected.add(
                    str(Path(config_path).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
                )
            except ValueError:
                # A config outside the checkout is recorded separately in the
                # run config and cannot be represented as a repository path.
                continue
        executable_prefixes = ("src/", "benchmarks/", "metrics/", "utils/", "methods/")
        return sorted(
            path for path in candidates
            if path in selected or path.startswith(executable_prefixes)
        )

    @staticmethod
    def _tracked_patch_has_sensitive_content(patch: str) -> bool:
        """Reject likely credential literals without rejecting source identifiers.

        The opt-in patch is useful only if a Python parameter named
        ``api_key`` is not itself treated as a secret. Detect literal credential
        forms in added lines instead, while separately rejecting private keys
        and familiar provider-token prefixes anywhere in the patch.
        """
        if re.search(
            r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
            r"|\b(?:sk-[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{20,}|"
            r"gh[pousr]_[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{20,}|"
            r"AKIA[0-9A-Z]{16})\b",
            patch,
        ):
            return True
        added_lines = "\n".join(
            line[1:] for line in patch.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
        # Environment-style assignments are always direct credentials when
        # their value is non-empty and not an environment interpolation.
        return bool(re.search(
            r"(?im)^\s*(?:export\s+)?(?:[A-Z0-9_]*?(?:API[_-]?KEY|PASSWORD|"
            r"SECRET|ACCESS[_-]?TOKEN|PRIVATE[_-]?KEY))\s*=\s*"
            r"(?!['\"]?(?:\$\{|\$[A-Za-z_]|<redacted>|none|null)\b)"
            r"['\"]?\S+",
            added_lines,
        ))

    def _write_run_config(
        self,
        status: str,
        *,
        append_invocation: bool = False,
        **updates: Any,
    ) -> None:
        path = self.output_dir / "run_config.json"
        existing = {}
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = {}
        payload = dict(existing)
        payload.update(self._run_config_payload(status))
        payload.update(updates)
        if (
            self.resume and existing
            and "original_config_snapshot" not in payload
            and isinstance(existing.get("method_config"), dict)
            and isinstance(existing.get("dataset_config"), dict)
        ):
            payload["original_config_snapshot"] = {
                "method_config": existing["method_config"],
                "dataset_config": existing["dataset_config"],
                "judge_configuration": existing.get("judge_configuration"),
            }
        if append_invocation and getattr(self, "refresh_judge", False) and existing:
            from benchmarks.medmemorybench.checkpoint import compute_judge_config_hash
            old_judge = existing.get("judge_configuration")
            new_judge = payload["judge_configuration"]
            if isinstance(old_judge, dict) and compute_judge_config_hash(old_judge) != compute_judge_config_hash(new_judge):
                history = list(existing.get("judge_refresh_history", []))
                history.append({
                    "from": compute_judge_config_hash(old_judge), "to": compute_judge_config_hash(new_judge),
                    "timestamp": datetime.now().isoformat(),
                    "from_configuration": old_judge, "to_configuration": new_judge,
                })
                payload["judge_refresh_history"] = history
        if getattr(self, "refresh_judge", False) and isinstance(payload.get("original_config_snapshot"), dict):
            payload["original_config_snapshot"].setdefault("judge_configuration", existing.get("judge_configuration"))
        # Source state describes the current invocation's checkout. Do not
        # carry a dirty predecessor's non-reproducible marker into a later
        # clean invocation or resume.
        payload.pop("source_state", None)
        revision = payload.get("source_revision")
        tracked_patch = revision.pop("git_tracked_diff_patch", None) if isinstance(revision, dict) else None
        if tracked_patch and os.getenv("MEDMEMORYBENCH_SAVE_SOURCE_PATCH") == "1":
            # Explicit opt-in only. Reject common credential/file forms rather
            # than relying on a single quoted-value pattern.
            sensitive = self._tracked_patch_has_sensitive_content(tracked_patch)
            sensitive_path = re.search(r"(?im)^diff --git a/(?:\.env|.*(?:credential|service[_-]?account|secret).*)", tracked_patch)
            relevant_untracked = self._relevant_untracked_paths(revision)
            if not sensitive and not sensitive_path and not relevant_untracked:
                from utils.json_artifacts import atomic_dump_json
                state_path = self.output_dir / "source_state.json"
                atomic_dump_json(state_path, {
                    "tracked_git_diff_binary": tracked_patch,
                    "untracked_sha256": revision.get("git_untracked_sha256", {}),
                })
                payload["source_state"] = {
                    "publication_reproducible": True,
                    "path": state_path.name,
                    "relevant_untracked_paths": relevant_untracked,
                }
            else:
                payload["source_state"] = {
                    "publication_reproducible": False,
                    "relevant_untracked_paths": relevant_untracked,
                    "reason": (
                        "relevant untracked source/config files are hashed but not persisted"
                        if relevant_untracked else
                        "opt-in tracked patch withheld because it may contain credentials"
                    ),
                }
        elif tracked_patch:
            payload["source_state"] = {
                "publication_reproducible": False,
                "relevant_untracked_paths": self._relevant_untracked_paths(revision),
                "reason": "dirty tracked patch is not persisted without MEDMEMORYBENCH_SAVE_SOURCE_PATCH=1",
            }
        elif isinstance(revision, dict) and revision.get("git_dirty"):
            if not tracked_patch and not self._relevant_untracked_paths(revision):
                # Untracked files outside the selected executable/config
                # boundary do not prevent reconstruction from the commit.
                payload["source_state"] = {
                    "publication_reproducible": True,
                    "relevant_untracked_paths": [],
                    "reason": "only unrelated untracked files are present",
                }
                # Keep the source revision's complete hashes for auditability.
                pass
            else:
                payload["source_state"] = {
                    "publication_reproducible": False,
                    "relevant_untracked_paths": self._relevant_untracked_paths(revision),
                    "reason": "dirty source state is unavailable",
                }
        native_effective = payload.pop("native_unified_effective_metadata", None)
        if isinstance(native_effective, dict):
            native = dict(payload.get("native_unified", {}))
            native.update({
                key: native_effective[key]
                for key in (
                    "locomo_protocol", "protocol_version", "answer_prompt_profile",
                    "answer_prompt_version", "renderer_version", "context_budget_tokens",
                    "canonical_turn_content_version",
                    "budgeting_tokenizer", "reader", "judge",
                    "effective_judge_configuration", "backend_provenance", "build_identity",
                    "retrieval_identity", "reader_identity", "judge_identity", "judge_prompt_version",
                    "effective_native_adapter_parameters", "primary_categories", "adversarial_policy",
                    "profile_assessment", "judge_status", "judge_warning",
                ) if key in native_effective
            })
            payload["native_unified"] = native

        # Version 1 duplicated report data and broad provider settings that are
        # either owned by dedicated artifacts or irrelevant to this run.
        for field_name in (
            "api_config", "command", "output_dir", "git_commit_sha",
            "git_dirty", "git_branch", "score_summary", "summary",
        ):
            payload.pop(field_name, None)
        payload["started_at"] = existing.get(
            "started_at", self.run_started_at.isoformat()
        )
        if append_invocation:
            invocations = list(existing.get("invocations", []))
            invocations.append({
                "invoked_at": datetime.now().isoformat(),
                "command": [sys.executable, *sys.argv],
                "resume": self.resume,
                "force_resume": self.force_resume,
                "refresh_judge": getattr(self, "refresh_judge", False),
                "batch_wait": self.batch_wait,
            })
            payload["invocations"] = invocations
        payload["status"] = status
        payload["updated_at"] = datetime.now().isoformat()
        if status not in {"failed", "interrupted"}:
            payload.pop("error", None)
        if status == "complete":
            payload.pop("batch_pending", None)
        temporary_path = path.with_suffix(".tmp")
        with temporary_path.open("w", encoding="utf-8") as handle:
            dump_json_artifact(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        try:
            directory_descriptor = os.open(path.parent, os.O_RDONLY)
        except OSError:
            directory_descriptor = None
        if directory_descriptor is not None:
            try:
                os.fsync(directory_descriptor)
            except OSError:
                pass
            finally:
                os.close(directory_descriptor)

    def _log(self, message: str, level: str = "INFO") -> None:
        if level.upper() in {"ERROR", "WARNING"}:
            message = truncate_error_message(message)
        if self.verbose:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [{level}] {message}")
        self.logger.log(getattr(logging, level.upper(), logging.INFO), message)

    def run(self) -> EvaluationReport:
        _ensure_evaluators_registered()

        dataset_name = self.dataset_config.dataset_name.lower()

        evaluate_func = DATASET_EVALUATOR_REGISTRY.get(dataset_name)
        if evaluate_func is None:
            raise ValueError(
                f"No evaluator found for dataset '{dataset_name}', "
                f"available: {list(DATASET_EVALUATOR_REGISTRY.keys())}"
            )

        start_time = datetime.now()
        self._log("Evaluation started")
        self._log(
            f"Run | method={self.method_config.method_name} | "
            f"provider={self.method_config.model.provider} | "
            f"model={self.method_config.model.name} | "
            f"dataset={self.dataset_config.dataset_name}"
        )
        self._log(
            f"Options | stage={self.execution_stage} | dry_run={self.dry_run} | "
            f"resume={self.resume} | force_resume={self.force_resume} | "
            f"retrieval_only={self.retrieval_only} | "
            f"reindex_embedding={self.reindex_embedding} | batch_api={self.batch_api} | "
            f"memory_workers={self.workers} | "
            f"query_workers={self.query_workers}"
        )
        if self.memory_run:
            self._log(f"  Memory Run: {self.memory_run}")
        if self.memory_source_run_dir is not None:
            self._log(f"  Memory Source Directory: {self.memory_source_run_dir}")
        if self.config_inference:
            self._log(
                "  Configuration Source: "
                f"{self.config_inference.get('source_run_dir')}"
            )
        if self._method_batch_skipped:
            remaining_behavior = (
                "other supported stages will still use batch."
                if self.batch_api
                else "no configured stage supports batch, so the batch arguments are ignored."
            )
            self._log(
                f"  Query-answer provider '{self.method_config.model.provider}' does not "
                f"support batch execution; query-answer calls remain real-time, and "
                f"{remaining_behavior}",
                level="WARNING",
            )
        if self._batch_gcs_skipped:
            self._log(
                "  No active Vertex batch stage uses Cloud Storage; "
                "ignoring --batch-gcs-uri.",
                level="WARNING",
            )
        try:
            if self.cli_batch_api and not self.dry_run:
                self._validate_batch_eligibility()
            report = evaluate_func(
                method_config=self.method_config,
                dataset_config=self.dataset_config,
                output_dir=self.output_dir,
                dry_run=self.dry_run,
                verbose=self.verbose,
                logger=self.logger,
                resume=self.resume,
                force_resume=self.force_resume,
                **({"refresh_judge": True} if getattr(self, "refresh_judge", False) else {}),
                execution_stage=self.execution_stage,
                retrieval_only=self.retrieval_only,
                reindex_embedding=self.reindex_embedding,
                memory_run=self.memory_run,
                append=self.append,
                append_persona=self.append_persona,
                append_unit=self.append_unit,
                memory_source_run_dir=self.memory_source_run_dir,
                memory_run_explicit=self.memory_run_explicit,
                run_scoped_output=True,
                batch_api=self.batch_api,
                batch_mode=self.batch_mode,
                batch_gcs_uri=self.batch_gcs_uri,
                batch_wait=self.batch_wait,
                workers=self.workers,
                query_workers=self.query_workers,
            )
        except VertexBatchPending as exc:
            self._write_run_config(
                status="pending",
                batch_pending={
                    "stage": exc.stage,
                    "job_name": exc.job_name,
                    "manifest_path": str(exc.manifest_path),
                },
            )
            raise
        except BaseException as exc:
            if not isinstance(exc, KeyboardInterrupt):
                # One top-level record preserves the actionable traceback
                # without multiplying it across concurrent query workers.
                self._log(
                    f"Top-level evaluation failure: {type(exc).__name__}: "
                    f"{truncate_error_message(exc)}\n{format_limited_traceback(exc)}",
                    level="ERROR",
                )
            self._write_run_config(
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error={"type": type(exc).__name__, "message": truncate_error_message(exc)},
            )
            raise

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        if self.execution_stage == "memory":
            memory_summary = report.metadata.get("memory_build_summary", {})
            self._log(
                f"Memory stage complete | duration={duration:.2f}s | "
                f"units={memory_summary.get('unit_count', 0)} | "
                "no query-answer or score artifacts emitted"
            )
        elif self.retrieval_only:
            coverage = report.metadata.get("evaluation_coverage", {})
            evaluated = coverage.get(
                "retrieval_evaluation_queries",
                coverage.get("expected_query_count", report.summary.get("executed", 0)),
            )
            expected = coverage.get(
                "expected_queries",
                coverage.get("expected_query_count", evaluated),
            )
            self._log(
                f"Evaluation complete | duration={duration:.2f}s | "
                f"retrieval_queries={evaluated}/{expected}"
            )
        else:
            is_f1_report = "mean_f1" in report.summary
            is_medical_report = report.dataset_name == "medmemorybench"
            score_label = (
                "mean_f1" if is_f1_report
                else "macro_accuracy" if is_medical_report
                else "accuracy"
            )
            score = report.summary.get(
                "mean_f1" if is_f1_report else (
                    "paper_avg" if is_medical_report else "overall_accuracy"
                ), 0
            )
            score_display = (
                "dry run" if report.summary.get("dry_run")
                else "n/a (incomplete task types)" if score is None
                else f"{score:.2%}"
            )
            self._log(
                f"Evaluation complete | duration={duration:.2f}s | "
                f"queries={report.summary.get('total', 0)} | "
                f"{score_label}={score_display}"
            )

        run_status = "complete"
        if report.summary.get("dry_run"):
            run_status = "dry_run"
        if dataset_name == "medmemorybench" and run_status == "complete":
            # Make the outer lifecycle explicit: artifacts are validated and
            # the checkpoint records ARTIFACTS_PUBLISHED before run_config is
            # committed COMPLETE.  A crash at either boundary remains
            # discoverable and resumable.
            self._write_run_config(status="finalizing")
            self._validate_medmemorybench_artifacts()
            self._mark_medmemorybench_artifacts_published()
        calendar_elapsed_seconds = max(
            (end_time - self.run_started_at).total_seconds(), 0.0
        )
        timing_semantics = report.metadata.get("timing_semantics", {})
        if not isinstance(timing_semantics, dict):
            timing_semantics = {}
        self._write_run_config(
            status=run_status,
            completed_at=end_time.isoformat(),
            # Keep the historical run_config duration as calendar elapsed;
            # the versioned fields below separate active work from downtime.
            duration_seconds=calendar_elapsed_seconds,
            duration_semantics_version=1,
            logical_execution_seconds=timing_semantics.get(
                "logical_execution_seconds", duration
            ),
            cumulative_active_invocation_seconds=timing_semantics.get(
                "cumulative_active_invocation_seconds", duration
            ),
            current_invocation_seconds=timing_semantics.get(
                "current_invocation_seconds", duration
            ),
            calendar_elapsed_seconds=timing_semantics.get(
                "calendar_elapsed_seconds", calendar_elapsed_seconds
            ),
            last_invocation_duration_seconds=duration,
            timing_semantics=timing_semantics,
            evaluation_coverage=report.metadata.get("evaluation_coverage", {}),
            native_unified_effective_metadata=(
                report.metadata if report.metadata.get("locomo_protocol") == "native_unified" else None
            ),
        )

        if dataset_name == "medmemorybench" and run_status == "complete":
            self._complete_medmemorybench_checkpoint()

        return report

    def _validate_batch_eligibility(self) -> None:
        """Fail early when --batch-api cannot reach any supported stage."""
        provider = self.method_config.model.provider.lower()
        from src.agent import AgentManager

        locomo_batch_stages = _locomo_batch_stage_capabilities(
            self.method_config, self.dataset_config,
            getattr(self, "execution_stage", "all"),
            getattr(self, "retrieval_only", False),
            getattr(self, "resolved_judge_model", None)
            or resolve_judge_model_config(self.method_config, get_api_config()),
        )
        native_unified = locomo_batch_stages["native_unified"]
        has_method_stage = (not native_unified) and AgentManager.supports_configured_batch_queries(
            self.method_config
        ) and getattr(self, "query_batch_enabled", True)
        has_build_stage = (
            getattr(self, "memorize_batch_enabled", False)
            and AgentManager.supports_configured_batch_build(self.method_config)
        )
        has_medmemorybench_judge = (
            self.dataset_config.dataset_name.lower() == "medmemorybench"
            and getattr(self, "judge_batch_enabled", is_batch_provider(
                (getattr(self, "resolved_judge_model", None)
                 or resolve_judge_model_config(self.method_config, get_api_config())).provider
            ))
        )
        query_model = getattr(self.method_config, "query_model", None) or self.method_config.model
        judge_model = getattr(self, "resolved_judge_model", None) or resolve_judge_model_config(self.method_config, get_api_config())
        has_native_reader_stage = locomo_batch_stages["reader"]
        has_native_judge_stage = locomo_batch_stages["judge"]
        has_native_retrieval_stage = locomo_batch_stages["retrieval_preparation"]
        if not (
            has_method_stage or has_build_stage or has_medmemorybench_judge
            or has_native_reader_stage or has_native_judge_stage
            or has_native_retrieval_stage
        ):
            raise ValueError(
                "--batch-api was requested, but all applicable model blocks disable "
                "Batch or use unsupported providers or stages."
            )
        has_vertex_stage = (
            has_method_stage and is_vertex_batch_provider(provider)
        ) or (
            has_build_stage and is_vertex_batch_provider(
                (self.method_config.memorize_model or self.method_config.model).provider
            )
        ) or (
            has_medmemorybench_judge
            and is_vertex_batch_provider((getattr(self, "resolved_judge_model", None)
                                          or resolve_judge_model_config(self.method_config, get_api_config())).provider)
        ) or (
            has_native_reader_stage
            and is_vertex_batch_provider(query_model.provider)
        ) or (
            has_native_judge_stage
            and is_vertex_batch_provider(judge_model.provider)
        ) or (
            has_native_retrieval_stage
            and is_vertex_batch_provider(query_model.provider)
        )
        if (
            has_vertex_stage
            and not self.batch_gcs_uri
            and not os.environ.get("GOOGLE_BATCH_GCS_URI")
        ):
            raise ValueError(
                "--batch-api requires --batch-gcs-uri or GOOGLE_BATCH_GCS_URI before evaluation starts."
            )
def _ensure_evaluators_registered():
    """Lazy import to avoid circular import."""
    if "medmemorybench" not in DATASET_EVALUATOR_REGISTRY:
        from benchmarks.medmemorybench.evaluator import evaluate_medmemorybench  # noqa: F401
    if "locomo" not in DATASET_EVALUATOR_REGISTRY:
        from benchmarks.locomo.evaluator import evaluate_locomo  # noqa: F401


def create_evaluator(
    method_config_name: str,
    dataset_name: str,
    config_loader: Optional[ConfigLoader] = None,
    method_config: Optional[MethodConfig] = None,
    dataset_config: Optional[DatasetConfig] = None,
    **kwargs
) -> Evaluator:
    if method_config is None or dataset_config is None:
        if config_loader is None:
            config_loader = ConfigLoader()
        method_config = method_config or config_loader.load_method_config(method_config_name)
        dataset_config = dataset_config or config_loader.load_dataset_config(dataset_name)

    dataset_overrides = method_config.raw_config.get("dataset_overrides", {})
    if dataset_overrides:
        allowed_overrides = {
            "persona_ids", "max_personas", "max_sessions_per_persona",
            "evaluation_interval", "inject_noise", "evaluation_mode",
        }
        unexpected = set(dataset_overrides) - allowed_overrides
        if unexpected:
            raise ValueError(
                f"Unsupported dataset overrides in {method_config_name}: "
                f"{', '.join(sorted(unexpected))}"
            )
        dataset_config = replace(dataset_config, **dataset_overrides)

    if config_loader is None:
        config_loader = ConfigLoader()

    return Evaluator(
        method_config=method_config,
        dataset_config=dataset_config,
        method_config_name=method_config_name,
        dataset_config_name=dataset_name,
        method_config_path=ConfigLoader.config_path(config_loader.method_config_dir, method_config_name),
        dataset_config_path=ConfigLoader.config_path(config_loader.dataset_config_dir, dataset_name),
        **kwargs
    )


def list_available_evaluators() -> list:
    return list(DATASET_EVALUATOR_REGISTRY.keys())
