"""Native retrieval plus benchmark-owned reader/judge for LoCoMo.

The adapter boundary ends at ranked evidence. This module owns packing,
rendering, answering, judging, and persistence.
"""

import hashlib
from src.method_identity import normalize_method_name
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from types import SimpleNamespace

import tiktoken
from tqdm.auto import tqdm
from utils.tokenizer import CharEstimationTokenizer, get_tokenizer

from benchmarks.locomo.dataset import LoCoMoDataset
from metrics.base import MetricResult
from metrics.locomo_metrics import LoCoMoAdversarialMetric, LoCoMoF1Metric
from src.agent import AgentManager
from src.config import (
    PROJECT_ROOT, get_api_config,
    resolve_judge_model_config,
)
from src.result import EvaluationReport, ResultCollector
from utils.batch_client import create_batch_client, scoped_batch_stage
from utils.json_artifacts import atomic_dump_json
from utils.progress import progress_bar, progress_iter, run_batch_stage
from utils.llm_client import (
    TokenUsage, diff_usage_stats, get_usage_tracker, is_batch_provider,
    merge_usage_stats, submit_with_copied_context,
)
from utils.vertex_batch import BatchChatRequest, make_request_id, scoped_manifest_path

from . import PROTOCOL_NAME, PROTOCOL_VERSION
from .budget import pack_evidence
from .canonical import CANONICAL_TURN_CONTENT_VERSION, canonical_conversation
from .judge import CommonJudge, JudgeConfig, JUDGE_PROMPT_VERSION, judge_identity
from .registry import record_time_normalization
from .context_budget import DEFAULT_CONTEXT_BUDGET_TOKENS, resolve_context_budget
from .reader import (
    ANSWER_PROMPT_PROFILE, ANSWER_PROMPT_VERSION, CommonReader, ReaderConfig,
    normalize_answer,
    prepare_reader_messages,
)
from .backends import MemFolioRetrievalBackend
from .registry import BACKEND_STATUS, backend_capability, create_backend
from .renderer import RENDERER_VERSION, render_evidence
from .retrieval import evidence_recall
from .support import SUPPORT_METRIC_VERSION, delivered_support, final_rendering_error, support_summary, unavailable
from .types import NativeRetrievalResult, RetrievedEvidence
from .validation import assess_native_unified_profile, validate_snapshot_manifest


def _stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _role_config_from_model(model: Any, config_type: Any, *, votes: int = 1):
    """Adapt an effective method model config to the common role wrapper."""
    values = vars(model).copy()
    values["model"] = values.pop("name")
    values["votes"] = votes
    return config_type(**{
        key: value for key, value in values.items()
        if key in config_type.__dataclass_fields__
    })


from utils.credentials import (
    EXACT_CREDENTIAL_KEY_SUBSTRINGS as CREDENTIAL_KEY_SUBSTRINGS,
    is_credential_key as _is_credential_key,
    sanitize_behavior_config as _sanitize_behavior_config,
)


def _identity_value(value: Any) -> Any:
    """Serialize behavior-affecting config without credentials."""
    sanitized = _sanitize_behavior_config(value)
    if isinstance(sanitized, dict):
        return {
            key: _identity_value(item)
            for key, item in sanitized.items()
            if key not in {"native_unified_profile", "local_cache"}
        }
    if isinstance(sanitized, list):
        return [_identity_value(item) for item in sanitized]
    return sanitized


def _semantic_model_value(model: Any) -> Any:
    """Exclude transport policy from a model's semantic identity."""
    value = _identity_value(model)
    if isinstance(value, dict):
        return {key: item for key, item in value.items() if key != "batch"}
    return value


def _operation_usage(stats: Dict[str, Any], phase: str, operation: str) -> Dict[str, Any]:
    return dict((stats.get("operations", {}).get(phase, {}) or {}).get(operation, {}) or {})


def _native_query_usage(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Combine the disjoint native query-side operations for reporting."""
    operations = (stats.get("operations", {}).get("query", {}) or {})
    values = [
        {"query_phase": usage}
        for operation, usage in operations.items()
        if str(operation).startswith("native_") and isinstance(usage, dict)
    ]
    return merge_usage_stats(*values).get("query_phase", {})


def _usage_stats_for_response(response: Any, phase: str, operation: str) -> Dict[str, Any]:
    """Convert one persisted provider response to the tracker-native schema."""
    usage = TokenUsage()
    usage.add(
        int(getattr(response, "input_tokens", 0) or 0),
        int(getattr(response, "output_tokens", 0) or 0),
        float(getattr(response, "duration_seconds", 0.0) or 0.0),
        getattr(response, "visible_output_tokens", None),
        int(getattr(response, "thinking_tokens", 0) or 0),
        int(getattr(response, "provider_cached_input_tokens", 0) or 0),
        int(getattr(response, "provider_cache_write_tokens", 0) or 0),
        provider_service_tier=getattr(response, "provider_service_tier", None),
    )
    phase_name = f"{phase}_phase"
    empty = TokenUsage().to_dict()
    return {
        "memorize_phase": usage.to_dict() if phase_name == "memorize_phase" else empty,
        "query_phase": usage.to_dict() if phase_name == "query_phase" else empty,
        "judge_phase": usage.to_dict() if phase_name == "judge_phase" else empty,
        "operations": {phase: {operation: usage.to_dict()}},
    }


def _usage_is_available(response: Any) -> bool:
    """Only claim token availability when a durable response reports tokens."""
    return any(int(getattr(response, key, 0) or 0) > 0 for key in (
        "input_tokens", "output_tokens", "visible_output_tokens", "thinking_tokens",
    ))


def _stats_usage_is_available(stats: Dict[str, Any]) -> bool:
    """Zero calls are valid; zero tokens for recorded provider calls are not."""
    total = stats.get("total") or {}
    calls = int(total.get("call_count", 0) or 0)
    return calls == 0 or int(total.get("total_tokens", 0) or 0) > 0


def _provider_credentials(
    provider: str, api: Any, *, judge: bool = False,
) -> tuple[str | None, str | None]:
    """Select credentials from the effective Native-Unified provider, not env defaults."""
    name = str(provider or "").lower()
    configured_key = (
        getattr(api, "judge_api_keys", None) if name in {"gemini", "ai_studio"}
        else getattr(api, "judge_api_key", None)
    ) if judge else None
    configured_base = getattr(api, "judge_base_url", None) if judge else None
    if name in {"gemini", "ai_studio"}:
        return configured_key or getattr(api, "google_ai_studio_api_keys", None), configured_base or None
    if name == "vertex":
        return None, None
    if name == "openrouter":
        return configured_key or getattr(api, "openrouter_api_key", None), configured_base or getattr(api, "openrouter_base_url", None)
    if name == "modal":
        return configured_key or getattr(api, "modal_api_key", None), configured_base or getattr(api, "modal_base_url", None)
    if name == "azure":
        return configured_key or getattr(api, "azure_api_key", None), configured_base or getattr(api, "azure_endpoint", None)
    if name == "anthropic":
        return configured_key or getattr(api, "anthropic_api_key", None), configured_base or None
    return configured_key or getattr(api, "openai_api_key", None), configured_base or getattr(api, "openai_base_url", None)


class NativeUnifiedLoCoMoEvaluator:
    """Method-owned native retrieval followed by a shared LoCoMo reader."""

    CHECKPOINT_RECORDS = 50
    CHECKPOINT_SECONDS = 10.0

    primary_categories: List[int] = [1, 2, 3, 4]
    execute_categories: Optional[List[int]] = None
    verbose: bool = True
    logger: Any = None
    execution_stage: str = "all"
    resume: bool = False
    dry_run: bool = False
    judge_enabled: bool = True
    judge_required: bool = False
    judge_adversarial: bool = False
    context_budget: int = DEFAULT_CONTEXT_BUDGET_TOKENS
    build_logs: List[Any] = []
    results: List[Any] = []
    memory_source_run_dir: Any = None
    _memory_source_dir: Any = None

    def __init__(self, method_config, dataset_config, output_dir: Path, *, dry_run=False,
                 execution_stage="all", batch_api=False, batch_gcs_uri=None,
                 batch_wait=False, batch_mode="combined", logger=None, verbose=True, resume=False,
                 retrieval_only=False, workers=1, query_workers=5, **_kwargs):
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if query_workers < 1:
            raise ValueError("query_workers must be at least 1")
        self.workers, self.query_workers = workers, query_workers
        if execution_stage not in {"all", "memory", "query"}:
            raise ValueError(f"Unsupported execution stage: {execution_stage}")
        self.method_config, self.dataset_config, self.output_dir = method_config, dataset_config, Path(output_dir)
        self.dry_run, self.execution_stage, self.batch_api = dry_run, execution_stage, batch_api
        self.batch_mode = batch_mode
        self.batch_gcs_uri, self.batch_wait, self.logger, self.verbose = batch_gcs_uri, batch_wait, logger, verbose
        self.resume = bool(resume)
        self.retrieval_only = bool(retrieval_only)
        if self.retrieval_only and execution_stage != "query":
            raise ValueError("retrieval_only requires execution_stage='query'")
        self._profile_assessment = {}
        evaluation = dataset_config.raw_config.get("evaluation", {})
        self.context_budget = resolve_context_budget(method_config)
        # Shared-reader wording and rank-then-token-cap budgeting are evaluator-owned.
        self.primary_categories = list(evaluation.get("primary_categories", [1, 2, 3, 4]))
        if self.primary_categories != [1, 2, 3, 4]:
            raise ValueError("Canonical LoCoMo primary_categories must be [1, 2, 3, 4]")
        configured_execute_categories = evaluation.get("execute_categories")
        self.execute_categories = (
            list(configured_execute_categories)
            if configured_execute_categories is not None else None
        )
        if self.execute_categories is not None:
            if any(category not in {1, 2, 3, 4, 5} for category in self.execute_categories):
                raise ValueError("Native-Unified execute_categories must be a subset of [1, 2, 3, 4, 5]")
        query_model = method_config.query_model or method_config.model
        self.reader_config = _role_config_from_model(query_model, ReaderConfig)
        self.reader_batch_enabled = self._role_batch_enabled(self.reader_config)
        self.resolved_judge_model = resolve_judge_model_config(method_config, get_api_config())
        self.judge_config = _role_config_from_model(self.resolved_judge_model, JudgeConfig)
        self.judge_enabled = True
        self.judge_required = True
        self.judge_batch_enabled = self._role_batch_enabled(self.judge_config)
        self.judge_adversarial = False
        self._judge_warning = None
        native = (getattr(method_config, "raw_config", {}) or {}).get("native_unified") or {}
        pinned = native.get("budgeting_tokenizer")
        self._tokenizer = get_tokenizer(model_name=self.reader_config.model, prefer_local=pinned is None)
        if isinstance(self._tokenizer, CharEstimationTokenizer):
            raise ValueError("Canonical LoCoMo requires a decodable reader tokenizer")
        self._tokenizer_name = getattr(self._tokenizer, "encoding_name", getattr(self._tokenizer, "model_path", type(self._tokenizer).__name__))
        self._tokenizer_fallback = pinned is None and self._tokenizer_name == "cl100k_base"
        self.collector, self.results, self.build_logs = ResultCollector(), [], []
        self._judge_cache_path = self.output_dir / "native_unified_judge_cache.json"
        self._answers_path = self.output_dir / "native_unified_reader_answers.json"
        self._retrieval_path = self.output_dir / "native_unified_retrieval.json"
        self._batch_stages_path = self.output_dir / "native_unified_batch_stages.json"
        self._logical_usage_path = self.output_dir / "native_unified_logical_usage.json"
        self._progress_path = self.output_dir / "native_unified_context_progress.json"
        memory_source = _kwargs.get("memory_source_run_dir")
        self._memory_source_dir = Path(memory_source) if memory_source else self.output_dir
        self._snapshot_dir = self._memory_source_dir / "native_unified_memory_snapshots"
        self._snapshot_manifest = self._memory_source_dir / "native_unified_memory_manifest.json"
        self._batch_stages: List[Dict[str, Any]] = self._load_batch_stages() if self.batch_api else []
        self._build_identity_value = None
        self._effective_adapter_params_value = None
        self._unit_memory_digests: Dict[str, str] = {}
        self._active_backend = None

    @staticmethod
    def _role_batch_enabled(config) -> bool:
        """Keep Bifrost and NIM-only controls on the real-time client path."""
        return bool(
            config.batch
            and config.think is None
            and config.nim_thinking_enabled is None
            and config.nim_reasoning_budget is None
        )

    def _query_worker_count(self):
        if getattr(self, "batch_api", False) and getattr(self, "batch_mode", "combined") == "sequential":
            return 1
        return max(1, int(getattr(self, "query_workers", getattr(self, "workers", 1))))

    def _query_calls(self, items, call, *, operation, phase="query", ordered=True):
        """Compute concurrently; consumers alone mutate ledgers and artifacts."""
        items = list(items)

        def run(item):
            tracker = get_usage_tracker()
            with tracker.capture() as captured, tracker.phase(phase), tracker.scope(operation):
                result = call(item)
            usage = captured.to_dict()
            return result, merge_usage_stats({
                f"{phase}_phase": usage, "operations": {phase: {operation: usage}},
            })

        count = min(self._query_worker_count(), len(items))
        if count < 2:
            for item in items:
                result, usage = run(item)
                yield item, result, usage
            return
        with ThreadPoolExecutor(max_workers=count) as executor:
            futures = {submit_with_copied_context(executor, run, item): item for item in items}
            first_error = None
            try:
                for future in futures if ordered else as_completed(futures):
                    try:
                        result, usage = future.result()
                    except Exception as exc:
                        first_error = first_error or exc
                        continue
                    yield futures[future], result, usage
                if first_error is not None:
                    raise first_error
            finally:
                for future in futures:
                    future.cancel()

    def _dataset(self):
        evaluation = self.dataset_config.raw_config.get("evaluation", {})
        dataset = LoCoMoDataset(PROJECT_ROOT / self.dataset_config.data_root_dir, {
            "data_file": self.dataset_config.raw_config.get("data", {}).get("data_file", "locomo10.json"),
            "sample_ids": evaluation.get("sample_ids"), "max_samples": evaluation.get("max_samples"),
            "category_filter": evaluation.get("category_filter"), "include_images": evaluation.get("include_images", True),
        })
        dataset.load()
        return dataset

    def _active_queries(self, unit):
        """Return the configured execution scope for one evaluation unit."""
        queries = list(getattr(unit, "queries_to_evaluate", []) or [])
        if self.execute_categories is None:
            return queries
        return [query for query in queries if query.category in self.execute_categories]

    def _full_primary_scope(self, dataset, units) -> bool:
        selected_categories = {
            query.category for unit in units for query in self._active_queries(unit)
        }
        source_sample_count = int(getattr(dataset, "_available_sample_count", len(getattr(dataset, "_samples", {}))))
        selected_sample_count = len(getattr(dataset, "_samples", {}))
        return (
            set(self.primary_categories) == {1, 2, 3, 4}
            and {1, 2, 3, 4}.issubset(selected_categories)
            and selected_sample_count == source_sample_count
        )

    def _implementation_identity(self) -> str:
        """Lightweight method identity without scanning source files."""
        return getattr(getattr(self, "method_config", None), "method_name", "unknown").lower()

    def _effective_adapter_params(self, *, runtime=False) -> Dict[str, Any]:
        """Resolve adapter parameters, keeping worker limits out of identities."""
        cached = None if runtime else getattr(self, "_effective_adapter_params_value", None)
        if cached is None:
            if not hasattr(self, "dataset_config"):
                # Isolated identity tests do not construct an executable
                # adapter. Production always resolves defaults below.
                cached = _identity_value(getattr(getattr(self, "method_config", None), "agent_params", {}))
            else:
                _, params = AgentManager.resolve_effective_init_params(
                    self.method_config, self.dataset_config,
                    # Scheduling limits must not invalidate existing snapshots.
                    workers=getattr(self, "workers", 1) if runtime else 1,
                )
                cached = _identity_value(params)
            if isinstance(cached, dict):
                cached.pop("native_unified_profile", None)
            if not runtime:
                self._effective_adapter_params_value = cached
        return dict(cached)

    def _effective_build_params(self) -> Dict[str, Any]:
        """Keep retrieval-only knobs out of the native memory identity."""
        method = self.method_config.method_name.lower()
        keys = set(self.method_config.build_config or {})
        keys.discard("native_unified_profile")
        effective = self._effective_adapter_params()
        return {key: effective[key] for key in sorted(keys) if key in effective}

    def _effective_embedding_params(self) -> Dict[str, Any]:
        """Select resolved embedding settings without retaining sparse YAML."""
        effective = self._effective_adapter_params()
        resolved = {
            key: effective[key]
            for key in sorted(effective)
            if "embedding" in str(key).lower()
        }
        # Keep the method-level embedding declaration as a fallback for
        # isolated identity callers and adapters that do not project it into
        # constructor kwargs.
        declared = _identity_value(getattr(self.method_config, "embedding", {}))
        if isinstance(declared, dict):
            resolved.update(declared)
        return resolved

    def _build_identity(self, dataset) -> str:
        sources = []
        for unit in dataset.get_evaluation_units():
            conversation = canonical_conversation(str(unit.context_id), unit.sessions_to_inject, unit.metadata["speaker_a"], unit.metadata["speaker_b"])
            sources.append({"context_id": str(unit.context_id), "turns": [turn.__dict__ for turn in conversation.turns]})
        identity = {
            "protocol": PROTOCOL_VERSION,
            "method": self.method_config.method_name,
            "canonical_source": sources,
            "build_config": self._effective_build_params(),
            "memorize_model": _semantic_model_value(
                self.method_config.memorize_model or self.method_config.query_model or self.method_config.model
            ),
            "embedding": self._effective_embedding_params(),
            "native_build_parameters": self._effective_build_params(),
        }
        if self.method_config.method_name.lower() == "memfolio" and record_time_normalization(self.method_config):
            # Raw-date snapshots must not be reused by corrected LoCoMo builds.
            identity["record_time_projection_version"] = MemFolioRetrievalBackend.RECORD_TIME_PROJECTION_VERSION
        from src.method_identity import fingerprint_config
        return _stable_hash(fingerprint_config(identity))

    def _retrieval_identity(self) -> str:
        if not self._build_identity_value:
            raise RuntimeError("Build identity is unavailable before dataset construction")
        state_digests = getattr(self, "_unit_memory_digests", None)
        memory_digest = _stable_hash(dict(sorted(state_digests.items()))) if state_digests else None
        return _stable_hash({
            "protocol": PROTOCOL_VERSION,
            "method": self.method_config.method_name,
            "build_identity": self._build_identity_value,
            "memory_state_digest": memory_digest,
            "retrieval_config": _identity_value(self.method_config.retrieval_config),
            "query_model": _semantic_model_value(self.method_config.query_model or self.method_config.model),
            "embedding": self._effective_embedding_params(),
            "native_retrieval_parameters": self._effective_adapter_params(),
            "context_budget_tokens": self.context_budget,
            "budgeting_tokenizer": {"name": self._tokenizer_name, "version": getattr(tiktoken, "__version__", "unknown")},
            "renderer_version": RENDERER_VERSION,
        })

    def _progress_identity(self) -> str:
        """Semantic identity for completed sequential contexts."""
        method_config = getattr(self, "method_config", None)
        reader_identity = self._reader_identity() if hasattr(self, "reader_config") else None
        judge_identity = self._judge_identity() if hasattr(self, "judge_config") else None
        return _stable_hash({
            "build_identity": self._build_identity_value,
            "retrieval_config": _identity_value(getattr(method_config, "retrieval_config", {})),
            "query_model": _semantic_model_value(getattr(method_config, "query_model", None) or getattr(method_config, "model", None)),
            "native_retrieval_parameters": self._effective_adapter_params(),
            "context_budget_tokens": getattr(self, "context_budget", DEFAULT_CONTEXT_BUDGET_TOKENS),
            "budgeting_tokenizer": {"name": getattr(self, "_tokenizer_name", None), "version": getattr(tiktoken, "__version__", "unknown")},
            "renderer_version": RENDERER_VERSION,
            "reader_identity": reader_identity,
            "judge_identity": judge_identity,
            "judge_policy": {
                "enabled": getattr(self, "judge_enabled", None),
                "required": getattr(self, "judge_required", None),
                "include_adversarial": getattr(self, "judge_adversarial", None),
            },
            "execution_scope": {"primary_categories": getattr(self, "primary_categories", None), "execute_categories": getattr(self, "execute_categories", None)},
            "dataset_scope": _identity_value({
                key: value for key, value in (getattr(getattr(self, "dataset_config", None), "raw_config", {}).get("evaluation", {}) or {}).items()
                if key in {"category_filter", "sample_ids", "max_samples", "execute_categories", "primary_categories"}
            }),
        })

    def _reader_identity(self) -> str:
        return _stable_hash({"reader": _semantic_model_value(self.reader_config), "answer_prompt_profile": ANSWER_PROMPT_PROFILE, "answer_prompt_version": ANSWER_PROMPT_VERSION})

    def _judge_identity(self) -> str:
        """Identity for common-judge cache compatibility only."""
        return _stable_hash({
            "judge": _semantic_model_value(self.judge_config),
            "prompt_version": JUDGE_PROMPT_VERSION,
        })

    def _reader_request_identity(self, question: str, rendered_evidence: str) -> str:
        return _stable_hash({
            "question": question,
            "rendered_evidence_sha256": hashlib.sha256(rendered_evidence.encode("utf-8")).hexdigest(),
            "reader_identity": self._reader_identity(),
        })

    def _logical_retrieval_identity(self) -> str:
        """Keep isolated unit fixtures from requiring a constructed dataset."""
        return self._retrieval_identity() if getattr(self, "_build_identity_value", None) else "uninitialized"

    def _truncate(self, value: str, tokens: int) -> str:
        return self._tokenizer.decode(self._tokenizer.encode(value)[:tokens])

    def _pack_for_reader(self, backend, evidence, budget_tokens: int):
        """Pack evidence under the one hard canonical evidence budget."""
        if any(not item.source_turn_ids for item in evidence):
            raise ValueError("Native retrieval produced evidence without source-turn provenance")
        packed, rendered_tokens = pack_evidence(
            evidence, budget_tokens,
            lambda text: len(self._tokenizer.encode(text)), self._truncate,
            render_evidence,
        )
        return packed, rendered_tokens

    def _evidence_budget(self, backend, question: str = "") -> int:
        """Return this method's configured cap; backend overrides are forbidden."""
        if getattr(backend, "evidence_budget_tokens", None) is not None:
            raise ValueError("Canonical LoCoMo evaluation forbids backend evidence budget overrides")
        return self.context_budget

    def _reader(self):
        api = get_api_config()
        api_key, base_url = _provider_credentials(self.reader_config.provider, api)
        return CommonReader(self.reader_config, api_key=api_key, base_url=base_url)

    def _judge(self):
        api = get_api_config()
        api_key, base_url = _provider_credentials(self.judge_config.provider, api, judge=True)
        return CommonJudge(self.judge_config, api_key=api_key, base_url=base_url)

    def _load_json(self, path: Path, label: str) -> Dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Native-Unified {label} is missing or invalid") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Native-Unified {label} must be a JSON object")
        return payload

    def _load_judge_cache(self) -> Dict[str, Any]:
        return self._load_json(self._judge_cache_path, "judge cache") if self._judge_cache_path.exists() else {}

    def _load_batch_stages(self) -> List[Dict[str, Any]]:
        """Restore compact batch telemetry when a logical run is resumed."""
        if self._batch_stages_path.is_file():
            payload = self._load_json(self._batch_stages_path, "batch-stage ledger")
            stages = payload.get("stages")
            if payload.get("schema_version") != 1 or not isinstance(stages, list):
                raise ValueError("Native-Unified batch-stage ledger has an invalid schema")
            if not all(isinstance(stage, dict) for stage in stages):
                raise ValueError("Native-Unified batch-stage ledger contains an invalid stage")
            return [dict(stage) for stage in stages]
        # Upgrade a pre-ledger resumed run once, but do not treat arbitrary
        # sibling result files as a source of truth.
        if not self.resume:
            return []
        result_paths = sorted(self.output_dir.glob("*_result.json"))
        if len(result_paths) != 1:
            return []
        try:
            result = self._load_json(result_paths[0], "prior result")
        except ValueError:
            return []
        stages = ((result.get("run_metadata") or {}).get("stage_usage") or {}).get("batch_stages")
        return [dict(stage) for stage in stages] if isinstance(stages, list) and all(
            isinstance(stage, dict) for stage in stages
        ) else []

    def _save_batch_stages(self) -> None:
        if not hasattr(self, "_batch_stages_path"):
            return
        atomic_dump_json(self._batch_stages_path, {
            "schema_version": 1,
            "stages": self._batch_stages,
        })

    def _record_batch_stage(self, summary: Dict[str, Any]) -> None:
        """Replace collected telemetry for the same durable lifecycle stage."""
        stage = summary.get("stage")
        manifest = summary.get("manifest_path")
        for index, existing in enumerate(self._batch_stages):
            if existing.get("stage") == stage and existing.get("manifest_path") == manifest:
                self._batch_stages[index] = summary
                self._save_batch_stages()
                return
        self._batch_stages.append(summary)
        self._save_batch_stages()

    def _load_logical_usage_records(self) -> Dict[str, Dict[str, Any]]:
        if not getattr(self, "_logical_usage_path", None) or not self._logical_usage_path.is_file():
            return {}
        payload = self._load_json(self._logical_usage_path, "logical usage ledger")
        if payload.get("schema_version") != 1 or not isinstance(payload.get("records", {}), dict):
            raise ValueError("Native-Unified logical usage ledger has an invalid schema")
        self._discarded_attempt_records = dict(payload.get("discarded_records") or {})
        self._logical_usage_unavailable = [
            {"key": key, "identity": value.get("identity"), "phase": value.get("phase"), "operation": value.get("operation"), "context_id": value.get("context_id"), "query_id": value.get("query_id"), "request_id": value.get("request_id"), "usage_available": False}
            for key, value in payload["records"].items()
            if not value.get("usage_available", isinstance(value.get("usage"), dict))
        ]
        return {str(key): dict(value) for key, value in payload["records"].items() if isinstance(value, dict)}

    def _record_logical_usage(self, key: str, **record) -> None:
        if not hasattr(self, "_logical_usage_records"):
            self._logical_usage_records = self._load_logical_usage_records()
        usage_available = bool(record.get("usage_available")) and isinstance(record.get("usage"), dict)
        existing = self._logical_usage_records.get(str(key), {})
        if existing.get("usage_available") and not usage_available:
            usage_available = True
            record["usage"] = existing.get("usage")
        normalized = {name: value for name, value in record.items() if name != "usage"}
        normalized["usage_available"] = usage_available
        normalized["usage"] = record.get("usage")
        normalized["key"] = str(key)
        if existing == normalized:
            return
        # A logical key names one call. Replays replace identical ownership
        # metadata and usage instead of adding another copy.
        self._logical_usage_records[str(key)] = normalized
        self._logical_usage_unavailable = [item for item in getattr(self, "_logical_usage_unavailable", []) if item.get("key") != str(key)]
        if not usage_available:
            self._logical_usage_unavailable.append({name: normalized.get(name) for name in ("key", "identity", "phase", "operation", "context_id", "query_id", "request_id", "usage_available")})
        self._logical_usage_dirty = True
        self._save_logical_usage(force=False)

    def _checkpoint(self, name, save, *, changed=False, force=False) -> None:
        """Bound synchronous checkpoint writes; retain dirty state on failure."""
        if not hasattr(self, "_checkpoints"):
            self._checkpoints = {}
        now = time.monotonic()
        state = self._checkpoints.setdefault(name, {"changes": 0, "saved_at": now})
        state["changes"] += int(changed)
        if state["changes"] and (
            force or state["changes"] >= self.CHECKPOINT_RECORDS
            or now - state["saved_at"] >= self.CHECKPOINT_SECONDS
        ):
            save()
            state.update(changes=0, saved_at=time.monotonic())

    def _save_logical_usage(self, *, force=True) -> None:
        if not hasattr(self, "_logical_usage_records"):
            self._logical_usage_records = self._load_logical_usage_records()
        if not getattr(self, "_logical_usage_path", None):
            return
        def save():
            atomic_dump_json(self._logical_usage_path, {
                "schema_version": 1,
                "records": self._logical_usage_records,
                "discarded_records": getattr(self, "_discarded_attempt_records", {}),
            })
            self._logical_usage_dirty = False

        self._checkpoint("usage", save, changed=not force, force=force)
        # Explicit boundaries also publish a newly-created empty ledger.
        if force and (getattr(self, "_logical_usage_dirty", False)
                      or not self._logical_usage_path.exists()):
            save()

    def _logical_usage(self) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
        if not hasattr(self, "_logical_usage_records"):
            self._logical_usage_records = self._load_logical_usage_records()
        active = [record.get("usage") for record in self._logical_usage_records.values() if record.get("usage_available") and isinstance(record.get("usage"), dict)]
        return merge_usage_stats(*active), list(getattr(self, "_logical_usage_unavailable", []))

    def _discarded_usage(self) -> Dict[str, Any]:
        discarded = getattr(self, "_discarded_attempt_records", {})
        return merge_usage_stats(*(record.get("usage") for record in discarded.values() if record.get("usage_available") and isinstance(record.get("usage"), dict)))

    def _save_retrieval(self, pending: Dict[str, Dict[str, Any]]) -> None:
        records = {}
        if getattr(self, "batch_mode", "combined") == "sequential" and self._retrieval_path.exists():
            records.update(self._load_json(self._retrieval_path, "retrieval artifact").get("records", {}))
        for request_id, item in pending.items():
            query = item["query"]
            records[request_id] = {"query_id": query.query_id, "context_id": item["context_id"], "query_type": query.query_type, "category": query.category, "evidence": [_sanitize_behavior_config(evidence.__dict__) for evidence in item["evidence"]], "native_metadata": _sanitize_behavior_config(item.get("native_metadata", {})), "native_retrieved_item_count": item.get("native_retrieved_item_count", 0), "packed_item_count": len(item["evidence"]), "raw_evidence_text_tokens": item["raw_evidence_text_tokens"], "rendered_context_tokens": item["rendered_context_tokens"], "context_budget_tokens": item.get("context_budget_tokens", self.context_budget), "requested_context_budget_tokens": item.get("requested_context_budget_tokens", self.context_budget), "effective_evidence_budget_tokens": item.get("effective_evidence_budget_tokens", self.context_budget), "backend_budget_override": False, "final_evidence_truncated": item["final_evidence_truncated"], "rendered_evidence_sha256": item["rendered_evidence_sha256"], "reader_request_identity": item["reader_request_identity"], "native_retrieval_time_seconds": item["native_retrieval_time_seconds"], "evidence_packing_time_seconds": item.get("evidence_packing_time_seconds", 0.0), "reader_preparation_time_seconds": item.get("reader_preparation_time_seconds", 0.0), "local_query_preparation_time_seconds": item.get("local_query_preparation_time_seconds", 0.0), "build_time": item["build_time"]}
            records[request_id]["gold_evidence_annotations"] = getattr(query, "evidence", None)
            records[request_id]["support_metric_version"] = SUPPORT_METRIC_VERSION
            records[request_id]["locomo_retrieval_quality"] = self._support_quality(query, item)
            records[request_id]["renderer_version"] = RENDERER_VERSION
            records[request_id]["budgeting_tokenizer"] = {"name": getattr(self, "_tokenizer_name", None), "version": getattr(tiktoken, "__version__", "unknown")}
            retrieval_config = self.method_config.retrieval_config or {}
            build_config = self.method_config.build_config or {}
            records[request_id]["retrieval_unit"] = (
                item["evidence"][0].native_type if item["evidence"] else
                "memory"
            )
            records[request_id]["top_k"] = retrieval_config.get("top_k", build_config.get("top_k", retrieval_config.get("retrieve_num", build_config.get("retrieve_num"))))
            records[request_id]["retrieval_configuration"] = _identity_value({**build_config, **retrieval_config})
        atomic_dump_json(self._retrieval_path, {"schema_version": 2, "retrieval_identity": self._retrieval_identity(), "primary_categories": self.primary_categories, "execute_categories": self.execute_categories, "records": records})

    def _restore_answers(self, pending: Dict[str, Dict[str, Any]], *, with_usage: bool = False):
        if not self._answers_path.exists():
            return ({}, {}) if with_usage else {}
        try:
            payload = self._load_json(self._answers_path, "reader answer cache")
        except ValueError:
            return ({}, {}) if with_usage else {}
        if payload.get("reader_identity") != self._reader_identity() or not isinstance(payload.get("answers"), dict):
            return ({}, {}) if with_usage else {}
        restored, usage = {}, {}
        for request_id, item in pending.items():
            cached = payload["answers"].get(request_id)
            if isinstance(cached, dict) and cached.get("request_identity") == item["reader_request_identity"] and isinstance(cached.get("answer"), str):
                restored[request_id] = cached["answer"]
                cached_usage = cached.get("usage")
                usage[request_id] = cached_usage if isinstance(cached_usage, dict) else None
        return (restored, usage) if with_usage else restored

    def _save_answers(self, answers: Dict[str, str], pending: Dict[str, Dict[str, Any]], usage: Dict[str, Dict[str, Any] | None] | None = None) -> None:
        usage = usage or {}
        records = {}
        if getattr(self, "batch_mode", "combined") == "sequential" and self._answers_path.exists():
            old = self._load_json(self._answers_path, "reader answer cache")
            if old.get("reader_identity") == self._reader_identity():
                records.update(old.get("answers", {}))
        records.update({
            request_id: {
                "request_identity": pending[request_id]["reader_request_identity"],
                "rendered_evidence_sha256": pending[request_id]["rendered_evidence_sha256"],
                "answer": answer,
                "usage": usage.get(request_id),
                "usage_available": isinstance(usage.get(request_id), dict),
                "context_id": str(pending[request_id].get("context_id")),
                "query_id": str(getattr(pending[request_id].get("query"), "query_id", "")),
            }
            for request_id, answer in answers.items()
        })
        atomic_dump_json(self._answers_path, {"schema_version": 4, "reader_identity": self._reader_identity(), "primary_categories": self.primary_categories, "execute_categories": self.execute_categories, "answers": records})

    def _log(self, message: str, level: str = "INFO") -> None:
        if getattr(self, "verbose", True):
            tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] [{level}] {message}", file=sys.stdout)
        if getattr(self, "logger", None):
            log_func = getattr(self.logger, level.lower(), self.logger.info)
            log_func(message)

    def _batch_stage(self, owner, prepared: Dict[str, Dict[str, Any]], *, stage: str, usage_phase: str, operation: str, prefix: str, config: Dict[str, Any], response_validator=None) -> Dict[str, Any]:
        if not prepared:
            return {}
        manifest = scoped_manifest_path(self.output_dir / "batch", f"locomo_native_unified_{prefix}", model=config["model"], config_hash=_stable_hash(config)[:16])
        client = create_batch_client(owner.client, gcs_uri=self.batch_gcs_uri, manifest_path=manifest, wait=self.batch_wait, config_hash=_stable_hash(config), progress_callback=self._log)
        existing_stage = False
        prior_retries = set()
        if manifest.is_file():
            try:
                prior_job = self._load_json(manifest, "batch manifest").get("jobs", {}).get(stage)
                if isinstance(prior_job, dict):
                    existing_stage = True
                    for r in prior_job.get("retries", []):
                        if isinstance(r, dict) and "stage" in r:
                            prior_retries.add(r["stage"])
            except ValueError:
                # The client performs the authoritative manifest validation.
                # Do not call historical collection a fresh provider request.
                existing_stage = True
        requests = [
            BatchChatRequest(
                request_id=request_id,
                messages=item["prepared"]["messages"],
                temperature=item["prepared"].get("temperature", config["temperature"]),
                max_tokens=item["prepared"].get("max_tokens", config["max_tokens"]),
                reasoning_effort=item["prepared"].get("reasoning_effort"),
                response_format=item["prepared"].get("response_format"),
                phase=stage,
                accounting_phase=usage_phase,
                operation=operation,
                metadata=item.get("metadata", {}),
            )
            for request_id, item in prepared.items()
        ]
        tracker = get_usage_tracker()
        usage_before = tracker.get_stats()
        started = time.perf_counter()
        if response_validator is None:
            responses = run_batch_stage(self, client, stage, requests, desc=f"{prefix.replace('_', ' ').title()} (batch)")
        else:
            responses = run_batch_stage(self, client, stage, requests, desc=f"{prefix.replace('_', ' ').title()} (batch)", response_validator=response_validator)
        if existing_stage:
            self._replayed_batch_invocation_usage = getattr(
                self, "_replayed_batch_invocation_usage", []
            )
            new_retry_request_ids = set()
            if manifest.is_file():
                try:
                    updated_job = self._load_json(manifest, "batch manifest").get("jobs", {}).get(stage)
                    if isinstance(updated_job, dict):
                        for r in updated_job.get("retries", []):
                            if isinstance(r, dict) and r.get("stage") not in prior_retries:
                                new_retry_request_ids.update(r.get("request_ids", []))
                except Exception:
                    pass
            replayed_stats_list = []
            for request_id, response in responses.items():
                if request_id not in new_retry_request_ids:
                    if _usage_is_available(response):
                        replayed_stats_list.append(_usage_stats_for_response(response, usage_phase, operation))
            if replayed_stats_list:
                self._replayed_batch_invocation_usage.append(merge_usage_stats(*replayed_stats_list))

        response_durations = [
            float(response.duration_seconds)
            for response in responses.values()
            if getattr(response, "per_request_latency_available", False)
            and getattr(response, "duration_seconds", None) is not None
        ]
        failed_count = sum(bool(getattr(response, "status", None)) for response in responses.values())
        summary = {
            "stage": stage,
            "accounting_phase": usage_phase,
            "provider": config.get("provider"),
            "model": config["model"],
            "request_count": len(requests),
            "successful_count": len(responses) - failed_count,
            "missing_count": len(set(prepared) - set(responses)),
            "failed_count": failed_count,
            # This is collection/submission wall time for this invocation;
            # a cloud job's durable lifecycle duration is merged below.
            "collection_wall_time_seconds": time.perf_counter() - started,
            "manifest_path": str(manifest.relative_to(self.output_dir)),
            # A cloud batch wall time is not a per-request model latency.
            "per_request_latency_unavailable_for_batch": not response_durations,
            "recovered_existing_stage": existing_stage,
        }
        if response_durations:
            summary["per_request_latency_seconds"] = self._distribution(response_durations)
        if hasattr(client, "get_stage_summaries"):
            for item in client.get_stage_summaries():
                if item.get("stage") == stage:
                    summary.update({key: value for key, value in item.items() if key not in {"requests", "responses"}})
        batch_wall_time = summary.get("batch_end_to_end_wall_time_seconds")
        summary["end_to_end_wall_time_seconds"] = (
            batch_wall_time if isinstance(batch_wall_time, (int, float))
            else summary["collection_wall_time_seconds"]
        )
        self._record_batch_stage(summary)
        return responses

    @staticmethod
    def _response_text(response):
        if isinstance(response, str):
            return response
        if getattr(response, "status", None):
            raise RuntimeError(f"Batch request failed: {response.status}")
        return response.content

    def _backend(self):
        capability = backend_capability(self.method_config)
        if capability["native_unified_support"] != "supported":
            raise ValueError(f"Native-Unified backend is unsupported for this configuration: {capability}")
        manager = None
        if self.method_config.method_name.lower() == "memfolio":
            manager = AgentManager(
                self.method_config, self.dataset_config,
                workers=getattr(self, "workers", 1),
            )
        return create_backend(self.method_config.method_name, self.method_config, manager)

    def _build_unit(self, backend, unit, *, save_snapshot: bool, unit_idx: int = 1, total_units: int = 1) -> None:
        self._log(f"Building native memory for context {unit.context_id} ({unit_idx}/{total_units})...")
        conversation = canonical_conversation(str(unit.context_id), unit.sessions_to_inject, unit.metadata["speaker_a"], unit.metadata["speaker_b"])
        if hasattr(backend, "progress_callback"):
            backend.verbose = getattr(self, "verbose", True)
        tracker, before = get_usage_tracker(), get_usage_tracker().get_stats()
        started = time.perf_counter()
        with progress_bar(
            self, 1, f"Memory build [context {unit.context_id}]", unit="context",
            enabled=getattr(self, "verbose", True) and not hasattr(backend, "progress_callback"),
        ) as build_progress:
            with tracker.phase("memorize"), tracker.scope("native_build"):
                build = backend.build(conversation)
            build_progress.update(1)
        invocation_usage = diff_usage_stats(tracker.get_stats(), before)
        elapsed, delta = time.perf_counter() - started, invocation_usage
        self._log(f"Built native memory for context {unit.context_id} ({build.memory_item_count} items in {elapsed:.1f}s)")
        self._record_logical_usage(
            f"build:{self._build_identity_value}:{unit.context_id}",
            identity=self._build_identity_value, phase="memorize", operation="native_build",
            usage=invocation_usage, usage_available=_stats_usage_is_available(invocation_usage),
            context_id=unit.context_id,
            request_id=f"build:{self._build_identity_value}:{unit.context_id}",
        )
        if not hasattr(self, "_unit_memory_digests"):
            self._unit_memory_digests = {}
        if hasattr(backend, "memory_state_digest") and callable(backend.memory_state_digest):
            try:
                digest = backend.memory_state_digest()
                if digest is not None:
                    self._unit_memory_digests[str(unit.context_id)] = digest
            except Exception:
                pass
        snapshot_reference = None
        snapshot_record = None
        if save_snapshot and getattr(backend, "supports_snapshot", False):
            self._snapshot_dir.mkdir(parents=True, exist_ok=True)
            path = self._snapshot_dir / f"{_stable_hash(str(unit.context_id))[:16]}.json"
            backend.save_snapshot(path)
            self._log(f"Saved memory snapshot for context {unit.context_id} to {path.name}")
            snapshot_reference = str(path.relative_to(self.output_dir))
            snapshot_bytes = path.read_bytes()
            try:
                snapshot_payload = json.loads(snapshot_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Native-Unified backend wrote an invalid JSON snapshot") from exc
            from benchmarks.snapshot_artifacts import memory_state_embedding_artifact_paths
            sidecar_paths = memory_state_embedding_artifact_paths(
                snapshot_payload.get("native_memory_state", {}), path
            )
            sidecars = []
            out_root = self.output_dir.resolve()
            for sp in sidecar_paths:
                if not sp.resolve().is_relative_to(out_root):
                    raise ValueError(f"Snapshot sidecar escapes output directory: {sp}")
                if not sp.is_file():
                    raise ValueError(f"Snapshot sidecar missing after save: {sp}")
                sp_bytes = sp.read_bytes()
                sidecars.append({
                    "path": str(sp.relative_to(self.output_dir)),
                    "sha256": hashlib.sha256(sp_bytes).hexdigest(),
                    "size_bytes": len(sp_bytes),
                })
            snapshot_record = {
                "context_id": str(unit.context_id),
                "path": snapshot_reference,
                "sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
                "size_bytes": len(snapshot_bytes),
                "sidecars": sidecars,
                "snapshot_schema_version": snapshot_payload.get("schema_version"),
                "logical_build_wall_time_seconds": elapsed,
                "snapshot_restore_wall_time_seconds": None,
                "memorize_usage_delta": delta.get("memorize_phase", {}),
                "backend_build_metadata": build.metadata,
                "memory_state_digest": self._unit_memory_digests.get(str(unit.context_id)),
            }
        self.build_logs.append({
            "reporting_kind": "native_unified",
            "unit_id": unit.unit_id,
            "context_id": unit.context_id,
            "source_session_ids": [str(session.session_id) for session in unit.sessions_to_inject],
            "session_count": len(unit.sessions_to_inject),
            "canonical_source_turn_count": len(conversation.turns),
            "native_memory_item_count": build.memory_item_count,
            "build_wall_time_seconds": elapsed,
            "logical_build_wall_time_seconds": elapsed,
            "snapshot_restore_wall_time_seconds": None,
            "backend_provenance": getattr(backend, "provenance", {}),
            "backend_capability": backend_capability(self.method_config),
            "backend_build_metadata": build.metadata,
            "memorize_usage_delta": delta.get("memorize_phase", {}),
            "snapshot_path": snapshot_reference,
            "snapshot_record": snapshot_record,
            "memory_state_digest": self._unit_memory_digests.get(str(unit.context_id)),
            "restored_from_snapshot": False,
        })
        self._save_logical_usage()

    def _invalidate_unit(self, context_id: Any) -> None:
        """Cascade invalidation across logical usage, answers, retrieval, and judge cache."""
        target = str(context_id)
        if not hasattr(self, "_logical_usage_records"):
            self._logical_usage_records = self._load_logical_usage_records()
        if not hasattr(self, "_discarded_attempt_records"):
            self._discarded_attempt_records = {}
        if not hasattr(self, "_logical_usage_unavailable"):
            self._logical_usage_unavailable = []

        keys_to_discard = []
        ledger_mutated = False
        for key, record in list(self._logical_usage_records.items()):
            rec_owners = record.get("owners")
            rec_ctxs = record.get("context_ids")
            rec_ctx = record.get("context_id")

            if rec_owners is not None and isinstance(rec_owners, list):
                has_target = any(isinstance(o, dict) and str(o.get("context_id")) == target for o in rec_owners)
                if has_target:
                    remaining_owners = [o for o in rec_owners if isinstance(o, dict) and str(o.get("context_id")) != target]
                    if remaining_owners:
                        record["owners"] = remaining_owners
                        record["context_ids"] = list(dict.fromkeys(str(o["context_id"]) for o in remaining_owners if o.get("context_id")))
                        record["query_ids"] = list(dict.fromkeys(str(o["query_id"]) for o in remaining_owners if o.get("query_id")))
                        if rec_ctx is not None and str(rec_ctx) == target:
                            record["context_id"] = record["context_ids"][0] if record["context_ids"] else None
                        ledger_mutated = True
                    else:
                        keys_to_discard.append(key)
                continue

            if rec_ctxs is not None and isinstance(rec_ctxs, list):
                if target in [str(c) for c in rec_ctxs]:
                    remaining_ctxs = [str(c) for c in rec_ctxs if str(c) != target]
                    if remaining_ctxs:
                        record["context_ids"] = remaining_ctxs
                        if rec_ctx is not None and str(rec_ctx) == target:
                            record["context_id"] = remaining_ctxs[0]
                        ledger_mutated = True
                    else:
                        keys_to_discard.append(key)
                continue

            if rec_ctx is not None:
                if str(rec_ctx) == target:
                    keys_to_discard.append(key)
                continue

            if f":{target}" in key or f"_{target}_" in key:
                keys_to_discard.append(key)

        for key in keys_to_discard:
            record = self._logical_usage_records.pop(key)
            existing_attempts = [
                k for k in self._discarded_attempt_records
                if k == key or k.startswith(f"{key}:discarded:")
            ]
            seq = len(existing_attempts) + 1
            discarded_key = f"{key}:discarded:{seq}"
            record["discarded_sequence"] = seq
            record["original_logical_key"] = key
            self._discarded_attempt_records[discarded_key] = record

        self._logical_usage_unavailable = [
            item for item in self._logical_usage_unavailable
            if item.get("key") not in keys_to_discard
        ]

        if hasattr(self, "_answers_path") and self._answers_path.is_file():
            try:
                answers_payload = self._load_json(self._answers_path, "reader answer cache")
                answers = answers_payload.get("answers") or {}
                remaining_answers = {}
                for req_id, ans_record in answers.items():
                    ans_ctx = ans_record.get("context_id") if isinstance(ans_record, dict) else None
                    if ans_ctx is not None:
                        if str(ans_ctx) != target:
                            remaining_answers[req_id] = ans_record
                    elif f":{target}:" not in req_id and not req_id.endswith(f":{target}"):
                        remaining_answers[req_id] = ans_record
                if len(remaining_answers) != len(answers):
                    answers_payload["answers"] = remaining_answers
                    atomic_dump_json(self._answers_path, answers_payload)
            except Exception:
                pass

        if hasattr(self, "_retrieval_path") and self._retrieval_path.is_file():
            try:
                retrieval_payload = self._load_json(self._retrieval_path, "retrieval cache")
                records = retrieval_payload.get("records") or {}
                if isinstance(records, dict):
                    remaining_records = {
                        req_id: rec for req_id, rec in records.items()
                        if str(rec.get("context_id")) != target
                    }
                    if len(remaining_records) != len(records):
                        retrieval_payload["records"] = remaining_records
                        atomic_dump_json(self._retrieval_path, retrieval_payload)
            except Exception:
                pass

        if hasattr(self, "_judge_cache_path") and self._judge_cache_path.is_file():
            try:
                judge_cache = self._load_json(self._judge_cache_path, "judge cache")
                remaining_cache = {}
                cache_changed = False
                target_query_ids = set()
                if hasattr(self, "dataset") and hasattr(self.dataset, "get_evaluation_units"):
                    for u in self.dataset.get_evaluation_units():
                        if str(u.context_id) == target:
                            target_query_ids.update(str(q.query_id) for q in getattr(u, "queries", []))
                            target_query_ids.update(str(q.query_id) for q in getattr(u, "queries_to_evaluate", []))

                for j_id, j_record in judge_cache.items():
                    if not isinstance(j_record, dict):
                        continue
                    owners = j_record.get("owners")
                    j_ctxs = j_record.get("context_ids")
                    j_qids = j_record.get("query_ids")
                    if owners is not None and isinstance(owners, list):
                        has_target = any(isinstance(o, dict) and str(o.get("context_id")) == target for o in owners)
                        if has_target:
                            cache_changed = True
                            remaining_owners = [o for o in owners if isinstance(o, dict) and str(o.get("context_id")) != target]
                            if remaining_owners:
                                j_record["owners"] = remaining_owners
                                j_record["context_ids"] = list(dict.fromkeys(str(o["context_id"]) for o in remaining_owners if o.get("context_id")))
                                j_record["query_ids"] = list(dict.fromkeys(str(o["query_id"]) for o in remaining_owners if o.get("query_id")))
                                remaining_cache[j_id] = j_record
                        else:
                            remaining_cache[j_id] = j_record
                    elif j_ctxs is not None and isinstance(j_ctxs, list):
                        if target in [str(c) for c in j_ctxs]:
                            cache_changed = True
                            updated_ctxs = [str(c) for c in j_ctxs if str(c) != target]
                            if updated_ctxs:
                                j_record["context_ids"] = updated_ctxs
                                if j_qids is not None and isinstance(j_qids, list):
                                    j_record["query_ids"] = [str(q) for q in j_qids if str(q) not in target_query_ids]
                                remaining_cache[j_id] = j_record
                        else:
                            remaining_cache[j_id] = j_record
                    else:
                        remaining_cache[j_id] = j_record
                if cache_changed or len(remaining_cache) != len(judge_cache):
                    atomic_dump_json(self._judge_cache_path, remaining_cache)
            except Exception:
                pass

        if hasattr(self, "build_logs"):
            self.build_logs = [
                log for log in self.build_logs
                if str(log.get("context_id")) != target
            ]
        if hasattr(self, "_unit_memory_digests") and target in self._unit_memory_digests:
            del self._unit_memory_digests[target]

        if ledger_mutated or keys_to_discard:
            self._logical_usage_dirty = True
        self._save_logical_usage()

    def _invalidate_unit_logical_usage(self, context_id: Any) -> None:
        self._invalidate_unit(context_id)


    def _save_snapshot_manifest(self) -> None:
        snapshots = [log.get("snapshot_record") for log in self.build_logs]
        if not snapshots or any(not isinstance(snapshot, dict) for snapshot in snapshots):
            raise ValueError("Native-Unified memory stage did not produce every required snapshot")
        atomic_dump_json(self._snapshot_manifest, {
            "schema_version": 2,
            "build_identity": self._build_identity_value,
            "method": self.method_config.method_name,
            "implementation_identity": self._implementation_identity(),
            "snapshots": snapshots,
            "memory_artifact_sha256": _stable_hash([
                {
                    "context_id": snapshot["context_id"],
                    "sha256": snapshot["sha256"],
                    "sidecars": snapshot.get("sidecars", []),
                }
                for snapshot in sorted(snapshots, key=lambda value: str(value["context_id"]))
            ]),
        })

    def _source_artifact_references(self) -> Dict[str, str]:
        """Reference the memory artifacts imported by a query-only run."""
        if self.execution_stage != "query":
            return {}
        candidates = {
            "source_memory_snapshot_manifest": self._snapshot_manifest,
            "source_memory_build": next(
                iter(sorted(self._memory_source_dir.glob("*_memory_build.json"))), None,
            ),
        }
        references = {}
        for name, path in candidates.items():
            if path is not None and Path(path).is_file():
                references[name] = os.path.relpath(Path(path), self.output_dir)
        return references

    def _load_snapshot(self, backend, unit) -> None:
        manifest = self._load_json(self._snapshot_manifest, "memory snapshot manifest")
        if manifest.get("schema_version") != 2:
            if not getattr(self, "dry_run", False):
                raise ValueError("Native-Unified memory snapshot manifest lacks required integrity schema")
            path = self._snapshot_dir / f"{_stable_hash(str(unit.context_id))[:16]}.json"
            if not path.is_file():
                raise ValueError(f"Native-Unified memory snapshot is missing for context {unit.context_id}")
            backend.load_snapshot(path)
            return {"context_id": str(unit.context_id), "path": str(path)}
        if (
            manifest.get("build_identity") != self._build_identity_value
            or normalize_method_name(manifest.get("method")) != normalize_method_name(self.method_config.method_name)
        ):
            if not getattr(self, "dry_run", False):
                raise ValueError("Native-Unified memory snapshot is incompatible with current source/build configuration")
        record = next((item for item in manifest.get("snapshots", []) if isinstance(item, dict) and str(item.get("context_id")) == str(unit.context_id)), None)
        if not isinstance(record, dict):
            raise ValueError(f"Native-Unified memory snapshot lacks context {unit.context_id}")
        relative_path = record.get("path")
        if not isinstance(relative_path, str) or Path(relative_path).is_absolute():
            raise ValueError("Native-Unified snapshot manifest contains an invalid path")
        path = (self._memory_source_dir / relative_path).resolve()
        memory_root = self._memory_source_dir.resolve()
        if not path.is_relative_to(memory_root):
            raise ValueError("Native-Unified snapshot manifest path escapes its memory run")
        if not path.is_file():
            raise ValueError(f"Native-Unified memory snapshot is missing for context {unit.context_id}")
        for sidecar in record.get("sidecars", []):
            s_rel = sidecar.get("path")
            if not isinstance(s_rel, str) or Path(s_rel).is_absolute():
                raise ValueError(f"Invalid sidecar path in snapshot record: {s_rel}")
            s_path = (self._memory_source_dir / s_rel).resolve()
            if not s_path.is_relative_to(memory_root):
                raise ValueError(f"Snapshot sidecar escapes memory root: {s_path}")
            if not s_path.is_file():
                raise ValueError(f"Snapshot sidecar is missing: {s_path}")
        backend.load_snapshot(path)
        if not hasattr(self, "_unit_memory_digests"):
            self._unit_memory_digests = {}
        if hasattr(backend, "memory_state_digest") and callable(backend.memory_state_digest):
            try:
                backend_digest = backend.memory_state_digest()
                if backend_digest is not None:
                    self._unit_memory_digests[str(unit.context_id)] = backend_digest
            except Exception:
                pass
        return record

    def _retrieve_unit(self, backend, unit, reader, pending, *, retrieve=None, started=None) -> None:
        active_queries = self._active_queries(unit)
        total_queries = len(active_queries)
        self._log(f"Retrieving for context {unit.context_id} ({total_queries} queries)...")
        unit_retrieval_started = time.perf_counter()
        shared = None

        def prepare(query):
            nonlocal shared
            context_budget = self._evidence_budget(backend, query.question)
            retrieval_started = time.perf_counter()
            retrieved = retrieve(query) if retrieve else backend.retrieve(query.question)
            retrieval_elapsed = time.perf_counter() - (started[query.query_id] if started else retrieval_started)
            if retrieve is not None:
                query_pending = {}
                self._add_retrieved_query(unit, query, reader, query_pending, retrieved, retrieval_elapsed)
                return query_pending.get(make_request_id("native-reader", f"{unit.context_id}:{query.query_id}"))
            packing_started = time.perf_counter()
            cacheable = getattr(backend, "context_mode", None) == "fixed_budget_chronological"
            if cacheable and shared is not None:
                packed, rendered, rendered_tokens, raw_tokens = shared
            else:
                packed, rendered_tokens = self._pack_for_reader(backend, retrieved.evidence, context_budget)
                rendered = render_evidence(packed)
                raw_tokens = sum(len(self._tokenizer.encode(item.text)) for item in packed)
                if len(self._tokenizer.encode(rendered)) != rendered_tokens or rendered_tokens > context_budget:
                    raise RuntimeError("Native-Unified renderer budget invariant failed")
                if cacheable:
                    shared = (packed, rendered, rendered_tokens, raw_tokens)
            packing_elapsed = time.perf_counter() - packing_started
            evidence_hash = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
            reader_started = time.perf_counter()
            prepared = reader.prepare(query.question, rendered) if reader else None
            reader_elapsed = time.perf_counter() - reader_started
            local_elapsed = retrieval_elapsed + packing_elapsed + reader_elapsed
            return {"query": query, "context_id": unit.context_id, "evidence": packed, "rendered_evidence": rendered, "native_metadata": dict(retrieved.metadata), "native_retrieved_item_count": len(retrieved.evidence), "raw_evidence_text_tokens": raw_tokens, "rendered_context_tokens": rendered_tokens, "context_budget_tokens": context_budget, "requested_context_budget_tokens": self.context_budget, "effective_evidence_budget_tokens": self.context_budget, "backend_budget_override": False, "final_evidence_truncated": bool(packed and packed[-1].metadata.get("truncated")), "rendered_evidence_sha256": evidence_hash, "reader_request_identity": self._reader_request_identity(query.question, rendered), "native_retrieval_time_seconds": retrieval_elapsed, "evidence_packing_time_seconds": packing_elapsed, "reader_preparation_time_seconds": reader_elapsed, "local_query_preparation_time_seconds": local_elapsed, "build_time": 0.0, "prepared": prepared}

        # Prime the chronological packing cache before concurrent calls.
        def prepared_queries():
            if active_queries and getattr(backend, "context_mode", None) == "fixed_budget_chronological":
                yield from self._query_calls(active_queries[:1], prepare, operation="native_retrieval")
                yield from self._query_calls(active_queries[1:], prepare, operation="native_retrieval")
            else:
                yield from self._query_calls(active_queries, prepare, operation="native_retrieval")

        with progress_iter(
            self, prepared_queries(), f"Retrieval [context {unit.context_id}]",
            total=total_queries,
        ) as progress_items:
            for query, item, retrieval_usage in progress_items:
                request_id = make_request_id("native-reader", f"{unit.context_id}:{query.query_id}")
                if item is not None:
                    pending[request_id] = item
                self._record_logical_usage(
                    f"retrieval:{self._logical_retrieval_identity()}:{request_id}",
                    identity=self._logical_retrieval_identity(), phase="query",
                    operation="native_retrieval", usage=retrieval_usage,
                    usage_available=_stats_usage_is_available(retrieval_usage),
                    context_id=unit.context_id, query_id=query.query_id,
                    request_id=request_id,
                )
        unit_retrieval_elapsed = time.perf_counter() - unit_retrieval_started
        self._log(f"Completed retrieval for context {unit.context_id} ({total_queries} queries in {unit_retrieval_elapsed:.1f}s)")

    def _add_retrieved_query(self, unit, query, reader, pending, retrieved, retrieval_elapsed: float,
                             invocation_usage: Dict[str, Any] | None = None) -> None:
        """Pack one native result and create the common-reader request once."""
        context_budget = self._evidence_budget(getattr(self, "_active_backend", None), query.question)
        packing_started = time.perf_counter()
        packed, rendered_tokens = self._pack_for_reader(
            getattr(self, "_active_backend", None), retrieved.evidence, context_budget,
        )
        rendered = render_evidence(packed)
        if len(self._tokenizer.encode(rendered)) != rendered_tokens or rendered_tokens > context_budget:
            raise RuntimeError("Native-Unified renderer budget invariant failed")
        request_id = make_request_id("native-reader", f"{unit.context_id}:{query.query_id}")
        evidence_hash = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        packing_elapsed = time.perf_counter() - packing_started
        reader_started = time.perf_counter()
        prepared = reader.prepare(query.question, rendered) if reader else None
        reader_elapsed = time.perf_counter() - reader_started
        pending[request_id] = {
            "query": query, "context_id": unit.context_id, "evidence": packed,
            "rendered_evidence": rendered,
            "native_metadata": dict(retrieved.metadata),
            "native_retrieved_item_count": len(retrieved.evidence),
            "raw_evidence_text_tokens": sum(len(self._tokenizer.encode(item.text)) for item in packed),
            "rendered_context_tokens": rendered_tokens,
            "context_budget_tokens": context_budget,
            "requested_context_budget_tokens": self.context_budget,
            "effective_evidence_budget_tokens": self.context_budget,
            "backend_budget_override": False,
            "final_evidence_truncated": bool(packed and packed[-1].metadata.get("truncated")),
            "rendered_evidence_sha256": evidence_hash,
            "reader_request_identity": self._reader_request_identity(query.question, rendered),
            "native_retrieval_time_seconds": retrieval_elapsed, "build_time": 0.0,
            "evidence_packing_time_seconds": packing_elapsed,
            "reader_preparation_time_seconds": reader_elapsed,
            "local_query_preparation_time_seconds": retrieval_elapsed + packing_elapsed + reader_elapsed,
            "prepared": prepared,
        }
        if invocation_usage is not None:
            self._record_logical_usage(
                f"retrieval:{self._retrieval_identity()}:{request_id}",
                identity=self._retrieval_identity(), phase="query", operation="native_retrieval",
                usage=invocation_usage, usage_available=_stats_usage_is_available(invocation_usage),
                context_id=unit.context_id,
                query_id=query.query_id,
                request_id=request_id,
            )

    def _retrieve_memfolio_compiler_unit(self, backend, unit, reader, pending) -> None:
        """Stage MemFolio compiler calls before native retrieval, never QA.

        A compiler gate may already have enough native retrieval information;
        only gates that require an LLM plan are submitted.  This gives batch
        and realtime transports the same compiler -> retrieval boundary.
        """
        gates, started = {}, {}
        active_queries = self._active_queries(unit)
        total_queries = len(active_queries)
        self._log(f"MemFolio compiler: checking gates for context {unit.context_id} ({total_queries} queries)...")
        with progress_iter(
            self, self._query_calls(active_queries, lambda query: (
                time.perf_counter(), backend.prepare_query_compiler_gate(query.question),
            ), operation="native_retrieval"),
            f"Compiler preparation [context {unit.context_id}]", total=total_queries,
        ) as progress_items:
            for query, (query_started, gate), _usage in progress_items:
                started[query.query_id], gates[query.query_id] = query_started, gate

        # Historical batch request/stage IDs are opaque wire identities.
        compiler_pending = {}
        with progress_iter(
            self, active_queries, f"Compiler requests [context {unit.context_id}]",
        ) as progress_items:
            for query in progress_items:
                gate = gates[query.query_id]
                compiler = gate.get("compiler")
                if gate.get("prepared") is None:
                    if not isinstance(compiler, dict):
                        raise RuntimeError("MemFolio compiler gate did not provide a request")
                    request_id = make_request_id("event-state-query-compiler", f"{unit.context_id}:{query.query_id}")
                    compiler_pending[request_id] = {
                        "query": query, "prepared": compiler,
                        "metadata": {"context_id": str(unit.context_id), "query_id": str(query.query_id)},
                    }

        compiler_answers = {}
        if compiler_pending:
            self._log(f"MemFolio compiler: running compiler plan for {len(compiler_pending)} queries...")
            owner = SimpleNamespace(client=backend.agent._llm_client)
            model = self.method_config.query_model or self.method_config.model
            compiler_config = {
                "provider": model.provider, "model": model.name,
                "temperature": model.temperature,
                "max_tokens": model.max_completion_tokens,
            }
            if self.batch_api and getattr(model, "batch", True) and is_batch_provider(model.provider):
                compiler_stage = (
                    "native-unified-event-state-query-compiler-"
                    f"{_stable_hash(str(unit.context_id))[:12]}"
                )
                compiler_responses = self._batch_stage(
                    owner, compiler_pending,
                    stage=compiler_stage,
                    usage_phase="query", operation="native_query_compiler",
                    prefix="memfolio_query_compiler", config=compiler_config,
                )
                compiler_answers = {
                    request_id: self._response_text(response)
                    for request_id, response in compiler_responses.items()
                }
                for request_id, response in compiler_responses.items():
                    compiler_item = compiler_pending.get(request_id, {})
                    usage = (_usage_stats_for_response(response, "query", "native_query_compiler")
                             if _usage_is_available(response) else None)
                    self._record_logical_usage(
                        f"compiler:{self._logical_retrieval_identity()}:{request_id}",
                        identity=self._logical_retrieval_identity(), phase="query",
                        operation="native_query_compiler", usage=usage,
                        usage_available=isinstance(usage, dict),
                        context_id=compiler_item.get("metadata", {}).get("context_id", unit.context_id),
                        query_id=compiler_item.get("metadata", {}).get("query_id", getattr(compiler_item.get("query"), "query_id", None)),
                        request_id=request_id,
                    )
            else:
                def run_compiler(item):
                    compiler = item["prepared"]
                    try:
                        return backend.agent._llm_client.chat(
                            compiler["messages"],
                            temperature=compiler.get("temperature", compiler_config["temperature"]),
                            max_tokens=compiler.get("max_tokens", compiler_config["max_tokens"]),
                            response_format=compiler.get("response_format"),
                            response_json_schema=compiler.get("response_json_schema"),
                        ).content
                    except TypeError:
                        return backend.agent._llm_client.chat(
                            compiler["messages"],
                            temperature=compiler.get("temperature", compiler_config["temperature"]),
                            max_tokens=compiler.get("max_tokens", compiler_config["max_tokens"]),
                        ).content

                compiler_answers = {}
                with progress_iter(
                    self, self._query_calls(compiler_pending.items(),
                        lambda pair: run_compiler(pair[1]), operation="native_query_compiler"),
                    f"Query compiler [context {unit.context_id}]", total=len(compiler_pending),
                ) as progress_items:
                    for (request_id, item), content, usage in progress_items:
                        compiler_answers[request_id] = content
                        compiler_item = compiler_pending.get(request_id, {})
                        self._record_logical_usage(
                            f"compiler:{self._logical_retrieval_identity()}:{request_id}",
                            identity=self._logical_retrieval_identity(), phase="query",
                            operation="native_query_compiler", usage=usage,
                            usage_available=_stats_usage_is_available(usage),
                            context_id=compiler_item.get("metadata", {}).get("context_id", unit.context_id),
                            query_id=compiler_item.get("metadata", {}).get("query_id", getattr(compiler_item.get("query"), "query_id", None)),
                            request_id=request_id,
                        )
            if set(compiler_answers) != set(compiler_pending):
                raise RuntimeError("MemFolio compiler did not return every request")

        self._retrieve_unit(backend, unit, reader, pending, started=started,
            retrieve=lambda query: backend.retrieve_from_query_compiler_gate(
                query.question, gates[query.query_id], compiler_answers.get(
                    make_request_id("event-state-query-compiler", f"{unit.context_id}:{query.query_id}")),
            ),
        )

    def evaluate(self):
        try:
            return self._evaluate()
        finally:
            if getattr(self, "_logical_usage_dirty", False):
                self._save_logical_usage()

    def _evaluate(self):
        if self.dry_run:
            raise ValueError(
                "LoCoMo Native-Unified --dry-run is not implemented safely: "
                "memory build and retrieval would still call external services"
            )
        started = datetime.now()
        get_usage_tracker().reset()
        if not hasattr(self, "_unit_memory_digests"):
            self._unit_memory_digests = {}
        if not hasattr(self, "build_logs"):
            self.build_logs = []
        dataset = self._dataset()
        self._support_turns = {str(unit.context_id): canonical_conversation(
            str(unit.context_id), unit.sessions_to_inject,
            unit.metadata["speaker_a"], unit.metadata["speaker_b"],
        ).turns for unit in dataset.get_evaluation_units()
           if hasattr(unit, "sessions_to_inject") and hasattr(unit, "metadata")}
        self._support_queries = {(str(unit.context_id), str(query.query_id)): query
                                 for unit in dataset.get_evaluation_units()
                                 for query in getattr(unit, "queries_to_evaluate", [])}
        self._build_identity_value = self._build_identity(dataset)
        completed_contexts = self._restore_context_progress() if self.resume and getattr(self, "batch_mode", "combined") == "sequential" else set()
        pending: Dict[str, Dict[str, Any]] = {}
        units = list(dataset.get_evaluation_units())
        if self.execution_stage == "query":
            # Validate the complete source artifact set before backend or
            # provider work starts.
            source_dir = getattr(self, "_memory_source_dir", None) or getattr(self, "memory_source_run_dir", None)
            snapshot_check = validate_snapshot_manifest(source_dir)
            if snapshot_check.get("build_identity") != self._build_identity_value:
                raise ValueError("Native-Unified query stage uses an incompatible memory build")
        reader = None if self.dry_run or self.execution_stage == "memory" or getattr(self, "retrieval_only", False) else self._reader()
        if self.execution_stage == "query":
            self._log(f"Stage 'query': executing query stage across {len(units)} contexts (memory source: {self.memory_source_run_dir})...")
            with progress_iter(
                self, enumerate(units, 1), "Contexts", total=len(units), unit="context",
            ) as progress_items:
                for unit_idx, unit in progress_items:
                    if str(unit.context_id) in completed_contexts:
                        continue
                    backend = self._backend()
                    if not getattr(backend, "supports_snapshot", False):
                        raise ValueError(f"Native-Unified backend '{self.method_config.method_name}' does not support faithful memory snapshots; --stage query is unavailable")
                    self._log(f"Loading memory snapshot for context {unit.context_id} ({unit_idx}/{len(units)})...")
                    if hasattr(backend, "bind_conversation"):
                        backend.bind_conversation(canonical_conversation(str(unit.context_id), unit.sessions_to_inject, unit.metadata["speaker_a"], unit.metadata["speaker_b"]))
                    restore_start = time.perf_counter()
                    snapshot_record = self._load_snapshot(backend, unit) or {}
                    restore_elapsed = time.perf_counter() - restore_start
                    self._log(f"Loaded memory snapshot for context {unit.context_id} in {restore_elapsed:.1f}s")
                    self._active_backend = backend
                    if not hasattr(self, "build_logs"):
                        self.build_logs = []
                    sessions = getattr(unit, "sessions_to_inject", []) or []
                    metadata = getattr(unit, "metadata", {}) or {}
                    canonical_count = 0
                    if sessions and isinstance(metadata, dict) and "speaker_a" in metadata and "speaker_b" in metadata:
                        canonical_count = len(canonical_conversation(str(unit.context_id), sessions, metadata["speaker_a"], metadata["speaker_b"]).turns)
                    native_count = getattr(backend.agent, "native_memory_item_count", None) if hasattr(backend, "agent") else len(getattr(backend, "turns", []))
                    logical_time = float(snapshot_record.get("logical_build_wall_time_seconds", 0.0) or 0.0)
                    self.build_logs.append({
                        "reporting_kind": "native_unified",
                        "unit_id": getattr(unit, "unit_id", str(unit.context_id)),
                        "context_id": unit.context_id,
                        "source_session_ids": [str(session.session_id) for session in sessions],
                        "session_count": len(sessions),
                        "canonical_source_turn_count": canonical_count,
                        "native_memory_item_count": native_count,
                        "build_wall_time_seconds": logical_time,
                        "logical_build_wall_time_seconds": logical_time,
                        "snapshot_restore_wall_time_seconds": restore_elapsed,
                        "backend_provenance": getattr(backend, "provenance", {}),
                        "backend_capability": backend_capability(self.method_config),
                        "backend_build_metadata": snapshot_record.get("backend_build_metadata") or {},
                        "memorize_usage_delta": snapshot_record.get("memorize_usage_delta") or {},
                        "snapshot_path": snapshot_record.get("path"),
                        "snapshot_record": snapshot_record,
                        "memory_state_digest": snapshot_record.get("memory_state_digest") or self._unit_memory_digests.get(str(unit.context_id)),
                        "restored_from_snapshot": True,
                    })
                    if isinstance(backend, MemFolioRetrievalBackend) and getattr(backend.agent, "planner_mode", "off") == "query_compiler":
                        self._retrieve_memfolio_compiler_unit(backend, unit, reader, pending)
                    else:
                        self._retrieve_unit(backend, unit, reader, pending)
                    self._save_logical_usage()
                    backend.reset()
                    if getattr(self, "batch_mode", "combined") == "sequential":
                        self._finish_pending(reader, pending, context_id=unit.context_id)
                        pending.clear()
                        self._persist_context_progress(unit.context_id, dataset, started)
        elif self.execution_stage == "memory":
            self._log(f"Stage 'memory': building and serializing memory snapshots for {len(units)} contexts...")
            with progress_iter(
                self, enumerate(units, 1), "Contexts", total=len(units), unit="context",
            ) as progress_items:
                for unit_idx, unit in progress_items:
                    backend = self._backend()
                    if not getattr(backend, "supports_snapshot", False):
                        raise ValueError(f"Native-Unified backend '{self.method_config.method_name}' does not support faithful memory snapshots; --stage memory is unavailable")
                    self._build_unit(backend, unit, save_snapshot=True, unit_idx=unit_idx, total_units=len(units))
                    self._save_logical_usage()
                    backend.reset()
            self._save_snapshot_manifest()
            self._log(f"Saved memory snapshot manifest to {self._snapshot_manifest.name}")
            self._save_logical_usage()
            return self._report(dataset, started, datetime.now())
        else:
            self._log(f"Stage 'all': executing build, snapshot, and retrieval for {len(units)} contexts...")
            with progress_iter(
                self, enumerate(units, 1), "Contexts", total=len(units), unit="context",
            ) as progress_items:
                for unit_idx, unit in progress_items:
                    if str(unit.context_id) in completed_contexts:
                        continue
                    backend = self._backend()
                    # Keep completed `all` runs reusable as staged query sources.
                    # Adapters without faithful snapshot support retain the prior
                    # in-memory behavior and simply do not publish a manifest.
                    self._build_unit(
                        backend, unit,
                        save_snapshot=getattr(backend, "supports_snapshot", False),
                        unit_idx=unit_idx, total_units=len(units),
                    )
                    self._active_backend = backend
                    if isinstance(backend, MemFolioRetrievalBackend) and getattr(backend.agent, "planner_mode", "off") == "query_compiler":
                        self._retrieve_memfolio_compiler_unit(backend, unit, reader, pending)
                    else:
                        self._retrieve_unit(backend, unit, reader, pending)
                    self._save_logical_usage()
                    backend.reset()
                    if getattr(self, "batch_mode", "combined") == "sequential":
                        self._finish_pending(reader, pending, context_id=unit.context_id)
                        pending.clear()
                        self._persist_context_progress(unit.context_id, dataset, started)
            if self.build_logs and all(isinstance(item.get("snapshot_record"), dict) for item in self.build_logs):
                self._save_snapshot_manifest()
                self._log(f"Saved reusable memory snapshot manifest to {self._snapshot_manifest.name}")

        if getattr(self, "batch_mode", "combined") != "sequential":
            self._finish_pending(reader, pending)
        return self._report(dataset, started, datetime.now())

    def _read_answers(self, reader, pending, *, context_id=None):
        responses, reader_usage = self._restore_answers(pending, with_usage=True) if self.resume else ({}, {})
        unanswered = {request_id: item for request_id, item in pending.items() if request_id not in responses}
        if self.resume and responses:
            self._log(f"Resumed reader answers: reused {len(responses)} matching cached answers, {len(unanswered)} remaining")
        save = lambda: self._save_answers(responses, pending, reader_usage)
        try:
            if unanswered and self.dry_run:
                for request_id in unanswered:
                    responses[request_id] = "[dry run]"
                    reader_usage[request_id] = None
            elif unanswered and self.batch_api and getattr(self, "reader_batch_enabled", True) and is_batch_provider(self.reader_config.provider):
                self._log(f"Submitting {len(unanswered)} reader requests via batch API...")
                batch_responses = self._batch_stage(reader, unanswered, stage=scoped_batch_stage("native-unified-reader", context_id, getattr(self, "batch_mode", "combined")), usage_phase="query", operation="common_reader", prefix="reader", config=_identity_value(self.reader_config))
                with progress_iter(
                    self, batch_responses.items(), "Reader results",
                ) as progress_items:
                    for request_id, response in progress_items:
                        responses[request_id] = normalize_answer(self._response_text(response))
                        reader_usage[request_id] = _usage_stats_for_response(response, "query", "common_reader") if _usage_is_available(response) else None
                        self._checkpoint("answers", save, changed=True)
            elif unanswered:
                total_unanswered = len(unanswered)
                self._log(f"Running reader on {total_unanswered} queries...")
                reader_started = time.perf_counter()
                with progress_iter(
                    self, self._query_calls(unanswered.items(),
                        lambda pair: reader.answer(pair[1]["prepared"]),
                        operation="common_reader", ordered=False), "Reader", total=total_unanswered,
                ) as progress_items:
                    for (request_id, item), response, usage in progress_items:
                        responses[request_id] = normalize_answer(response.content)
                        reader_usage[request_id] = usage if _usage_is_available(response) else None
                        self._checkpoint("answers", save, changed=True)
                reader_elapsed = time.perf_counter() - reader_started
                self._log(f"Reader completed in {reader_elapsed:.1f}s")
        finally:
            self._checkpoint("answers", save, force=True)
        return responses, reader_usage

    def _support_quality(self, query, item):
        annotations = getattr(query, "evidence", None)
        gold_ids = [value.get("turn_id", value.get("source_turn_id"))
                    if isinstance(value, dict) else value for value in annotations or []]
        evidence = item.get("evidence")
        provenance = evidence_recall(gold_ids, [turn_id for block in evidence
                    for turn_id in (block.source_turn_ids if hasattr(block, "source_turn_ids")
                                    else block.get("source_turn_ids", []))]) if evidence is not None else {
                        "available": False, "unavailable_reason": "final packed evidence unavailable"}
        provenance.update({"provenance_metric_label": "attached source IDs (diagnostic; not delivered text)",
                           "provenance_gold_turn_recall": provenance.get("evidence_recall_at_context_budget"),
                           "provenance_complete_support": provenance.get("full_evidence_chain_recall")})
        saved_artifact = "query" not in item and (not evidence or isinstance(evidence[0], dict))
        error = final_rendering_error(evidence, item.get("rendered_evidence_sha256"),
                                      item.get("renderer_version")) if saved_artifact else None
        provenance.update(unavailable(error) if error else delivered_support(
            annotations, evidence, getattr(self, "_support_turns", {}).get(str(item.get("context_id"))),
            item.get("context_id")))
        return provenance

    def _finish_pending(self, reader, pending, *, context_id=None) -> None:
        """Complete reader, metrics, and judge for the selected pending requests."""
        self._save_retrieval(pending)
        if getattr(self, "retrieval_only", False):
            with progress_iter(self, pending.items(), "Metrics") as progress_items:
                for request_id, item in progress_items:
                    query = item["query"]
                    result = MetricResult(
                        query_id=query.query_id, query_type=query.query_type, score=None,
                        is_correct=None, model_output="", expected_answer="",
                        question=query.question, details={
                            "category": query.category, "protocol": PROTOCOL_NAME,
                            "evaluation_status": "retrieval_only", "retrieval_only": True,
                            "artifact_references": {"native_retrieval": {"path": self._retrieval_path.name, "request_id": request_id}},
                            "rendered_evidence_sha256": item.get("rendered_evidence_sha256"),
                            "reader_request_identity": item.get("reader_request_identity"),
                            "rendered_context_tokens": item["rendered_context_tokens"],
                            "native_retrieved_item_count": item.get("native_retrieved_item_count", 0),
                            "locomo_retrieval_quality": self._support_quality(query, item),
                        },
                    )
                    result.retrieved_memories, result.retrieved_count = [], len(item["evidence"])
                    result.query_time, result.context_id = item["native_retrieval_time_seconds"], item["context_id"]
                    self.results.append(result)
                    self.collector.add_result(result, item["context_id"])
            return
        responses, reader_usage = self._read_answers(reader, pending, context_id=context_id)
        if set(responses) != set(pending):
            raise RuntimeError("Native-Unified reader did not return every prepared request")
        if not self.dry_run:
            for request_id in pending:
                self._record_logical_usage(
                    f"reader:{request_id}", identity=pending[request_id]["reader_request_identity"],
                    phase="query", operation="common_reader", usage=reader_usage.get(request_id),
                    usage_available=isinstance(reader_usage.get(request_id), dict),
                    context_id=pending[request_id].get("context_id"),
                    query_id=getattr(pending[request_id].get("query"), "query_id", None),
                    request_id=request_id,
                    answer_identity=pending[request_id]["reader_request_identity"],
                )
        self._save_logical_usage()
        new_results = []
        with progress_iter(self, pending.items(), "Metrics") as progress_items:
            for request_id, item in progress_items:
                query, output = item["query"], responses[request_id]
                metric = LoCoMoAdversarialMetric() if query.category == 5 else LoCoMoF1Metric()
                result = metric.compute(query.query_id, query.query_type, output, query.get_correct_answers(), question=query.question, category=query.category, adversarial_answer=query.adversarial_answer)
                # Canonical evidence is owned by native_unified_retrieval.json.
                # Do not copy its source text into generic retrieval records again.
                result.retrieved_memories, result.retrieved_count = [], len(item["evidence"])
                result.query_time = item["native_retrieval_time_seconds"]
                result.context_id = item["context_id"]
                result.details.update({"protocol": PROTOCOL_NAME, "native_retrieval": item.get("native_metadata", {}), "artifact_references": {"native_retrieval": {"path": self._retrieval_path.name, "request_id": request_id}}, "context_budget_tokens": item.get("context_budget_tokens", self.context_budget), "requested_context_budget_tokens": item.get("requested_context_budget_tokens", self.context_budget), "effective_evidence_budget_tokens": item.get("effective_evidence_budget_tokens", self.context_budget), "backend_budget_override": False, "rendered_context_tokens": item["rendered_context_tokens"], "raw_evidence_text_tokens": item["raw_evidence_text_tokens"], "rendered_evidence_sha256": item["rendered_evidence_sha256"], "reader_request_identity": item["reader_request_identity"], "native_retrieval_time_seconds": item["native_retrieval_time_seconds"], "evidence_packing_time_seconds": item.get("evidence_packing_time_seconds", 0.0), "reader_preparation_time_seconds": item.get("reader_preparation_time_seconds", 0.0), "local_query_preparation_time_seconds": item.get("local_query_preparation_time_seconds", 0.0), "timing": {"query_time_kind": "native_retrieval_only", "native_retrieval_time_seconds": item["native_retrieval_time_seconds"], "common_reader_provider_latency_seconds": None, "end_to_end_query_pipeline_time_seconds": None}, "native_retrieved_item_count": item.get("native_retrieved_item_count", 0), "packed_item_count": len(item["evidence"]), "final_evidence_truncated": item["final_evidence_truncated"], "locomo_retrieval_quality": self._support_quality(query, item), "method_retrieval": {"retrieval_record_schema_version": "native_unified_v3", "retrieval_diagnostics_level": "native_unified", "included_context_tokens": item["rendered_context_tokens"], "selected_context_tokens": item["rendered_context_tokens"], "raw_evidence_token_count": item["rendered_context_tokens"], "raw_evidence_legacy_token_count": item["raw_evidence_text_tokens"], "context_truncated": item["final_evidence_truncated"], "raw_evidence_token_budget": item.get("context_budget_tokens", self.context_budget)}})
                self.results.append(result)
                new_results.append(result)
                self.collector.add_result(result, item["context_id"])
        if not self.dry_run and self.judge_enabled:
            try:
                self._judge_results(new_results, context_id=context_id)
            except Exception as exc:
                if self.judge_required:
                    raise
                self._judge_warning = str(exc)
                self._log(f"Common judge unavailable; retaining official F1: {exc}")

    def _restore_context_progress(self) -> set[str]:
        if not self._progress_path.exists():
            return set()
        state = self._load_json(self._progress_path, "context progress")
        if state.get("progress_identity") != self._progress_identity() or state.get("batch_mode") != "sequential":
            raise ValueError("Native-Unified sequential context progress has incompatible retrieval, reader, judge, or execution-scope identity")
        self._unit_memory_digests.update(state.get("memory_digests", {}))
        self.build_logs = state.get("build_logs", [])
        self._completed_context_usage = state.get("usage", {})
        self.results = []
        for item in state.get("results", []):
            result = MetricResult.from_dict(item)
            result.context_id = item["context_id"]
            key = (str(result.context_id), str(result.query_id))
            query = getattr(self, "_support_queries", {}).get(key)
            if query is not None:
                if not hasattr(self, "_support_saved_records"):
                    payload = self._load_json(self._retrieval_path, "retrieval") if self._retrieval_path.exists() else {}
                    self._support_saved_records = {(str(r.get("context_id")), str(r.get("query_id"))): r
                                                   for r in payload.get("records", {}).values()}
                record = self._support_saved_records.get(key, {"context_id": result.context_id})
                result.details["locomo_retrieval_quality"] = self._support_quality(query, record)
            self.results.append(result)
            self.collector.add_result(result, result.context_id)
        return set(state.get("completed_contexts", []))

    def _persist_context_progress(self, context_id, dataset, started) -> None:
        completed = set()
        if self._progress_path.exists():
            completed.update(self._load_json(self._progress_path, "context progress").get("completed_contexts", []))
        completed.add(str(context_id))
        usage, _ = self._logical_usage()
        atomic_dump_json(self._progress_path, {
            "version": 2, "batch_mode": "sequential", "build_identity": self._build_identity_value,
            "progress_identity": self._progress_identity(),
            "completed_contexts": sorted(completed),
            "memory_digests": self._unit_memory_digests,
            "build_logs": self.build_logs,
            "results": [{**result.to_dict(), "context_id": result.context_id} for result in self.results],
            "usage": usage,
        })
        self._report(dataset, started, datetime.now())

    def _judge_results(self, selected_results=None, *, context_id=None):
        if not self.judge_enabled:
            return
        judged = [result for result in (selected_results if selected_results is not None else self.results)
                  if result.details.get("category") in self.primary_categories
                  or (self.judge_adversarial and result.details.get("category") == 5)]
        if not judged:
            return
        judge, cache = self._judge(), self._load_judge_cache()
        votes_path = self._judge_cache_path.with_name("native_unified_judge_votes.json")
        partial = {}
        if votes_path.exists():
            payload = self._load_json(votes_path, "partial judge votes")
            if payload.get("schema_version") != 1 or not isinstance(payload.get("votes"), dict):
                raise ValueError("Native-Unified partial judge votes have an invalid schema")
            if payload.get("judge_identity") == self._judge_identity():
                partial = payload["votes"]
                if any(not isinstance(record, dict)
                       or not isinstance(record.get("verdict"), dict)
                       or not isinstance(record["verdict"].get("is_correct"), bool)
                       or (record.get("usage") is not None and not isinstance(record["usage"], dict))
                       for record in partial.values()):
                    raise ValueError("Native-Unified partial judge vote is invalid")
        groups: Dict[str, List[Any]] = {}
        for result in judged:
            identity = judge_identity(result.question, result.expected_answer, result.model_output, self.judge_config)
            groups.setdefault(identity, []).append(result)
        cached_identities = set(cache)

        def save():
            # Publish complete verdicts before retiring their partial votes.
            atomic_dump_json(self._judge_cache_path, cache)
            if partial or votes_path.exists():
                atomic_dump_json(votes_path, {
                    "schema_version": 1, "judge_identity": self._judge_identity(), "votes": partial,
                })

        def owners_for(identity):
            return [{"context_id": str(r.context_id), "query_id": str(r.query_id)}
                    for r in groups[identity] if getattr(r, "context_id", None) and getattr(r, "query_id", None)]

        def record_verdict(identity, verdict):
            for vote in range(self.judge_config.votes):
                usage = verdict.get("vote_usage") or []
                usage = usage[vote] if isinstance(usage, list) and vote < len(usage) else None
                self._record_logical_usage(
                    f"judge:{identity}:vote:{vote}", identity=f"{identity}:{vote}",
                    phase="judge", operation="common_judge", usage=usage,
                    usage_available=isinstance(usage, dict),
                    context_ids=verdict.get("context_ids", []), query_ids=verdict.get("query_ids", []),
                    owners=verdict.get("owners"),
                    request_id=make_request_id("judge", f"{identity}:vote:{vote}"),
                    answer_identity=identity,
                )

        def complete_verdict(identity):
            request_ids = [make_request_id("judge", f"{identity}:vote:{vote}")
                           for vote in range(self.judge_config.votes)]
            if not all(request_id in partial for request_id in request_ids):
                return False
            records = [partial[request_id] for request_id in request_ids]
            votes = [record["verdict"] for record in records]
            owners = owners_for(identity)
            correct = sum(vote["is_correct"] for vote in votes) > len(votes) / 2
            cache[identity] = {
                "is_correct": correct, "score": float(correct), "votes": votes,
                "vote_usage": [record.get("usage") for record in records],
                "prompt_version": JUDGE_PROMPT_VERSION, "identity": identity, "cache_hit": False,
                "context_ids": list(dict.fromkeys(owner["context_id"] for owner in owners)),
                "query_ids": list(dict.fromkeys(owner["query_id"] for owner in owners)), "owners": owners,
            }
            for request_id in request_ids:
                del partial[request_id]
            # Keep the verdict in the dirty checkpoint before usage accounting.
            self._checkpoint("judging", save, changed=True)
            record_verdict(identity, cache[identity])
            return True

        def receive(request_id, item, verdict, usage):
            partial[request_id] = {"verdict": verdict, "usage": usage}
            if not complete_verdict(item["identity"]):
                self._checkpoint("judging", save, changed=True)

        try:
            pending = {}
            with progress_iter(
                self, groups.items(), "Judge preparation", unit="answer",
            ) as progress_items:
                for identity, results in progress_items:
                    cached = cache.get(identity)
                    if isinstance(cached, dict):
                        owners = list(cached.get("owners") or [])
                        context_ids = set(cached.get("context_ids") or [])
                        query_ids = set(cached.get("query_ids") or [])
                        for owner in owners_for(identity):
                            if owner not in owners:
                                owners.append(owner)
                            context_ids.add(owner["context_id"])
                            query_ids.add(owner["query_id"])
                        updates = {"owners": owners, "context_ids": sorted(context_ids), "query_ids": sorted(query_ids)}
                        if any(cached.get(key) != value for key, value in updates.items()):
                            cached.update(updates)
                            self._checkpoint("judging", save, changed=True)
                        record_verdict(identity, cached)
                        continue
                    complete_verdict(identity)
                    if identity in cache:
                        continue
                    exemplar = results[0]
                    for vote in range(self.judge_config.votes):
                        request_id = make_request_id("judge", f"{identity}:vote:{vote}")
                        if request_id not in partial:
                            pending[request_id] = {
                                "identity": identity, "vote": vote,
                                "prepared": judge.prepare(exemplar.question, exemplar.expected_answer, exemplar.model_output),
                                "metadata": {"vote": vote, "judge_identity": identity},
                            }
            if pending:
                self._log(f"Running common judge on {len(pending)} evaluations...")
                started = time.perf_counter()
                if self.batch_api and getattr(self, "judge_batch_enabled", True) and is_batch_provider(self.judge_config.provider):
                    responses = self._batch_stage(
                        judge, pending, stage=scoped_batch_stage("native-unified-judge", context_id, getattr(self, "batch_mode", "combined")),
                        usage_phase="judge", operation="common_judge", prefix="judge",
                        config=_identity_value(self.judge_config), response_validator=judge.parse,
                    )
                    with progress_iter(
                        self, responses.items(), "Judge results", unit="vote",
                    ) as progress_items:
                        for request_id, response in progress_items:
                            receive(request_id, pending[request_id], judge.parse(self._response_text(response)),
                                    _usage_stats_for_response(response, "judge", "common_judge") if _usage_is_available(response) else None)
                else:
                    def judge_one(pair):
                        try:
                            response = judge.answer(pair[1]["prepared"])
                            return response, judge.parse(response.content), None
                        except Exception as exc:
                            return None, None, str(exc)

                    with progress_iter(
                        self, self._query_calls(pending.items(), judge_one,
                            phase="judge", operation="common_judge", ordered=False),
                        "Judge", total=len(pending), unit="vote",
                    ) as progress_items:
                        for (request_id, item), (response, parsed, error), usage in progress_items:
                            if error is not None:
                                self._judge_warning = error
                            else:
                                # Persistence errors remain outside provider error handling.
                                receive(request_id, item, parsed, usage if _usage_is_available(response) else None)
                self._checkpoint("judging", save, force=True)
                self._save_logical_usage()
            with progress_iter(
                self, groups.items(), "Judge verdicts", unit="answer",
            ) as progress_items:
                for identity, results in progress_items:
                    verdict = cache.get(identity)
                    if not isinstance(verdict, dict):
                        if self.judge_required:
                            raise RuntimeError("Native-Unified judge did not return every vote")
                        self._judge_warning = "Common judge coverage is incomplete"
                        continue
                    for result in results:
                        result.details["common_judge"] = {**verdict, "identity": identity, "cache_hit": identity in cached_identities}
            if pending:
                self._log(f"Common judge completed and checkpointed in {time.perf_counter() - started:.1f}s")
        finally:
            self._checkpoint("judging", save, force=True)
            self._save_logical_usage()

    @staticmethod
    def _distribution(values: List[int]) -> Dict[str, Any]:
        values = sorted(values)
        return {"coverage_count": len(values), "mean": sum(values) / len(values) if values else None, "p50": values[(len(values) - 1) // 2] if values else None, "p95": values[max(0, -(-95 * len(values) // 100) - 1)] if values else None, "max": values[-1] if values else None}

    def _report(self, dataset, started, ended):
        units = list(dataset.get_evaluation_units())
        primary = [item for item in self.results if item.details.get("category") in self.primary_categories]
        adversarial = [item for item in self.results if item.details.get("category") == 5]
        by_type = {}
        for item in primary:
            stats = by_type.setdefault(item.query_type, {"scores": [], "judge": []})
            stats["scores"].append(item.score or 0.0)
            if isinstance(item.details.get("common_judge"), dict):
                stats["judge"].append(item.details["common_judge"]["score"])
        judged = [item.details["common_judge"]["score"] for item in primary if isinstance(item.details.get("common_judge"), dict)]
        available = [item.details.get("locomo_retrieval_quality", {}) for item in primary if item.details.get("locomo_retrieval_quality", {}).get("available")]
        f1 = [item.score or 0.0 for item in primary]
        official_variants = [item.details.get("f1_variants", {}).get("official_locomo", item.score) for item in primary]
        legacy_variants = [item.details.get("f1_variants", {}).get("legacy_medmemorybench") for item in primary]
        contexts = [int(item.details["rendered_context_tokens"]) for item in self.results if item.details.get("rendered_context_tokens") is not None]
        native_counts = [int(item.details["native_retrieved_item_count"]) for item in self.results if item.details.get("native_retrieved_item_count") is not None]
        retrieval_times = [float(item.details["native_retrieval_time_seconds"]) for item in self.results if item.details.get("native_retrieval_time_seconds") is not None]
        distribution = self._distribution(contexts)
        summary = {"total": len(self.results), "mean_f1": sum(f1) / len(f1) if f1 else 0.0, "overall_avg_score": sum(f1) / len(f1) if f1 else 0.0, "dry_run": bool(self.dry_run), "f1_query_count": len(primary), "queries_f1_ge_0_5": sum(score >= .5 for score in f1), "fraction_f1_ge_0_5": sum(score >= .5 for score in f1) / len(f1) if f1 else 0.0, "adversarial_abstention_accuracy": sum(item.score or 0.0 for item in adversarial) / len(adversarial) if adversarial else None, "adversarial_query_count": len(adversarial), "evidence_recall_at_context_budget": sum(item["evidence_recall_at_context_budget"] for item in available) / len(available) if available else None, "evidence_recall_coverage_count": len(available), "full_evidence_chain_recall": sum(item["full_evidence_chain_recall"] for item in available) / len(available) if available else None, "full_evidence_chain_coverage_count": len(available), "rendered_context_tokens": distribution, "rendered_context_token_coverage_count": distribution["coverage_count"], "mean_rendered_context_tokens": distribution["mean"], "p50_rendered_context_tokens": distribution["p50"], "p95_rendered_context_tokens": distribution["p95"], "max_rendered_context_tokens": distribution["max"], "mean_native_retrieved_item_count": sum(native_counts) / len(native_counts) if native_counts else None, "native_retrieval_time_seconds": {"coverage_count": len(retrieval_times), "total": sum(retrieval_times), "mean": sum(retrieval_times) / len(retrieval_times) if retrieval_times else None, "p50": self._distribution(retrieval_times)["p50"] if retrieval_times else None, "p95": self._distribution(retrieval_times)["p95"] if retrieval_times else None}, "by_type": {name: {"mean_f1": sum(data["scores"]) / len(data["scores"]), "f1_query_count": len(data["scores"]), "llm_judge_accuracy": sum(data["judge"]) / len(data["judge"]) if data["judge"] else None, "llm_judge_query_count": len(data["judge"])} for name, data in by_type.items()}}
        summary.update(support_summary(item.details.get("locomo_retrieval_quality", {}) for item in primary))
        summary["provenance_gold_turn_recall"] = summary["evidence_recall_at_context_budget"]
        summary["provenance_complete_support"] = summary["full_evidence_chain_recall"]
        summary["provenance_support_availability_count"] = len(available)
        source_sample_count = int(getattr(dataset, "_available_sample_count", len(getattr(dataset, "_samples", {}))))
        selected_sample_count = len(getattr(dataset, "_samples", {}))
        full_primary = self._full_primary_scope(dataset, units)
        summary["primary_categories"] = list(self.primary_categories)
        summary["metric_variants"] = {
            "official_locomo": (sum(official_variants) / len(official_variants) if official_variants else 0.0) if not getattr(self, "retrieval_only", False) else None,
            "legacy_medmemorybench": (sum(legacy_variants) / len(legacy_variants) if legacy_variants else 0.0) if not getattr(self, "retrieval_only", False) else None,
        }
        summary["evaluation_status"] = "retrieval_only" if getattr(self, "retrieval_only", False) else "scored"
        summary["primary_metric_label"] = (
            "retrieval-only diagnostics (unscored)" if getattr(self, "retrieval_only", False) else
            "full official LoCoMo primary F1" if full_primary else
            "LoCoMo F1 over selected primary categories"
        )
        if full_primary:
            summary.update({"official_f1_cat_1_4": summary["mean_f1"], "llm_judge_accuracy_cat_1_4": sum(judged) / len(judged) if judged else None, "llm_judge_correct_count_cat_1_4": int(sum(judged)), "llm_judge_query_count_cat_1_4": len(judged)})
        else:
            summary.update({"selected_primary_f1": summary["mean_f1"], "selected_primary_categories": list(self.primary_categories), "selected_primary_query_count": len(primary), "selected_primary_judge_accuracy": sum(judged) / len(judged) if judged else None, "selected_primary_judge_correct_count": int(sum(judged)), "selected_primary_judge_query_count": len(judged)})
        if self.dry_run:
            for key in ("mean_f1", "overall_avg_score", "official_f1_cat_1_4", "adversarial_abstention_accuracy"):
                summary[key] = None
        if getattr(self, "retrieval_only", False):
            for key in ("mean_f1", "overall_avg_score", "official_f1_cat_1_4", "selected_primary_f1", "adversarial_abstention_accuracy"):
                summary[key] = None
        invocation_usage = diff_usage_stats(
            get_usage_tracker().get_stats(),
            merge_usage_stats(*getattr(self, "_replayed_batch_invocation_usage", [])),
        )
        llm_usage, unavailable_usage = self._logical_usage()
        discarded_usage = self._discarded_usage()
        native_retrieval_usage = _native_query_usage(llm_usage)
        common_reader_usage = _operation_usage(llm_usage, "query", "common_reader")
        common_judge_usage = _operation_usage(llm_usage, "judge", "common_judge")
        build_wall_time = sum(float(log.get("build_wall_time_seconds", 0.0) or 0.0) for log in self.build_logs)
        state_digests = getattr(self, "_unit_memory_digests", None)
        overall_memory_digest = _stable_hash(dict(sorted(state_digests.items()))) if state_digests else None
        artifact_references = self._source_artifact_references()
        for name, path in {
            "native_retrieval": self._retrieval_path,
            "native_reader_answers": self._answers_path,
            "native_judge_cache": self._judge_cache_path,
            "native_logical_usage": self._logical_usage_path,
            "native_batch_stages": self._batch_stages_path,
            "native_memory_snapshot_manifest": self._snapshot_manifest,
        }.items():
            if path.is_file():
                artifact_references[name] = os.path.relpath(path, self.output_dir)
        # Batch manifests remain provider-facing audit artifacts. Reference
        # them by lifecycle role without embedding their request/response
        # payloads into the result.
        for stage in self._batch_stages:
            if not isinstance(stage, dict):
                continue
            manifest_path = stage.get("manifest_path")
            if not isinstance(manifest_path, str):
                continue
            candidate = (self.output_dir / manifest_path).resolve()
            if not candidate.is_file() or not candidate.is_relative_to(self.output_dir.resolve()):
                continue
            stage_name = str(stage.get("stage", "")).lower()
            role = "judge" if "judge" in stage_name else "reader" if "reader" in stage_name else None
            if role:
                artifact_references[f"{role}_batch_manifest"] = os.path.relpath(candidate, self.output_dir)
        effective_judge_configuration = {
            **_sanitize_behavior_config(self.judge_config),
            "enabled": self.judge_enabled,
            "required": self.judge_required,
            "include_adversarial": self.judge_adversarial,
        }
        metadata = {
            "locomo_protocol": PROTOCOL_NAME,
            "protocol_version": PROTOCOL_VERSION,
            "backend_provenance": BACKEND_STATUS.get(self.method_config.method_name.lower()),
            "backend_capability": backend_capability(self.method_config),
            "canonical_turn_content_version": CANONICAL_TURN_CONTENT_VERSION,
            "renderer_version": RENDERER_VERSION,
            "answer_prompt_profile": ANSWER_PROMPT_PROFILE,
            "answer_prompt_version": ANSWER_PROMPT_VERSION,
            "query_type_aware_prompting": False,
            "reader": _sanitize_behavior_config(self.reader_config),
            "judge": effective_judge_configuration,
            "effective_judge_configuration": effective_judge_configuration,
            "judge_identity": self._judge_identity(),
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "judge_status": "not_required_retrieval_only" if getattr(self, "retrieval_only", False) else "disabled" if not self.judge_enabled else ("incomplete" if self._judge_warning else "complete"),
            "judge_warning": self._judge_warning,
            "primary_categories": self.primary_categories,
            "execute_categories": self.execute_categories,
            "profile_assessment": self._profile_assessment,
            "adversarial_policy": {"common_judge_enabled": self.judge_adversarial, "metric": "adversarial_abstention_accuracy"},
            "context_budget_tokens": self.context_budget,
            "budgeting_tokenizer": {"name": self._tokenizer_name, "tiktoken_version": getattr(tiktoken, "__version__", "unknown"), "fallback_to_cl100k_base": self._tokenizer_fallback},
            "build_identity": self._build_identity_value,
            "implementation_identity": self._implementation_identity(),
            "method": self.method_config.method_name,
            "retrieval_identity": self._retrieval_identity(),
            "reader_identity": self._reader_identity(),
            "memory_state_digest": overall_memory_digest,
            "unit_memory_digests": dict(sorted(state_digests.items())) if state_digests else {},
            "native_artifact_references": artifact_references,
            "stage_usage": {
                "schema_version": 4,
                "memory": {"usage": llm_usage.get("memorize_phase", {}), "build_wall_time_seconds": build_wall_time},
                "retrieval_preparation": {"usage": native_retrieval_usage, "operations": {name: usage for name, usage in (llm_usage.get("operations", {}).get("query", {}) or {}).items() if str(name).startswith("native_")}},
                "answer_generation": {"usage": common_reader_usage},
                "judge": {"usage": common_judge_usage},
                "batch_stages": self._batch_stages,
            },
            "llm_usage": llm_usage,
            "logical_active_usage": llm_usage,
            "discarded_attempt_usage": discarded_usage,
            "current_invocation_usage": invocation_usage,
            "invocation_llm_usage": invocation_usage,
            "invocation_usage_excludes_replayed_batch_usage": bool(getattr(self, "_replayed_batch_invocation_usage", [])),
            "logical_llm_usage": {
                "available": not unavailable_usage,
                "unavailable_records": unavailable_usage,
                "ledger_path": self._logical_usage_path.name,
                "active_usage": llm_usage,
                "discarded_usage": discarded_usage,
            },
            "evaluation_coverage": {"dataset_total_query_count": dataset.get_total_queries(), "expected_query_count": sum(len(self._active_queries(unit)) for unit in units), "executed_query_count": len(self.results), "primary_categories": self.primary_categories, "execute_categories": self.execute_categories, "source_sample_count": source_sample_count, "selected_sample_count": selected_sample_count},
            "memory_build_summary": {"reporting_kind": "native_unified", "unit_count": len(self.build_logs), "build_wall_time_seconds": build_wall_time, "memorize_usage": llm_usage.get("memorize_phase", {})},
        }
        try:
            import subprocess
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        except (OSError, subprocess.CalledProcessError):
            commit, dirty = None, None
        metadata["run_reproducibility"] = {
            "git_commit": commit,
            "dirty_worktree": dirty,
            "config_hash": _stable_hash({"method": _identity_value(self.method_config.raw_config), "dataset": _identity_value(self.dataset_config.raw_config)}),
            "method_name": self.method_config.method_name,
            "method_profile": (self.method_config.build_config or {}).get("native_unified_profile", "repo_baseline"),
            "embedding_configuration": _identity_value(self._effective_embedding_params()),
            "reader_model": self.reader_config.model,
            "reader_provider": self.reader_config.provider,
            "reader_identity": self._reader_identity(),
            "prompt_profile": ANSWER_PROMPT_PROFILE,
            "answer_prompt_version": ANSWER_PROMPT_VERSION,
            "judge_provider": self.judge_config.provider,
            "judge_model": self.judge_config.model,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "effective_evidence_budget_tokens": self.context_budget,
            "retrieval_configuration": _identity_value({**(self.method_config.build_config or {}), **(self.method_config.retrieval_config or {})}),
            "category_counts": {
                str(category): sum(1 for result in self.results if result.details.get("category") == category)
                for category in sorted({result.details.get("category") for result in self.results if result.details.get("category") is not None})
            },
            "primary_f1": summary.get("official_f1_cat_1_4", summary.get("mean_f1")),
            "adversarial_score": summary.get("adversarial_abstention_accuracy"),
        }
        metadata["effective_native_adapter_parameters"] = self._effective_adapter_params(runtime=True)
        sanitized_metadata = _sanitize_behavior_config(metadata)
        sanitized_configs = {
            "method_config": _sanitize_behavior_config(self.method_config.raw_config),
            "dataset_config": _sanitize_behavior_config(self.dataset_config.raw_config),
        }
        report = EvaluationReport(
            self.method_config.method_name,
            self.reader_config.model,
            "locomo",
            started.isoformat(),
            ended.isoformat(),
            (ended - started).total_seconds(),
            summary,
            [item.to_dict() for item in self.results],
            sanitized_configs,
            sanitized_metadata,
        )
        # A resumed Native-Unified invocation represents the same logical run.
        # Keep its compact report paths stable instead of accumulating dated
        # siblings that make the artifact set ambiguous to validators.
        artifact_prefix = (
            f"locomo_{self.method_config.method_name}_{self.reader_config.model}"
            "_native_unified"
        ).replace("/", "-").replace("\\", "-")
        self.collector.save_reports(
            report,
            self.output_dir,
            self.build_logs,
            include_result=self.execution_stage != "memory",
            include_memory_build=self.execution_stage != "query",
            include_query_answer=self.execution_stage != "memory",
            use_method_subdir=False,
            artifact_prefix=artifact_prefix,
        )
        self._log(f"Evaluation complete | queries={len(self.results)} | mean_f1={summary['mean_f1'] if summary['mean_f1'] is not None else 'dry run'}")
        return report
