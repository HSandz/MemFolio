import os
import time
from pathlib import Path
from typing import Callable, Dict, Any, Optional, List

from src.config import MethodConfig, DatasetConfig, get_api_config
from src.embedding_resolution import resolve_embedding_for_dataset
from methods.base import MemoryBuildResult, AgentResponse
from utils.llm_client import (
    get_usage_tracker,
    is_batch_provider,
    is_gemini_provider,
)


class AgentManager:

    SUPPORTED_METHODS = {"memfolio": ("methods.memfolio_agent", "MemFolioAgent")}
    UNAVAILABLE_METHODS = frozenset()

    def __init__(
        self,
        method_config: MethodConfig,
        dataset_config: DatasetConfig,
        *,
        batch_api: bool = False,
        batch_gcs_uri: Optional[str] = None,
        batch_wait: bool = False,
        batch_manifest_dir: Optional[Path] = None,
        batch_config_hash: str = "",
        batch_progress_callback: Optional[Callable[[str], None]] = None,
        workers: int = 1,
        query_only: bool = False,
    ):
        self.method_config = method_config
        self.dataset_config = dataset_config
        self.method_name = method_config.method_name.lower()
        self._batch_api = batch_api
        self._batch_gcs_uri = batch_gcs_uri
        self._batch_wait = batch_wait
        self._batch_manifest_dir = batch_manifest_dir
        self._batch_config_hash = batch_config_hash
        self._batch_progress_callback = batch_progress_callback
        self._workers = max(1, int(workers))
        self._query_only = bool(query_only)
        self._resolved_embedding = resolve_embedding_for_dataset(
            method_config.embedding, dataset_config.dataset_name
        )

        self._api_config = get_api_config()

        self._agent = None
        self._context_id: Optional[int] = None
        self._agent_start_time = time.time()

        self._initialize_agent()

    def _initialize_agent(self) -> None:
        if self.method_name in self.UNAVAILABLE_METHODS:
            raise ValueError(
                f"{self.method_name} is configured but has no vendored adapter; "
                "it is intentionally unavailable."
            )
        matched_method = self._matched_method_key(self.method_name)

        if matched_method == "memfolio":
            from methods.memfolio.store import MemFolioStore

            build_config = (
                self.method_config.snapshot_build_config()
                if hasattr(self.method_config, "snapshot_build_config")
                else getattr(self.method_config, "agent_params", {})
            )
            configured_version = build_config.get(
                "memfolio_semantic_version",
                MemFolioStore.SEMANTIC_VERSION,
            )
            if str(configured_version) != MemFolioStore.SEMANTIC_VERSION:
                raise ValueError(
                    "Configured MemFolio semantic version "
                    f"{configured_version!r} does not match the implementation "
                    f"version {MemFolioStore.SEMANTIC_VERSION!r}."
                )

        module_path, class_name = self.SUPPORTED_METHODS[matched_method]
        self._agent = self._create_agent_instance(module_path, class_name, matched_method)

    @property
    def agent(self):
        """Expose an adapter only to retrieval bridges, never for legacy query reuse."""
        return self._agent

    @classmethod
    def _matched_method_key(cls, method_name: str) -> str:
        """Return the adapter key selected for a configured method name."""
        from src.method_identity import normalize_method_name
        key = normalize_method_name(method_name)
        if key != "memfolio":
            raise ValueError(f"Unknown or removed method {method_name!r}. Use memfolio.")
        return key

    @classmethod
    def supports_configured_batch_queries(
        cls,
        method_config: MethodConfig,
    ) -> bool:
        """Check final-answer batching without constructing a mutable adapter.

        This intentionally lives next to adapter dispatch so evaluators do not
        maintain a second, drifting list of method names.
        """
        if not is_batch_provider(method_config.model.provider):
            return False
        method_key = cls._matched_method_key(method_config.method_name)
        params = (
            getattr(method_config, "build_config", None)
            or getattr(method_config, "agent_params", None)
            or getattr(method_config, "raw_config", {}).get("agent_params", {})
        )
        retrieval = getattr(method_config, "retrieval_config", None) or getattr(
            method_config, "raw_config", {}
        ).get("retrieval_config", {})
        if method_key == "memfolio":
            mode = retrieval.get("planner_mode", params.get("planner_mode"))
            # Only the legacy iterative controller has dependent repeated
            # retrieval calls. query_compiler has an explicit two-stage path.
            if mode == "iterative":
                return False
            return int(retrieval.get("planner_rounds", params.get("planner_rounds", 0)) or 0) == 0
        return False

    @classmethod
    def supports_configured_batch_build(cls, method_config: MethodConfig) -> bool:
        """Check whether the adapter has an independent Batch-safe build path."""
        cls._matched_method_key(method_config.method_name)
        return False

    @classmethod
    def supports_configured_memory_snapshots(
        cls,
        method_config: MethodConfig,
    ) -> bool:
        """Check snapshot support without constructing an adapter or provider client."""
        cls._matched_method_key(method_config.method_name)
        return True

    @classmethod
    def supports_configured_embedding_reindex(
        cls,
        method_config: MethodConfig,
    ) -> bool:
        """Return whether canonical snapshot content can rebuild dense indexes."""
        cls._matched_method_key(method_config.method_name)
        return True

    @classmethod
    def resolve_effective_init_params(
        cls,
        method_config: MethodConfig,
        dataset_config: DatasetConfig,
        *,
        batch_api: bool = False,
        batch_gcs_uri: Optional[str] = None,
        batch_wait: bool = False,
        batch_manifest_dir: Optional[Path] = None,
        batch_config_hash: str = "",
        query_only: bool = False,
        workers: int = 1,
    ) -> tuple[str, Dict[str, Any]]:
        """Resolve adapter kwargs without constructing an agent or making provider calls."""
        manager = cls.__new__(cls)
        manager.method_config = method_config
        manager.dataset_config = dataset_config
        manager.method_name = method_config.method_name.lower()
        manager._batch_api = batch_api
        manager._batch_gcs_uri = batch_gcs_uri
        manager._batch_wait = batch_wait
        manager._batch_manifest_dir = batch_manifest_dir
        manager._batch_config_hash = batch_config_hash
        manager._batch_progress_callback = None
        manager._workers = max(1, int(workers))
        manager._query_only = bool(query_only)
        manager._api_config = get_api_config()
        manager._resolved_embedding = resolve_embedding_for_dataset(
            method_config.embedding, dataset_config.dataset_name
        )
        method_key = cls._matched_method_key(manager.method_name)
        return method_key, manager._build_agent_params(method_key)

    def _create_agent_instance(self, module_path: str, class_name: str, method_key: str):
        import importlib
        module = importlib.import_module(module_path)
        agent_class = getattr(module, class_name)

        init_params = self._build_agent_params(method_key)
        return agent_class(**init_params)

    def _resolve_model_runtime(
        self,
        model_config,
    ) -> tuple[Optional[str], str, Dict[str, Any]]:
        """Resolve credentials, endpoint, and provider options for one model block."""
        api_key = model_config.api_key
        provider = model_config.provider.lower()
        if not is_gemini_provider(provider):
            if provider == "modal":
                api_key = api_key or getattr(self._api_config, "modal_api_key", "")
            elif provider == "openrouter":
                api_key = api_key or getattr(
                    self._api_config, "openrouter_api_key", ""
                )
            else:
                api_key = api_key or getattr(self._api_config, "openai_api_key", "")

        configured_base_url = getattr(self._api_config, "openai_base_url", "")
        if provider == "modal":
            configured_base_url = getattr(self._api_config, "modal_base_url", "")
        elif provider == "openrouter":
            configured_base_url = getattr(self._api_config, "openrouter_base_url", "")

        client_kwargs: Dict[str, Any] = {}
        if model_config.local_cache is not None:
            client_kwargs["local_cache"] = model_config.local_cache
        reasoning_effort = getattr(model_config, "reasoning_effort", None)
        if reasoning_effort is not None:
            client_kwargs["reasoning_effort"] = reasoning_effort
        nim_thinking_enabled = getattr(model_config, "nim_thinking_enabled", None)
        if nim_thinking_enabled is not None:
            client_kwargs["nim_thinking_enabled"] = nim_thinking_enabled
        nim_reasoning_budget = getattr(model_config, "nim_reasoning_budget", None)
        if nim_reasoning_budget is not None:
            client_kwargs["nim_reasoning_budget"] = nim_reasoning_budget
        think = getattr(model_config, "think", None)
        if think is not None:
            client_kwargs["think"] = think
        if provider in {"openai", "openrouter", "modal"} and model_config.service_tier is not None:
            client_kwargs["service_tier"] = model_config.service_tier
        if provider == "openrouter":
            if model_config.openrouter_provider is not None:
                client_kwargs["provider_routing"] = dict(
                    model_config.openrouter_provider
                )

        return api_key, model_config.base_url or configured_base_url, client_kwargs

    def _build_agent_params(self, method_key: str) -> Dict[str, Any]:
        model_config = self.method_config.model
        # Merge sections only at the adapter boundary; snapshot identity keeps
        # build and retrieval ownership separate.
        agent_params = {
            **(self.method_config.build_config or {}),
            **(self.method_config.retrieval_config or {}),
        }
        if not agent_params:
            agent_params = self.method_config.agent_params or {}
        effective_max_tokens = model_config.max_completion_tokens or model_config.max_tokens
        api_key, base_url, llm_client_kwargs = self._resolve_model_runtime(model_config)

        params = {
            "model": model_config.name,
            "temperature": model_config.temperature,
            "max_tokens": effective_max_tokens,
            "provider": model_config.provider,
            "api_key": api_key,
            "base_url": base_url,
        }
        if llm_client_kwargs:
            params["llm_client_kwargs"] = llm_client_kwargs

        build_model_config = self.method_config.memorize_model
        if build_model_config is not None:
            build_api_key, build_base_url, build_client_kwargs = (
                self._resolve_model_runtime(build_model_config)
            )
            build_max_tokens = (
                build_model_config.max_completion_tokens
                or build_model_config.max_tokens
            )
        else:
            build_api_key = build_base_url = None
            build_client_kwargs = {}
            build_max_tokens = None

        # Adapters that make build-time LLM calls receive this complete,
        # independently resolved configuration. Adapters without a build LLM
        # simply ignore these kwargs through their existing ``**kwargs``.
        if build_model_config is not None:
            params.update({
                "memory_model": build_model_config.name,
                "memory_provider": build_model_config.provider,
                "memory_temperature": build_model_config.temperature,
                "memory_max_tokens": build_max_tokens,
                "memory_api_key": build_api_key,
                "memory_base_url": build_base_url,
                "memory_llm_client_kwargs": build_client_kwargs,
            })

        if (
            self._batch_api
            and (build_model_config or model_config).batch
            and is_batch_provider(
                (build_model_config or model_config).provider
            )
            and self.supports_configured_batch_build(self.method_config)
        ):
            params.update({
                "vertex_batch_enabled": True,
                "vertex_batch_gcs_uri": self._batch_gcs_uri,
                "vertex_batch_wait": self._batch_wait,
                "vertex_batch_manifest_dir": str(self._batch_manifest_dir) if self._batch_manifest_dir else None,
                "vertex_batch_config_hash": self._batch_config_hash,
                "vertex_batch_progress_callback": self._batch_progress_callback,
            })

        if method_key == "memfolio":
            params.update(agent_params)
            if self.dataset_config.dataset_name == "medmemorybench":
                evaluation = self.dataset_config.raw_config.get("evaluation", {})
                if "evidence_budget_tokens" in evaluation:
                    params["evidence_budget_tokens"] = evaluation["evidence_budget_tokens"]
            params.update({
                "memfolio_workers": getattr(self, "_workers", 1),
                "memory_model": build_model_config.name if build_model_config else model_config.name,
                "memory_provider": build_model_config.provider if build_model_config else model_config.provider,
                "memory_temperature": build_model_config.temperature if build_model_config else model_config.temperature,
                "memory_max_tokens": build_max_tokens or effective_max_tokens,
                "memory_api_key": build_api_key if build_model_config else api_key,
                "memory_base_url": build_base_url if build_model_config else base_url,
                "memory_llm_client_kwargs": build_client_kwargs if build_model_config else llm_client_kwargs,
            })
            if self.method_config.embedding:
                params.update({
                    "embedding_model": self.method_config.embedding.model,
                    "embedding_provider": self.method_config.embedding.provider,
                    "embedding_model_path": self.method_config.embedding.model_path,
                    "embedding_api_key": self.method_config.embedding.api_key,
                    "embedding_base_url": self.method_config.embedding.base_url,
                })


        # Resolve embeddings once, centrally, after method-specific defaults.
        # This prevents a stale YAML dimension from reaching a vector store.
        # A few legacy callers construct AgentManager with __new__ in order to
        # test parameter forwarding.  Resolve lazily for that compatibility
        # path as well as ordinary initialized managers.
        embedding = getattr(self, "_resolved_embedding", None)
        if embedding is None:
            embedding = resolve_embedding_for_dataset(
                self.method_config.embedding, self.dataset_config.dataset_name
            )
        if embedding is not None:
            params.update({
                "embedding_model": embedding.model,
                "embedding_provider": embedding.provider,
                "embedding_model_path": embedding.model_path,
            })
            if embedding.dim is not None:
                params["embedding_dim"] = embedding.dim
            if embedding.api_key:
                params["embedding_api_key"] = embedding.api_key
            if embedding.base_url:
                params["embedding_base_url"] = embedding.base_url

        params["dataset_name"] = self.dataset_config.dataset_name
        if embedding is not None:
            import logging
            logging.getLogger(__name__).info(
                "Dataset: %s | Embedding provider: %s | Embedding model: %s | "
                "Embedding dimension: %s",
                self.dataset_config.dataset_name, embedding.provider,
                embedding.model, embedding.dim if embedding.dim is not None else "runtime-detected",
            )
        return params

    def send_message(
        self,
        message: str,
        memorizing: bool = False,
        context_id: Optional[int] = None,
        is_last_session: bool = False,
        **kwargs,
    ) -> Any:
        if context_id is not None and context_id != self._context_id:
            self._context_id = context_id
            self._agent.set_context_id(context_id)

        if memorizing:
            return self._handle_memorize(
                message,
                is_last_session=is_last_session,
                **kwargs,
            )
        else:
            return self._handle_query(message, **kwargs)

    def supports_batch_queries(self) -> bool:
        """Return whether this adapter can separate retrieval from final generation."""
        adapter_support = getattr(self._agent, "supports_batch_queries", None)
        if callable(adapter_support) and not adapter_support():
            return False
        return bool(
            is_batch_provider(self.method_config.model.provider)
            and hasattr(self._agent, "prepare_batch_query")
            and hasattr(self._agent, "finalize_batch_query")
        )

    def memory_is_ready(self) -> bool:
        """MemFolio has no separate graph-index finalization phase."""
        self._matched_method_key(self.method_name)
        return True

    def supports_memory_snapshots(self) -> bool:
        """Return whether the adapter can persist exact retrieval state."""
        support = getattr(self._agent, "supports_memory_snapshots", None)
        return bool(callable(support) and support())

    def export_memory_state(self, context_id: Optional[int] = None) -> Dict[str, Any]:
        """Export the active adapter's retrieval state."""
        if not self.supports_memory_snapshots():
            raise RuntimeError(f"{self.method_name} does not support memory snapshots")
        if context_id is not None:
            self.set_context_id(context_id)
        return self._agent.export_memory_state(context_id=context_id)

    def export_memory_binary_artifacts(
        self,
        context_id: Optional[int] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Return optional named binary artifacts for snapshot publication."""
        if not self.supports_memory_snapshots():
            raise RuntimeError(f"{self.method_name} does not support memory snapshots")
        exporter = getattr(self._agent, "export_memory_binary_artifacts", None)
        if not callable(exporter):
            return {}
        if context_id is not None:
            self.set_context_id(context_id)
        artifacts = exporter(context_id=context_id)
        if artifacts is None:
            return {}
        if not isinstance(artifacts, dict):
            raise ValueError(f"{self.method_name} binary snapshot artifacts are invalid")
        return artifacts

    def import_memory_state(
        self,
        state: Dict[str, Any],
        context_id: Optional[int] = None,
    ) -> None:
        """Restore the active adapter's retrieval state."""
        if not self.supports_memory_snapshots():
            raise RuntimeError(f"{self.method_name} does not support memory snapshots")
        self._agent.import_memory_state(state, context_id=context_id)
        resolved_context_id = state.get("context_id") if context_id is None else context_id
        if resolved_context_id is not None:
            # Dataset contexts are not universally numeric (LoCoMo sample IDs
            # are strings), so preserve the adapter's opaque identity.
            self._context_id = resolved_context_id

    def reindex_memory_state(
        self,
        state: Dict[str, Any],
        context_id: Optional[int] = None,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Rebuild only embedding-derived snapshot state with this adapter."""
        if not self.supports_configured_embedding_reindex(self.method_config):
            raise RuntimeError(
                f"{self.method_name} does not support embedding reindexing"
            )
        reindexer = getattr(self._agent, "reindex_memory_state", None)
        if not callable(reindexer):
            raise RuntimeError(
                f"{self.method_name} does not expose embedding reindexing"
            )
        result = reindexer(state, context_id=context_id)
        if not isinstance(result, tuple) or len(result) != 2:
            raise ValueError(f"{self.method_name} returned invalid reindex state")
        reindexed_state, details = result
        if not isinstance(reindexed_state, dict) or not isinstance(details, dict):
            raise ValueError(f"{self.method_name} returned invalid reindex metadata")
        return reindexed_state, details

    def get_batch_llm_client(self):
        """Expose the managed client only for the evaluator's batch transport."""
        if not self.supports_batch_queries():
            return None
        return getattr(self._agent, "_llm_client", None)

    def uses_query_compiler(self) -> bool:
        return self._matched_method_key(self.method_name) == "memfolio" and getattr(self._agent, "planner_mode", None) == "query_compiler"

    def prepare_query_compiler(self, message: str, **kwargs) -> Dict[str, Any]:
        if not self.uses_query_compiler():
            raise RuntimeError("Query compiler is not enabled")
        return self._agent.prepare_query_compiler(message, **kwargs)

    def prepare_query_compiler_gate(self, message: str, **kwargs) -> Dict[str, Any]:
        """Run MemFolio's local compiler gate for real-time and batch paths."""
        if not self.uses_query_compiler():
            raise RuntimeError("Query compiler is not enabled")
        query_system_prompt = kwargs.pop("query_system_prompt", None)
        if query_system_prompt is not None:
            kwargs["answer_system_prompt"] = query_system_prompt
        context_id = kwargs.pop("context_id", None)
        if context_id is not None and context_id != self._context_id:
            self._context_id = context_id
            self._agent.set_context_id(context_id)
        return self._agent.prepare_query_compiler_gate(message, None, **kwargs)

    def prepare_query_compiler_result(self, message: str, content: str, **kwargs) -> Dict[str, Any]:
        if not self.uses_query_compiler():
            raise RuntimeError("Query compiler is not enabled")
        query_system_prompt = kwargs.pop("query_system_prompt", None)
        if query_system_prompt is not None:
            kwargs["answer_system_prompt"] = query_system_prompt
        context_id = kwargs.pop("context_id", None)
        if context_id is not None and context_id != self._context_id:
            self._context_id = context_id
            self._agent.set_context_id(context_id)
        return self._agent.prepare_query_compiler_result(message, content, **kwargs)

    def prepare_batch_query(self, message: str, **kwargs) -> Dict[str, Any]:
        """Prepare local retrieval and an immutable final-answer request."""
        if not self.supports_batch_queries():
            raise RuntimeError(f"{self.method_name} does not support batch queries")
        query_system_prompt = kwargs.pop("query_system_prompt", None)
        if query_system_prompt is not None and self._matched_method_key(self.method_name) == "memfolio":
            kwargs["answer_system_prompt"] = query_system_prompt
            query_system_prompt = None
        context_id = kwargs.pop("context_id", None)
        if context_id is not None and context_id != self._context_id:
            self._context_id = context_id
            self._agent.set_context_id(context_id)
        tracker = get_usage_tracker()
        tracker.set_phase("query")
        with tracker.scope("query.retrieval_preparation"):
            return self._agent.prepare_batch_query(
                message,
                system_message=query_system_prompt,
                **kwargs,
            )

    def supports_staged_queries(self) -> bool:
        """Return whether retrieval and final generation can run separately."""
        adapter_support = getattr(self._agent, "supports_staged_queries", None)
        if callable(adapter_support) and not adapter_support():
            return False
        return bool(
            hasattr(self._agent, "prepare_batch_query")
            and hasattr(self._agent, "finalize_batch_query")
            and getattr(self._agent, "_llm_client", None) is not None
        )

    def prepare_query(self, message: str, **kwargs) -> Dict[str, Any]:
        """Run retrieval and freeze the exact final-answer request."""
        if not self.supports_staged_queries():
            raise RuntimeError(f"{self.method_name} does not support staged queries")
        query_system_prompt = kwargs.pop("query_system_prompt", None)
        context_id = kwargs.pop("context_id", None)
        if context_id is not None and context_id != self._context_id:
            self.set_context_id(context_id)
        tracker = get_usage_tracker()
        tracker.set_phase("query")
        if query_system_prompt is None or self._matched_method_key(self.method_name) == "memfolio":
            from utils.templates import get_template_manager
            template_manager = get_template_manager(self.dataset_config.dataset_name)
            default_system_message = template_manager.get_system_message()
            if query_system_prompt is not None:
                kwargs["answer_system_prompt"] = query_system_prompt
            query_system_prompt = default_system_message
        started_at = time.time()
        with tracker.scope("query.retrieval_preparation"):
            prepared = self._agent.prepare_batch_query(
                message,
                system_message=query_system_prompt,
                **kwargs,
            )
        return {"prepared": prepared, "started_at": started_at}

    def retrieve_query(self, message: str, **kwargs) -> Dict[str, Any]:
        """Run the adapter's existing retrieval preparation without answering."""
        if not hasattr(self._agent, "prepare_batch_query"):
            raise RuntimeError(
                f"{self.method_name} does not expose separable retrieval"
            )

        query_system_prompt = kwargs.pop("query_system_prompt", None)
        context_id = kwargs.pop("context_id", None)
        if context_id is not None and context_id != self._context_id:
            self.set_context_id(context_id)

        if (
            query_system_prompt is None
            or self._matched_method_key(self.method_name) == "memfolio"
        ):
            from utils.templates import get_template_manager
            template_manager = get_template_manager(
                self.dataset_config.dataset_name
            )
            default_system_message = template_manager.get_system_message()
            if query_system_prompt is not None:
                kwargs["answer_system_prompt"] = query_system_prompt
            query_system_prompt = default_system_message

        tracker = get_usage_tracker()
        tracker.set_phase("query")
        started_at = time.time()
        with tracker.scope("query.retrieval_preparation"):
            if self.uses_query_compiler():
                gate = self._agent.prepare_query_compiler_gate(
                    message, query_system_prompt, **kwargs
                )
                if gate["prepared"] is not None:
                    prepared = gate["prepared"]
                    return {
                        "output": "", "query_time": time.time() - started_at,
                        "retrieved_count": prepared.get("retrieved_count", 0),
                        "retrieved_memories": prepared.get("retrieved_memories", []),
                        "extra": prepared.get("extra", {}),
                    }
                compiler = gate["compiler"]
                with tracker.scope("memfolio.query_compiler"):
                    try:
                        response = self._agent._llm_client.chat(
                            compiler["messages"],
                            temperature=compiler["temperature"],
                            max_tokens=compiler["max_tokens"],
                            response_format=compiler["response_format"],
                            response_json_schema=compiler[
                                "response_json_schema"
                            ],
                        )
                    except TypeError:
                        response = self._agent._llm_client.chat(
                            compiler["messages"],
                            temperature=compiler["temperature"],
                            max_tokens=compiler["max_tokens"],
                        )
                prepared = self._agent.prepare_query_compiler_result(
                    message,
                    str(getattr(response, "content", "")),
                    query_system_prompt,
                    query_compiler_gate_telemetry=gate["telemetry"],
                    **kwargs,
                )
            else:
                prepared = self._agent.prepare_batch_query(
                    message,
                    system_message=query_system_prompt,
                    **kwargs,
                )

        return {
            "output": "",
            "query_time": time.time() - started_at,
            "retrieved_count": prepared.get("retrieved_count", 0),
            "retrieved_memories": prepared.get("retrieved_memories", []),
            "extra": prepared.get("extra", {}),
        }

    def answer_prepared_query(self, staged_query: Dict[str, Any]) -> Dict[str, Any]:
        """Generate from a frozen retrieval request and preserve legacy timing."""
        if not self.supports_staged_queries():
            raise RuntimeError(f"{self.method_name} does not support staged queries")
        prepared = staged_query["prepared"]
        tracker = get_usage_tracker()
        tracker.set_phase("query")
        with tracker.scope("query.answer_realtime"):
            response = self._agent._llm_client.chat(prepared["messages"])
        finalized = self._agent.finalize_batch_query(prepared, response.content)
        return {
            "output": finalized.output,
            "query_time": time.time() - staged_query["started_at"],
            "retrieved_count": finalized.retrieved_count,
            "retrieved_memories": finalized.retrieved_memories,
            "extra": finalized.extra,
            "answer_usage": {
                "transport": "realtime",
                "input_tokens": getattr(response, "input_tokens", 0),
                "output_tokens": getattr(response, "output_tokens", 0),
                "visible_output_tokens": getattr(response, "visible_output_tokens", 0),
                "thinking_tokens": getattr(response, "thinking_tokens", 0),
                "finish_reason": getattr(response, "finish_reason", None),
                "duration_seconds": getattr(response, "latency", None),
            },
        }

    def finalize_batch_query(
        self,
        prepared: Dict[str, Any],
        content: str,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
    ) -> AgentResponse:
        """Convert one Vertex output row to the method's normal response shape."""
        response = self._agent.finalize_batch_query(prepared, content)
        record_usage = getattr(self._agent, "record_batch_query_usage", None)
        if callable(record_usage) and input_tokens is not None and output_tokens is not None:
            record_usage(response, input_tokens, output_tokens)
        return response

    def _handle_memorize(
        self,
        message: str,
        is_last_session: bool = False,
        **kwargs,
    ) -> MemoryBuildResult:
        get_usage_tracker().set_phase("memorize")
        start_time = time.time()

        result = self._agent.memorize(
            message,
            is_last_session=is_last_session,
            **kwargs,
        )

        memory_time = time.time() - start_time

        if isinstance(result, MemoryBuildResult):
            result.time_cost = memory_time
            return result

        if isinstance(result, dict):
            return MemoryBuildResult(
                success=result.get("success", True),
                method=result.get("method", self.method_name),
                action=result.get("action", "add_to_memory"),
                input_content=message,
                stored_content=result.get("stored_content", message),
                memory_entries=result.get("memory_entries", []),
                chunk_count=result.get("chunk_count", self._agent.memory_size),
                time_cost=memory_time,
                extra={}
            )

        return MemoryBuildResult(
            success=True,
            method=self.method_name,
            action="add_to_memory",
            input_content=message,
            stored_content=message,
            memory_entries=[],
            chunk_count=self._agent.memory_size,
            time_cost=memory_time,
        )

    def supports_staged_memory(self) -> bool:
        """Return whether memory construction exposes preparation and commit stages."""
        return bool(
            hasattr(self._agent, "prepare_memory_sessions")
            and hasattr(self._agent, "commit_prepared_memory")
        )

    def prepare_memory_sessions(self, message: str, **kwargs):
        if not self.supports_staged_memory():
            raise RuntimeError(f"{self.method_name} does not support staged memory")
        context_id = kwargs.get("context_id")
        if context_id is not None and context_id != self._context_id:
            self._context_id = context_id
            self._agent.set_context_id(context_id)
        get_usage_tracker().set_phase("memorize")
        return self._agent.prepare_memory_sessions(message, **kwargs)

    def commit_prepared_memory(self, prepared_sessions, **kwargs):
        if not self.supports_staged_memory():
            raise RuntimeError(f"{self.method_name} does not support staged memory")
        get_usage_tracker().set_phase("memorize")
        return self._agent.commit_prepared_memory(prepared_sessions, **kwargs)

    def _handle_query(self, message: str, **kwargs) -> Dict[str, Any]:
        get_usage_tracker().set_phase("query")
        query_system_prompt = kwargs.pop("query_system_prompt", None)
        if query_system_prompt is None or self._matched_method_key(self.method_name) == "memfolio":
            from utils.templates import get_template_manager
            template_manager = get_template_manager(self.dataset_config.dataset_name)
            default_system_message = template_manager.get_system_message()
            if query_system_prompt is not None:
                kwargs["answer_system_prompt"] = query_system_prompt
            query_system_prompt = default_system_message

        start_time = time.time()

        with get_usage_tracker().scope("query.answer_realtime"):
            response = self._agent.query(
                message,
                system_message=query_system_prompt,
                **kwargs,
            )

        query_time = time.time() - start_time

        return {
            "output": response.output,
            "query_time": query_time,
            "retrieved_count": response.retrieved_count,
            "retrieved_memories": response.retrieved_memories,
            "extra": response.extra,
        }

    def reset(self) -> None:
        if self._agent:
            self._agent.reset()
        self._context_id = None
        self._agent_start_time = time.time()

    def set_context_id(self, context_id: int) -> None:
        self._context_id = context_id
        if self._agent:
            self._agent.set_context_id(context_id)

    def get_info(self) -> Dict[str, Any]:
        info = {
            "method_name": self.method_name,
            "context_id": self._context_id,
        }
        if self._agent:
            info.update(self._agent.get_info())
        return info


def create_agent_manager(
    method_config: MethodConfig,
    dataset_config: DatasetConfig,
) -> AgentManager:
    return AgentManager(method_config, dataset_config)


def list_available_methods() -> List[str]:
    return list(AgentManager.SUPPORTED_METHODS.keys())
