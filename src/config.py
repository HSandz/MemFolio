"""Configuration loading module - method config, dataset config, and environment variables."""

import os
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field

import yaml
from utils.llm_cache import LocalCachePreference, validate_local_cache_preference

try:
    from dotenv import load_dotenv
    HAS_DOTENV = True
except ImportError:
    HAS_DOTENV = False


# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

PROMPT_PROTOCOLS = frozenset({"type_aware", "neutral"})


def resolve_prompt_protocol(value: Any) -> str:
    """Validate the answer-prompt protocol selected by a dataset config."""
    if not isinstance(value, str) or value not in PROMPT_PROTOCOLS:
        allowed = ", ".join(sorted(PROMPT_PROTOCOLS))
        raise ValueError(
            "evaluation.prompt_protocol must be one of "
            f"{allowed}; got {value!r}"
        )
    return value

MEMFOLIO_BUILD_CONFIG_KEYS = {
    "memfolio_semantic_version",
    "enable_episodes", "enable_state_claims", "enable_state_compilation",
    "extraction_max_tokens", "extraction_temperature", "max_claims_per_episode",
    "max_state_claims_per_episode",
    "update_prompt_projection", "extraction_policy_mode",
    "state_candidate_top_k", "state_current_candidate_top_k",
    "state_candidate_min_similarity", "update_min_confidence",
    "update_temperature", "update_max_tokens", "store_raw_episode_text",
    "enable_bitemporal_time", "event_time_normalization_enabled",
    "preserve_turn_evidence",
}

MEMFOLIO_RETRIEVAL_CONFIG_KEYS = {
    "inject_source_evidence", "max_context_tokens", "max_source_excerpts_per_claim",
    "query_compiler_plan_cache_enabled", "query_compiler_plan_cache_path",
    "provenance_reconstruction_enabled",
    "structured_scaffold_mode", "retrieve_claims", "retrieve_episodes",
    "retrieve_turns", "claim_top_k", "episode_top_k", "turn_top_k",
    "candidate_count", "fusion_mode", "rrf_k", "claim_retrieval_weight",
    "episode_retrieval_weight", "turn_retrieval_weight",
    "turn_lexical_retrieval_enabled", "turn_lexical_retrieval_weight",
    "temporal_retrieval_enabled", "temporal_retrieval_weight", "ppr_enabled",
    "ppr_alpha", "ppr_max_iterations", "ppr_tolerance", "ppr_expand_hops",
    "ppr_mix_weight", "ppr_weight_supersedes", "ppr_weight_refines",
    "ppr_weight_conflict", "ppr_weight_evidence", "selector_mode",
    "evidence_count", "turn_evidence_count", "mmr_lambda",
    "state_relation_bonus", "source_diversity_bonus",
    "representation_balance_bonus", "max_episode_source_excerpts_total",
    "planner_rounds", "planner_mode", "query_compiler_max_searches",
    "query_compiler_max_tokens", "planner_max_requests", "planner_temperature",
    "planner_max_tokens", "planner_merge_mode", "query_manager_reuse_mode",
    "query_memory_guard_enabled", "query_memory_reserve_mb",
    "query_memory_max_fraction", "query_memory_min_available_mb",
    "query_worker_memory_estimate_mb", "score_calibration_mode",
    "turn_lexical_mode", "turn_sparse_unit", "bm25_k1", "bm25_b",
    "turn_chunk_min_chars", "turn_chunk_max_per_turn",
    "episode_relevance_mode", "episode_summary_weight",
    "episode_best_turn_weight", "episode_excerpt_mode",
    "episode_support_turn_bonus", "answer_context_layout",
    "retrieval_diagnostics_level", "source_coherence_claim_source_mode",
    "source_coherence_claim_max_sources",
    "source_coherent_use_state_relation_bonus",
    "source_coherent_use_representation_balance_bonus",
    "source_coherent_use_source_diversity_bonus", "local_reranker_mode",
    "local_reranker_model", "local_reranker_top_k", "local_reranker_batch_size",
    "local_reranker_weight", "local_reranker_max_length",
    "local_reranker_min_available_mb", "local_reranker_auto_disable_on_low_memory",
    "temporal_query_mode", "evidence_budget_mode", "adaptive_evidence_min",
    "adaptive_evidence_max", "source_coherence_max_sources",
    "source_coherence_start_rank", "source_coherence_score_ratio",
    "source_coherence_score_mass", "source_coherence_additional_candidates",
    "source_coherence_additional_weight", "source_coherence_bonus",
    "source_coherence_penalty", "raw_evidence_expansion_enabled",
    "raw_evidence_window_radius", "raw_evidence_token_budget",
    "raw_evidence_per_session_token_budget", "raw_evidence_anchor_types",
    "raw_evidence_budget_allocation_mode", "raw_evidence_render_mode",
    "turn_channel_quota_enabled", "turn_bm25_min_quota", "turn_dense_min_quota",
    "turn_quota_fill_mode", "query_compiler_role_coverage_enabled",
    "query_compiler_min_results_per_role", "query_compiler_gate_enabled",
    "query_compiler_gate_mode", "query_compiler_gate_score_ratio",
    "query_compiler_gate_require_complexity_signal",
}

# Retained for existing YAML and audit snapshots; runtime-inert legacy controls.
MEMFOLIO_INERT_RETRIEVAL_CONFIG_KEYS = {
    "query_manager_reuse_mode", "query_memory_guard_enabled",
    "query_memory_reserve_mb", "query_memory_max_fraction",
    "query_memory_min_available_mb", "query_worker_memory_estimate_mb",
}


@dataclass
class APIConfig:
    """API configuration."""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    modal_api_key: str = ""
    modal_base_url: str = ""

    bigmodel_api_key: str = ""
    bigmodel_base_url: str = "https://open.bigmodel.cn/api/paas/v4"

    azure_api_key: str = ""
    azure_endpoint: str = ""
    azure_api_version: str = "2024-02-01"
    azure_deployment: str = ""

    anthropic_api_key: str = ""
    google_ai_studio_api_keys: str = ""
    google_auth_mode: str = ""

    default_llm_model: str = "gpt-4o-mini"
    default_embedding_model: str = "text-embedding-3-small"
    embedding_provider: str = "openai"

    judge_model: str = ""
    judge_provider: str = "openai"
    judge_api_key: str = ""
    judge_api_keys: str = ""
    judge_base_url: str = ""
    judge_temperature: float = 1.0
    judge_reasoning_effort: Optional[Union[str, int]] = None
    judge_service_tier: Optional[str] = None
    judge_client_max_tokens: int = 10000
    judge_max_tokens: int = 500
    judge_mcd_max_tokens: int = 2000

    @property
    def use_azure(self) -> bool:
        return bool(self.azure_api_key and self.azure_endpoint)

    @property
    def is_configured(self) -> bool:
        if self.use_azure:
            return True
        return bool(
            self.openai_api_key or self.openrouter_api_key or self.modal_api_key
        )

    def get_judge_model(self) -> str:
        return self.judge_model or self.default_llm_model

    def get_judge_provider(self) -> str:
        return self.judge_provider

    def get_judge_api_key(self) -> str:
        provider = self.get_judge_provider().lower()
        if provider in {"ai_studio", "gemini"}:
            return self.judge_api_keys or self.judge_api_key or self.google_ai_studio_api_keys
        if provider == "vertex":
            return self.judge_api_key
        if provider == "modal":
            return self.judge_api_key or self.modal_api_key
        if provider == "openrouter":
            return self.judge_api_key or self.openrouter_api_key
        return self.judge_api_key or self.openai_api_key

    def get_judge_base_url(self) -> str:
        provider = self.get_judge_provider().lower()
        if provider == "modal":
            return self.judge_base_url or self.modal_base_url
        if provider == "openrouter":
            return self.judge_base_url or self.openrouter_base_url
        return self.judge_base_url or self.openai_base_url

    def get_judge_temperature(self) -> float:
        return self.judge_temperature

    def get_judge_reasoning_effort(self) -> Optional[Union[str, int]]:
        return self.judge_reasoning_effort

    def get_judge_client_max_tokens(self) -> int:
        return self.judge_client_max_tokens

    def get_judge_max_tokens(self, query_type: Optional[str] = None) -> int:
        if query_type == "multi_hop_clinical_deduction":
            return self.judge_mcd_max_tokens
        return self.judge_max_tokens


def load_env_config(env_path: Optional[Path] = None) -> APIConfig:
    """Load environment configuration."""
    if env_path is None:
        env_path = PROJECT_ROOT / ".env"

    if HAS_DOTENV and env_path.exists():
        load_dotenv(env_path)

    openai_api_key = os.getenv("OPENAI_API_KEY", "")
    openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_base_url = os.getenv(
        "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
    )
    modal_api_key = os.getenv("MODAL_API_KEY", "") or os.getenv("MODAL_PROXY_TOKEN", "")
    modal_base_url = os.getenv("MODAL_BASE_URL", "")
    bigmodel_api_key = os.getenv("BIGMODEL_API_KEY", "")
    bigmodel_base_url = os.getenv("BIGMODEL_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")

    # Only use BigModel config when BIGMODEL_API_KEY is explicitly set
    if bigmodel_api_key:
        openai_api_key = bigmodel_api_key
        # Only override base_url if BIGMODEL_BASE_URL is explicitly set in env
        env_bigmodel_base_url = os.getenv("BIGMODEL_BASE_URL")
        if env_bigmodel_base_url:
            openai_base_url = env_bigmodel_base_url

    raw_judge_reasoning_effort = os.getenv("JUDGE_REASONING_EFFORT")
    if raw_judge_reasoning_effort and raw_judge_reasoning_effort.strip().isdigit():
        judge_reasoning_effort: Optional[Union[str, int]] = int(raw_judge_reasoning_effort)
    else:
        judge_reasoning_effort = raw_judge_reasoning_effort or None

    return APIConfig(
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        openrouter_api_key=openrouter_api_key,
        openrouter_base_url=openrouter_base_url,
        modal_api_key=modal_api_key,
        modal_base_url=modal_base_url,
        bigmodel_api_key=bigmodel_api_key,
        bigmodel_base_url=bigmodel_base_url,
        azure_api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        azure_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", ""),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        google_ai_studio_api_keys=(
            os.getenv("GOOGLE_AI_STUDIO_API_KEYS", "")
            or os.getenv("GOOGLE_AI_STUDIO_API_KEY", "")
            or os.getenv("GOOGLE_API_KEY", "")
            or os.getenv("GEMINI_API_KEY", "")
        ),
        google_auth_mode=(
            os.getenv("GOOGLE_VERTEX_AUTH_MODE", "")
            or os.getenv("GOOGLE_AUTH_MODE", "")
        ),
        default_llm_model=os.getenv("DEFAULT_LLM_MODEL", "gpt-4o-mini"),
        default_embedding_model=os.getenv("DEFAULT_EMBEDDING_MODEL", "text-embedding-3-small"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "openai"),
        judge_model=os.getenv("JUDGE_MODEL", ""),
        judge_provider=os.getenv("JUDGE_PROVIDER", "openai"),
        judge_api_key=os.getenv("JUDGE_API_KEY", ""),
        judge_api_keys=os.getenv("JUDGE_API_KEYS", ""),
        judge_base_url=os.getenv("JUDGE_BASE_URL", ""),
        judge_temperature=float(os.getenv("JUDGE_TEMPERATURE", "1.0")),
        judge_reasoning_effort=judge_reasoning_effort,
        judge_service_tier=os.getenv("JUDGE_SERVICE_TIER") or None,
        judge_client_max_tokens=int(os.getenv("JUDGE_CLIENT_MAX_TOKENS", "10000")),
        judge_max_tokens=int(os.getenv("JUDGE_MAX_TOKENS", "500")),
        judge_mcd_max_tokens=int(os.getenv("JUDGE_MCD_MAX_TOKENS", "2000")),
    )


@dataclass
class ModelConfig:
    """Model configuration."""
    provider: str = "openai"
    name: str = "gpt-4o-mini"
    temperature: float = 1.0
    max_tokens: int = 2000
    max_completion_tokens: Optional[int] = None  # For new models (gpt-5.x, o1-*, o3-*)
    reasoning_effort: Optional[Union[str, int]] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    openrouter_provider: Optional[Dict[str, Any]] = None
    openrouter_service_tier: Optional[str] = None
    service_tier: Optional[str] = None
    nim_thinking_enabled: Optional[bool] = None
    nim_reasoning_budget: Optional[int] = None
    think: Optional[bool] = None
    batch: bool = True
    local_cache: LocalCachePreference = None


def _parse_openrouter_options(
    model_data: Dict[str, Any],
    section: str,
) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse OpenRouter-only request options from a model config block."""
    openrouter_data = model_data.get("openrouter", {})
    if openrouter_data is None:
        openrouter_data = {}
    if not isinstance(openrouter_data, dict):
        raise ValueError(f"{section}.openrouter must be a mapping")

    provider_routing = openrouter_data.get("provider")
    if provider_routing is not None and not isinstance(provider_routing, dict):
        raise ValueError(f"{section}.openrouter.provider must be a mapping")
    service_tier = openrouter_data.get("service_tier")
    if service_tier is not None and not isinstance(service_tier, str):
        raise ValueError(f"{section}.openrouter.service_tier must be a string")
    return (
        dict(provider_routing) if provider_routing is not None else None,
        service_tier,
    )


def _parse_nim_options(
    model_data: Dict[str, Any],
    section: str,
) -> tuple[Optional[bool], Optional[int]]:
    """Parse NIM Nemotron thinking controls for Bifrost's passthrough API."""
    nim_data = model_data.get("nim", {})
    if nim_data is None:
        nim_data = {}
    if not isinstance(nim_data, dict):
        raise ValueError(f"{section}.nim must be a mapping")

    enabled = nim_data.get("enable_thinking")
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError(f"{section}.nim.enable_thinking must be a boolean")

    budget = nim_data.get("reasoning_budget")
    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, int):
            raise ValueError(f"{section}.nim.reasoning_budget must be an integer")
        if not -1 <= budget <= 32768:
            raise ValueError(
                f"{section}.nim.reasoning_budget must be between -1 and 32768"
            )
    return enabled, budget


def _parse_think_option(model_data: Dict[str, Any], section: str) -> Optional[bool]:
    """Parse the optional OpenAI-compatible ``think`` request flag."""
    think = model_data.get("think")
    if think is not None and not isinstance(think, bool):
        raise ValueError(f"{section}.think must be a boolean")
    return think


def parse_model_config(model_data: Dict[str, Any], section: str, **defaults: Any) -> ModelConfig:
    """Parse a query, memorize, or judge model with the same provider options."""
    if not isinstance(model_data, dict):
        raise ValueError(f"{section} must be a mapping")
    batch = model_data.get("batch", True)
    if not isinstance(batch, bool):
        raise ValueError(f"{section}.batch must be a boolean")
    local_cache = validate_local_cache_preference(model_data.get("local_cache"), f"{section}.local_cache")
    routing, legacy_tier = _parse_openrouter_options(model_data, section)
    tier = model_data.get("service_tier", legacy_tier)
    if tier is not None and not isinstance(tier, str):
        raise ValueError(f"{section}.service_tier must be a string")
    if "service_tier" in model_data and legacy_tier is not None and tier != legacy_tier:
        raise ValueError(f"{section}.service_tier conflicts with openrouter.service_tier")
    nim_enabled, nim_budget = _parse_nim_options(model_data, section)
    return ModelConfig(
        **{key: model_data.get(key, defaults.get(key, getattr(ModelConfig(), key)))
           for key in ("provider", "name", "temperature", "max_tokens",
                       "max_completion_tokens", "reasoning_effort", "api_key", "base_url")},
        openrouter_provider=routing,
        openrouter_service_tier=legacy_tier,
        service_tier=tier,
        nim_thinking_enabled=nim_enabled,
        nim_reasoning_budget=nim_budget,
        think=_parse_think_option(model_data, section),
        batch=batch,
        local_cache=local_cache,
    )


@dataclass
class JudgeModelConfig(ModelConfig):
    mcd_max_completion_tokens: int = 2000
    client_max_completion_tokens: int = 10000
    include_reason: bool = True


def resolve_judge_model_config(method_config: Optional["MethodConfig"], api_config: APIConfig) -> JudgeModelConfig:
    """Resolve explicitly present YAML judge fields before legacy environment values."""
    raw = (getattr(method_config, "raw_config", {}).get("judge_model") if method_config else None) or {}
    if not isinstance(raw, dict):
        raise ValueError("judge_model must be a mapping")
    include_reason = raw.get("include_reason", True)
    if not isinstance(include_reason, bool):
        raise ValueError("judge_model.include_reason must be a boolean")
    provider = raw.get("provider", api_config.get_judge_provider())
    if provider == "openrouter":
        provider_key = getattr(api_config, "openrouter_api_key", "")
        provider_url = getattr(api_config, "openrouter_base_url", "https://openrouter.ai/api/v1")
    elif provider == "modal":
        provider_key = getattr(api_config, "modal_api_key", "")
        provider_url = getattr(api_config, "modal_base_url", "")
    elif provider in {"gemini", "ai_studio"}:
        provider_key = getattr(api_config, "google_ai_studio_api_keys", "")
        provider_url = ""
    elif provider == "anthropic":
        provider_key = getattr(api_config, "anthropic_api_key", "")
        provider_url = ""
    elif provider == "azure":
        provider_key = getattr(api_config, "azure_api_key", "")
        provider_url = getattr(api_config, "azure_endpoint", "")
    elif provider == "vertex":
        provider_key = ""
        provider_url = ""
    else:
        provider_key = getattr(api_config, "openai_api_key", "")
        provider_url = getattr(api_config, "openai_base_url", "https://api.openai.com/v1")
    defaults = {
        "provider": provider,
        "name": api_config.get_judge_model(),
        "temperature": getattr(api_config, "judge_temperature", 1.0),
        "max_tokens": getattr(api_config, "judge_max_tokens", 500),
        "max_completion_tokens": getattr(api_config, "judge_max_tokens", 500),
        "reasoning_effort": getattr(api_config, "judge_reasoning_effort", None),
        "api_key": (getattr(api_config, "judge_api_keys", "") or getattr(api_config, "judge_api_key", "") or provider_key)
                   if provider in {"gemini", "ai_studio"} else getattr(api_config, "judge_api_key", "") or provider_key,
        "base_url": getattr(api_config, "judge_base_url", "") or provider_url,
    }
    model = parse_model_config(raw, "judge_model", **defaults)
    if "service_tier" not in raw and not (raw.get("openrouter") or {}).get("service_tier"):
        model.service_tier = getattr(api_config, "judge_service_tier", None)
    if "max_completion_tokens" not in raw and "max_tokens" in raw:
        model.max_completion_tokens = raw["max_tokens"]
    return JudgeModelConfig(**vars(model),
        mcd_max_completion_tokens=raw.get("mcd_max_completion_tokens", getattr(api_config, "judge_mcd_max_tokens", 2000)),
        client_max_completion_tokens=raw.get("client_max_completion_tokens", getattr(api_config, "judge_client_max_tokens", 10000)),
        include_reason=include_reason)


def judge_configuration_snapshot(judge: JudgeModelConfig) -> Dict[str, Any]:
    """Non-secret effective judge settings for run and resume identity."""
    from urllib.parse import urlsplit, urlunsplit
    from utils.llm_cache import endpoint_identity

    raw_url = judge.base_url or ""
    parsed_url = urlsplit(raw_url)
    safe_url = (
        urlunsplit((parsed_url.scheme, parsed_url.netloc, parsed_url.path, "", ""))
        if parsed_url.path.rstrip("/") in {"", "/v1", "/api/v1"}
        and not (parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment)
        else None
    )
    return {
        "provider": judge.provider, "model": judge.name,
        "batch": judge.batch,
        "local_cache": judge.local_cache,
        "temperature": judge.temperature,
        "max_completion_tokens": judge.max_completion_tokens,
        "mcd_max_completion_tokens": judge.mcd_max_completion_tokens,
        "client_max_completion_tokens": judge.client_max_completion_tokens,
        "include_reason": judge.include_reason,
        "reasoning_effort": judge.reasoning_effort,
        "service_tier": judge.service_tier,
        "base_url": safe_url,
        "endpoint_identity": endpoint_identity(raw_url) if raw_url else None,
        "openrouter": {"provider": judge.openrouter_provider} if judge.openrouter_provider is not None else None,
        "think": judge.think,
        "nim": {"enable_thinking": judge.nim_thinking_enabled,
                "reasoning_budget": judge.nim_reasoning_budget},
    }


@dataclass
class EmbeddingConfig:
    """Embedding configuration."""
    provider: str = "openai"
    model: str = "text-embedding-3-small"
    model_path: Optional[str] = None  # Local model path
    dim: Optional[int] = None  # Embedding dimension
    api_key: Optional[str] = None  # API key for embedding service
    base_url: Optional[str] = None  # Base URL for embedding service


def _expand_preset(data: dict) -> dict:
    """Expand a shipped preset once. Persist the complete configuration in snapshots."""
    if "preset" not in data:
        return data
    if data.pop("preset") != "memfolio-v1" or data.get("method_name") != "memfolio":
        raise ValueError("Unknown MemFolio preset")
    path = Path(__file__).resolve().parents[1] / "configs/defaults/memfolio-v1.yaml"
    defaults = yaml.safe_load(path.read_text(encoding="utf-8"))
    for section, base in defaults.items():
        overrides = data.get(section, {})
        if not isinstance(overrides, dict):
            raise ValueError(f"{section} must be a mapping")
        data[section] = {**base, **overrides}
    # Older snapshots recorded both names. Keep the same effective limits and hashes.
    for section in ("memorize_model", "query_model"):
        model = data.get(section)
        if isinstance(model, dict) and model.get("max_completion_tokens") is not None:
            model.setdefault("max_tokens", model["max_completion_tokens"])
    return data


def _validate_profile_keys(data: dict) -> None:
    """Fail on unknown user settings without rejecting historical snapshot fields."""
    if data.get("method_name") != "memfolio":
        return
    for section, allowed in (
        ("build_config", MEMFOLIO_BUILD_CONFIG_KEYS | {"native_unified_profile"}),
        ("retrieval_config", MEMFOLIO_RETRIEVAL_CONFIG_KEYS),
        ("native_unified", {"context_budget_tokens", "budgeting_tokenizer", "record_time_normalization_enabled"}),
    ):
        values = data.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"{section} must be a mapping")
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"Unsupported {section} settings: {', '.join(unknown)}")


@dataclass
class MethodConfig:
    """Method configuration."""
    method_name: str
    method_type: str  # baseline / rag / agentic_memory
    description: str = ""

    # ``model`` remains the effective query model for compatibility with
    # evaluator code and historical YAML files. ``query_model`` is its
    # explicit, user-facing alias in newly written configurations.
    model: ModelConfig = field(default_factory=ModelConfig)
    query_model: Optional[ModelConfig] = None
    embedding: Optional[EmbeddingConfig] = None
    memorize_model: Optional[ModelConfig] = None  # Optional separate memory-build model
    judge_model: Optional[JudgeModelConfig] = None
    build_config: Dict[str, Any] = field(default_factory=dict)
    retrieval_config: Dict[str, Any] = field(default_factory=dict)
    agent_params: Dict[str, Any] = field(default_factory=dict)

    # Raw config (preserve all fields)
    raw_config: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MethodConfig":
        """Create config from dict."""
        from src.method_identity import normalize_method_config
        data = _expand_preset(normalize_method_config(data))
        if "model" in data and "query_model" in data:
            raise ValueError("Specify either model or query_model, not both")
        model_data = data.get("query_model", data.get("model", {}))
        model_config = parse_model_config(model_data, "query_model")

        embedding_config = None
        if "embedding" in data:
            emb_data = data["embedding"]
            configured_model = emb_data.get("model", "text-embedding-3-small")
            env_embedding_model = os.getenv("DEFAULT_EMBEDDING_MODEL")
            env_embedding_provider = os.getenv("EMBEDDING_PROVIDER", "").lower()
            raw_model_path = emb_data.get("model_path")
            if raw_model_path is None and configured_model.startswith(("models/", "./", "/")):
                raw_model_path = configured_model
            # Resolve relative model paths against PROJECT_ROOT
            if raw_model_path and not os.path.isabs(raw_model_path):
                raw_model_path = str(PROJECT_ROOT / raw_model_path)
            missing_local_model = bool(
                raw_model_path
                and emb_data.get("provider", "openai").lower() in ("local", "huggingface")
                and not Path(raw_model_path).exists()
            )
            use_env_embedding = bool(
                env_embedding_model
                and env_embedding_provider in ("local", "huggingface")
                and missing_local_model
            )
            embedding_config = EmbeddingConfig(
                provider=env_embedding_provider if use_env_embedding else emb_data.get("provider", "openai"),
                model=env_embedding_model if use_env_embedding else configured_model,
                # A missing local path falls back to the configured Hugging Face ID.
                model_path=None if use_env_embedding or missing_local_model else raw_model_path,
                dim=emb_data.get("dim"),
                api_key=emb_data.get("api_key"),
                base_url=emb_data.get("base_url"),
            )

        memorize_model_config = None
        if "memorize_model" in data:
            memorize_model_config = parse_model_config(
                data["memorize_model"], "memorize_model", name=model_config.name,
                temperature=0.7, max_tokens=1000,
            )
        judge_model_config = None
        if "judge_model" in data:
            judge_data = data["judge_model"]
            parsed_judge = parse_model_config(judge_data, "judge_model")
            include_reason = judge_data.get("include_reason", True)
            if not isinstance(include_reason, bool):
                raise ValueError("judge_model.include_reason must be a boolean")
            judge_model_config = JudgeModelConfig(
                **vars(parsed_judge),
                mcd_max_completion_tokens=judge_data.get("mcd_max_completion_tokens", 2000),
                client_max_completion_tokens=judge_data.get("client_max_completion_tokens", 10000),
                include_reason=include_reason,
            )

        # New configs separate snapshot/build semantics from query behavior.
        # Legacy agent_params remain accepted and are treated as one combined view.
        raw_build_config = data.get("build_config", {})
        raw_retrieval_config = data.get("retrieval_config", {})
        legacy_agent_params = data.get("agent_params", {})
        if not isinstance(raw_build_config, dict):
            raise ValueError("build_config must be a mapping")
        if not isinstance(raw_retrieval_config, dict):
            raise ValueError("retrieval_config must be a mapping")
        if not isinstance(legacy_agent_params, dict):
            raise ValueError("agent_params must be a mapping")

        if str(data.get("method_name", "")).lower() == "memfolio":
            misplaced_build = sorted(
                set(raw_build_config) & MEMFOLIO_RETRIEVAL_CONFIG_KEYS
            )
            misplaced_retrieval = sorted(
                set(raw_retrieval_config) & MEMFOLIO_BUILD_CONFIG_KEYS
            )
            duplicated = sorted(set(raw_build_config) & set(raw_retrieval_config))
            if misplaced_build or misplaced_retrieval or duplicated:
                problems = []
                if misplaced_build:
                    problems.append(
                        "retrieval settings in build_config: "
                        + ", ".join(misplaced_build)
                    )
                if misplaced_retrieval:
                    problems.append(
                        "build settings in retrieval_config: "
                        + ", ".join(misplaced_retrieval)
                    )
                if duplicated:
                    problems.append(
                        "settings declared in both sections: " + ", ".join(duplicated)
                    )
                raise ValueError("Invalid MemFolio configuration: " + "; ".join(problems))
            if legacy_agent_params and not (
                "build_config" in data or "retrieval_config" in data
            ):
                build_config = dict(legacy_agent_params)
                retrieval_config = {}
            else:
                build_config = {**legacy_agent_params, **raw_build_config}
                retrieval_config = dict(raw_retrieval_config)
        elif legacy_agent_params and not (
            "build_config" in data or "retrieval_config" in data
        ):
            build_config = dict(legacy_agent_params)
            retrieval_config = {}
        else:
            build_config = {**legacy_agent_params, **raw_build_config}
            retrieval_config = dict(raw_retrieval_config)
        if str(data.get("method_name", "")).lower() == "memfolio":
            retrieval_config.setdefault(
                "provenance_reconstruction_enabled",
                build_config.pop("provenance_reconstruction_enabled", True),
            )
            if not isinstance(retrieval_config["provenance_reconstruction_enabled"], bool):
                raise ValueError("provenance_reconstruction_enabled must be boolean")
            if build_config.get("update_prompt_projection", "full") not in {"full", "compact"}:
                raise ValueError("update_prompt_projection must be full or compact")
            if build_config.get("extraction_policy_mode", "atomic") not in {"atomic", "selective_state"}:
                raise ValueError("extraction_policy_mode must be atomic or selective_state")
            # Persist the explicit zero default in run_config snapshots so old
            # configurations have an auditable, backward-compatible meaning.
            retrieval_config.setdefault("turn_evidence_count", 0)
            allocation = retrieval_config.get("raw_evidence_budget_allocation_mode", "legacy_source_order")
            if allocation not in {"legacy_source_order", "anchor_first_round_robin"}:
                raise ValueError("raw_evidence_budget_allocation_mode is invalid")
            render_mode = retrieval_config.get("raw_evidence_render_mode", "legacy")
            if render_mode not in {"legacy", "provenance_dense"}:
                raise ValueError("raw_evidence_render_mode must be legacy or provenance_dense")
            gate_mode = retrieval_config.get("query_compiler_gate_mode", "score_shape_and_complexity")
            if gate_mode not in {"score_shape_and_complexity"}:
                raise ValueError("query_compiler_gate_mode is invalid")
            try:
                ratio = float(retrieval_config.get("query_compiler_gate_score_ratio", .90))
            except (TypeError, ValueError) as exc:
                raise ValueError("query_compiler_gate_score_ratio must be numeric") from exc
            if not 0 < ratio <= 1:
                raise ValueError("query_compiler_gate_score_ratio must be in (0, 1]")
            for key in (
                "raw_evidence_window_radius", "raw_evidence_token_budget",
                "raw_evidence_per_session_token_budget", "turn_bm25_min_quota",
                "turn_dense_min_quota", "query_compiler_min_results_per_role",
            ):
                if int(retrieval_config.get(key, 0)) < 0:
                    raise ValueError(f"{key} must be non-negative")
        merged_agent_params = {**build_config, **retrieval_config}

        # Resolve relative paths against PROJECT_ROOT in both config sections.
        _path_keys = {
            "embedding_model_path", "model_path",
            "working_dir", "q2q_project_path", "query_compiler_plan_cache_path",
        }
        def resolve_paths(params: Dict[str, Any]) -> Dict[str, Any]:
            resolved = {}
            for k, v in params.items():
                if (
                    k in _path_keys
                    and isinstance(v, str)
                    and v
                    and not os.path.isabs(v)
                ):
                    resolved[k] = str(PROJECT_ROOT / v)
                else:
                    resolved[k] = v
            return resolved

        build_config = resolve_paths(build_config)
        retrieval_config = resolve_paths(retrieval_config)
        merged_agent_params = {**build_config, **retrieval_config}

        return cls(
            method_name=data.get("method_name", "unknown"),
            method_type=data.get("method_type", "baseline"),
            description=data.get("description", ""),
            model=model_config,
            query_model=model_config,
            embedding=embedding_config,
            memorize_model=memorize_model_config,
            judge_model=judge_model_config,
            build_config=build_config,
            retrieval_config=retrieval_config,
            agent_params=merged_agent_params,
            raw_config=data,
        )

    def snapshot_build_config(self) -> Dict[str, Any]:
        """Return only method settings that affect a serialized memory snapshot."""
        if "build_config" in self.raw_config or self.build_config:
            result = dict(self.build_config)
        else:
            result = dict(self.agent_params)
        if self.method_name.lower() == "memfolio":
            result.pop("provenance_reconstruction_enabled", None)
            # Atomic/full are the behavior and request-payload defaults that
            # predate these opt-in experiment controls. Canonicalizing them
            # preserves existing baseline build and cache identities.
            if result.get("extraction_policy_mode", "atomic") == "atomic":
                result.pop("extraction_policy_mode", None)
            if result.get("update_prompt_projection", "full") == "full":
                result.pop("update_prompt_projection", None)
        return result

    def query_config(self) -> Dict[str, Any]:
        """Return only method settings that affect retrieval/query execution."""
        if self.method_name.lower() == "memfolio":
            return {"provenance_reconstruction_enabled": True, **self.retrieval_config}
        if self.retrieval_config:
            return dict(self.retrieval_config)
        return {}


@dataclass
class QueryTypeConfig:
    """Query type configuration."""
    name: str
    abbr: str = ""
    metric: str = "exact_match"
    description: str = ""


@dataclass
class DatasetConfig:
    """Dataset configuration."""
    dataset_name: str
    description: str = ""
    language: str = "zh"

    # Data paths
    data_root_dir: str = ""
    data_files: Dict[str, Any] = field(default_factory=dict)

    # Evaluation config
    evaluation_mode: str = "independent"
    persona_ids: Optional[List[int]] = None
    max_personas: Optional[int] = None
    max_sessions_per_persona: Optional[int] = None
    evaluation_interval: int = 10
    inject_noise: bool = True
    prompt_protocol: str = "type_aware"
    answer_grounding_mode: str = "standard"

    # Query types
    query_types: List[QueryTypeConfig] = field(default_factory=list)

    # Output config
    save_intermediate: bool = True
    save_retrieved_context: bool = True

    # Raw config
    raw_config: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.prompt_protocol = resolve_prompt_protocol(self.prompt_protocol)
        if self.answer_grounding_mode not in {"standard", "evidence_reconcile"}:
            raise ValueError(
                "evaluation.answer_grounding_mode must be standard or evidence_reconcile"
            )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetConfig":
        """Create config from dict."""
        data_cfg = data.get("data", {})
        eval_cfg = data.get("evaluation", {})
        output_cfg = data.get("output", {})
        if "evidence_budget_tokens" in eval_cfg:
            cap = eval_cfg["evidence_budget_tokens"]
            if data.get("dataset_name") != "medmemorybench" or type(cap) is not int or cap < 1:
                raise ValueError("evaluation.evidence_budget_tokens requires a positive integer for MedMemoryBench")

        query_types = []
        for qt in data.get("query_types", []):
            query_types.append(QueryTypeConfig(
                name=qt.get("name", ""),
                abbr=qt.get("abbr", ""),
                metric=qt.get("metric", "exact_match"),
                description=qt.get("description", ""),
            ))

        return cls(
            dataset_name=data.get("dataset_name", "unknown"),
            description=data.get("description", ""),
            language=data.get("language", "zh"),
            data_root_dir=data_cfg.get("root_dir", ""),
            data_files=data_cfg,
            evaluation_mode=eval_cfg.get("mode", "independent"),
            persona_ids=eval_cfg.get("persona_ids"),
            max_personas=eval_cfg.get("max_personas"),
            max_sessions_per_persona=eval_cfg.get("max_sessions_per_persona"),
            evaluation_interval=eval_cfg.get("evaluation_interval", 10),
            inject_noise=eval_cfg.get("inject_noise", True),
            prompt_protocol=resolve_prompt_protocol(
                eval_cfg.get("prompt_protocol", "type_aware")
            ),
            answer_grounding_mode=eval_cfg.get("answer_grounding_mode", "standard"),
            query_types=query_types,
            save_intermediate=output_cfg.get("save_intermediate", True),
            save_retrieved_context=output_cfg.get("save_retrieved_context", True),
            raw_config=data,
        )


def method_config_from_snapshot(snapshot: Dict[str, Any]) -> MethodConfig:
    """Reconstruct a method config from a run_config.json snapshot."""
    if not isinstance(snapshot, dict):
        raise ValueError("Stored method configuration must be a JSON object")

    raw_config = snapshot.get("raw_config")
    if not isinstance(raw_config, dict):
        raise ValueError(
            "Stored method configuration is missing raw_config; "
            "this run cannot be queried without its original configuration"
        )

    from src.method_identity import normalize_method_config
    config = MethodConfig.from_dict(raw_config)
    # Preserve resolved paths and effective values captured at run startup.
    if isinstance(snapshot.get("build_config"), dict):
        config.build_config = normalize_method_config({"method_name": config.method_name, "build_config": snapshot["build_config"]})["build_config"]
    if isinstance(snapshot.get("retrieval_config"), dict):
        config.retrieval_config = dict(snapshot["retrieval_config"])
    if isinstance(snapshot.get("agent_params"), dict):
        config.agent_params = normalize_method_config({"method_name": config.method_name, "agent_params": snapshot["agent_params"]})["agent_params"]
    else:
        config.agent_params = {**config.build_config, **config.retrieval_config}
    if config.method_name.lower() == "memfolio":
        legacy_mode = config.build_config.pop("provenance_reconstruction_enabled", True)
        mode = config.retrieval_config.setdefault(
            "provenance_reconstruction_enabled",
            config.agent_params.get("provenance_reconstruction_enabled", legacy_mode),
        )
        if not isinstance(mode, bool):
            raise ValueError("provenance_reconstruction_enabled must be boolean")
        config.agent_params["provenance_reconstruction_enabled"] = mode
    return config


def dataset_config_from_snapshot(snapshot: Dict[str, Any]) -> DatasetConfig:
    """Reconstruct an effective dataset config from a run_config.json snapshot."""
    if not isinstance(snapshot, dict):
        raise ValueError("Stored dataset configuration must be a JSON object")

    raw_config = snapshot.get("raw_config")
    if not isinstance(raw_config, dict):
        raise ValueError(
            "Stored dataset configuration is missing raw_config; "
            "this run cannot be queried without its original configuration"
        )

    config = DatasetConfig.from_dict(raw_config)
    for field_name in (
        "dataset_name",
        "description",
        "language",
        "data_root_dir",
        "data_files",
        "evaluation_mode",
        "persona_ids",
        "max_personas",
        "max_sessions_per_persona",
        "evaluation_interval",
        "inject_noise",
        "prompt_protocol",
        "answer_grounding_mode",
        "save_intermediate",
        "save_retrieved_context",
    ):
        if field_name in snapshot:
            value = snapshot[field_name]
            if field_name == "prompt_protocol":
                value = resolve_prompt_protocol(value)
            setattr(config, field_name, value)

    stored_query_types = snapshot.get("query_types")
    if isinstance(stored_query_types, list):
        config.query_types = [
            QueryTypeConfig(
                name=item.get("name", ""),
                abbr=item.get("abbr", ""),
                metric=item.get("metric", "exact_match"),
                description=item.get("description", ""),
            )
            for item in stored_query_types
            if isinstance(item, dict)
        ]
    return config


class ConfigLoader:
    """Configuration loader."""

    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = project_root or PROJECT_ROOT
        self.configs_dir = self.project_root / "configs"
        self.method_config_dir = self.configs_dir / "method_config"
        self.dataset_config_dir = self.configs_dir / "dataset_config"

        # Cache
        self._api_config: Optional[APIConfig] = None
        self._method_configs: Dict[str, MethodConfig] = {}
        self._dataset_configs: Dict[str, DatasetConfig] = {}

    @property
    def api_config(self) -> APIConfig:
        """Get API config (lazy load)."""
        if self._api_config is None:
            self._api_config = load_env_config(self.project_root / ".env")
        return self._api_config

    @staticmethod
    def config_path(directory: Path, name: str) -> Path:
        requested = Path(name)
        if requested.is_file():
            return requested.resolve()
        if requested.suffix in {".yaml", ".yml"}:
            return directory / requested
        return directory / f"{name}.yaml"

    def load_method_config(self, config_name: str) -> MethodConfig:
        """Load method config."""
        if config_name in self._method_configs:
            return self._method_configs[config_name]

        from src.method_identity import normalize_config_name
        config_name = normalize_config_name(config_name)
        config_path = self.config_path(self.method_config_dir, config_name)
        if not config_path.exists():
            raise FileNotFoundError(f"Method config file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        config = MethodConfig.from_dict(data)
        _validate_profile_keys(config.raw_config)
        self._method_configs[config_name] = config
        return config

    def load_dataset_config(self, dataset_name: str) -> DatasetConfig:
        """Load dataset config."""
        if dataset_name in self._dataset_configs:
            return self._dataset_configs[dataset_name]

        config_path = self.config_path(self.dataset_config_dir, dataset_name)
        if not config_path.exists():
            raise FileNotFoundError(f"Dataset config file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        config = DatasetConfig.from_dict(data)
        self._dataset_configs[dataset_name] = config
        return config

    def list_method_configs(self) -> List[str]:
        """List all available method configs."""
        if not self.method_config_dir.exists():
            return []
        return [f.stem for f in self.method_config_dir.glob("*.yaml")]

    def list_dataset_configs(self) -> List[str]:
        """List all available dataset configs."""
        if not self.dataset_config_dir.exists():
            return []
        return [f.stem for f in self.dataset_config_dir.glob("*.yaml")]

_config_loader: Optional[ConfigLoader] = None


def get_config_loader() -> ConfigLoader:
    """Get global config loader."""
    global _config_loader
    if _config_loader is None:
        _config_loader = ConfigLoader()
    return _config_loader


def get_api_config() -> APIConfig:
    """Get API config."""
    return get_config_loader().api_config


if __name__ == "__main__":
    loader = ConfigLoader()

    print("=== API Config ===")
    api_cfg = loader.api_config
    print(f"  OpenAI Key: {'configured' if api_cfg.openai_api_key else 'not set'}")
    print(f"  Azure: {'configured' if api_cfg.use_azure else 'not set'}")

    print("\n=== Available Method Configs ===")
    for name in loader.list_method_configs():
        print(f"  - {name}")

    print("\n=== Available Dataset Configs ===")
    for name in loader.list_dataset_configs():
        print(f"  - {name}")
