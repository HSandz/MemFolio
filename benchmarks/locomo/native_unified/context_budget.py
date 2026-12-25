"""Resolve the Native-Unified LoCoMo evidence budget for one method config."""

DEFAULT_CONTEXT_BUDGET_TOKENS = 8192


def resolve_context_budget(method_config) -> int:
    """Use a per-method override or the 8,192-token default."""
    method_raw = getattr(method_config, "raw_config", {}) or {}
    native_unified = method_raw.get("native_unified", {})
    if native_unified is None:
        native_unified = {}
    if not isinstance(native_unified, dict):
        raise ValueError("native_unified method config must be a mapping")
    value = native_unified.get("context_budget_tokens", DEFAULT_CONTEXT_BUDGET_TOKENS)
    if isinstance(value, bool):
        raise ValueError("context_budget_tokens must be a positive integer")
    try:
        budget = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("context_budget_tokens must be a positive integer") from exc
    if budget <= 0 or str(value).strip() != str(budget):
        raise ValueError("context_budget_tokens must be a positive integer")
    return budget
