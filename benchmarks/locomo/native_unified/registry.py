"""Register MemFolio for LoCoMo shared-reader evaluation."""
from typing import Any, Dict
from src.method_identity import normalize_method_name
from .backends import MemFolioRetrievalBackend

BACKEND_STATUS = {"memfolio": {"implementation_fidelity": "repo_native", "locomo_status": "native_port"}}


def record_time_normalization(method_config: Any) -> bool:
    native = (getattr(method_config, "raw_config", {}) or {}).get("native_unified") or {}
    value = native.get("record_time_normalization_enabled", True)
    if not isinstance(value, bool):
        raise ValueError("record_time_normalization_enabled must be a boolean")
    return value


def backend_capability(method_config: Any) -> Dict[str, Any]:
    key = normalize_method_name(method_config.method_name)
    if key not in BACKEND_STATUS:
        raise ValueError(f"Unknown or removed method {key!r}; only memfolio is supported")
    native = (getattr(method_config, "raw_config", {}) or {}).get("native_unified") or {}
    if native.get("budgeting_tokenizer") not in (None, "cl100k_base"):
        raise ValueError("Unsupported LoCoMo budgeting_tokenizer")
    record_time_normalization(method_config)
    status = dict(BACKEND_STATUS[key])
    retrieval = getattr(method_config, "retrieval_config", {}) or {}
    build = getattr(method_config, "build_config", {}) or {}
    planner = retrieval.get("planner_mode", build.get("planner_mode", "off"))
    status.update(method=key, profile=build.get("native_unified_profile", "generic"),
                  profile_fidelity="generic_native_port", snapshot_support=True,
                  locomo_protocol_fidelity=status["locomo_status"], native_unified_support="supported")
    if planner == "iterative":
        status.update(native_unified_support="unsupported_retrieval_boundary",
                      known_limitation="iterative planner cannot yet stop before answer generation")
    return status


def create_backend(method_name: str, method_config: Any, agent_manager=None):
    key = normalize_method_name(method_name)
    if key != "memfolio":
        raise ValueError(f"Unknown or removed method {method_name!r}; only memfolio is supported")
    if agent_manager is None:
        raise ValueError("MemFolio Native-Unified backend needs its configured adapter")
    params = {**(getattr(method_config, "build_config", {}) or {}),
              **(getattr(method_config, "retrieval_config", {}) or {})}
    params.pop("native_unified_profile", None)
    return MemFolioRetrievalBackend(
        agent_manager.agent, BACKEND_STATUS[key],
        normalize_time=record_time_normalization(method_config), **params,
    )
