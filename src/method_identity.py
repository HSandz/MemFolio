"""Explicit branding aliases; never apply these helpers to evidence or answers."""
from copy import deepcopy


def normalize_method_name(value: str) -> str:
    name = str(value).lower()
    return "memfolio" if name in {"event_state", "memfolio"} else name


def normalize_config_name(value: str) -> str:
    return "memfolio" + value[len("event_state"):] if value.startswith("event_state_") else value


def normalize_method_config(data: dict) -> dict:
    result = deepcopy(data)
    if normalize_method_name(result.get("method_name", "")) == "memfolio":
        result["method_name"] = "memfolio"
        for section in ("build_config", "retrieval_config", "agent_params"):
            params = result.get(section)
            if not isinstance(params, dict):
                continue
            for old, new in (("event_state_semantic_version", "memfolio_semantic_version"),
                             ("event_state_workers", "memfolio_workers")):
                if old in params:
                    if new in params and params[new] != params[old]:
                        raise ValueError(f"Conflicting legacy and MemFolio values for {new}")
                    params[new] = params.pop(old)
    return result


def fingerprint_config(value):
    """Preserve historical configuration fingerprints for compatible snapshots.

    Call only on configuration/identity projections, never serialized memories.
    This retains all algorithm, semantic-version, source and model invariants.
    """
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in {"method", "method_name", "adapter"} and item == "memfolio":
                item = "event_state"
            legacy_key = {"memfolio_semantic_version": "event_state_semantic_version",
                          "memfolio_workers": "event_state_workers"}.get(key, key)
            result[legacy_key] = fingerprint_config(item)
        return result
    if isinstance(value, (list, tuple)):
        return [fingerprint_config(item) for item in value]
    return value
