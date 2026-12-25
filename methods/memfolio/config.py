"""Immutable views of MemFolio build and retrieval settings."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class MemFolioBuildConfig:
    values: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "MemFolioBuildConfig":
        if values.get("update_prompt_projection", "full") not in {"full", "compact"}:
            raise ValueError("update_prompt_projection must be full or compact")
        if values.get("extraction_policy_mode", "atomic") not in {
            "atomic", "selective_state",
        }:
            raise ValueError("extraction_policy_mode must be atomic or selective_state")
        return cls(MappingProxyType(dict(values)))


@dataclass(frozen=True)
class MemFolioRetrievalConfig:
    values: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "MemFolioRetrievalConfig":
        return cls(MappingProxyType(dict(values)))
