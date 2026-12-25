"""Persistent query-child cache for embedding-reindexed memory states."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

from benchmarks.snapshot_artifacts import (
    cleanup_memory_state_embedding_artifacts,
    fsync_directory,
    load_memory_state_embedding_artifacts,
    publish_memory_state_embedding_artifacts,
)
from utils.json_artifacts import dump_json_artifact


REINDEX_CACHE_FORMAT = "medmemorybench.reindexed_memory_state"
REINDEX_CACHE_VERSION = 1


def reindex_cache_path(
    output_dir: Path,
    source_snapshot: Path,
    target_compatibility_hash: str,
) -> Path:
    """Return a stable cache path scoped to source and target embedding state."""
    identity = (
        f"{source_snapshot.resolve()}\0{target_compatibility_hash}"
    ).encode("utf-8")
    digest = hashlib.sha256(identity).hexdigest()[:24]
    return Path(output_dir) / "reindexed_memory" / f"{source_snapshot.stem}.{digest}.json"


def _integrity_hash(payload: Dict[str, Any]) -> str:
    value = dict(payload)
    value.pop("integrity_hash", None)
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_reindexed_memory_cache(
    cache_path: Path,
    *,
    source_snapshot: Path,
    source_integrity_hash: str,
    target_compatibility_hash: str,
    method_name: str,
    context_id: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Validate and load one derived state and all of its embedding sidecars."""
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read reindexed embedding cache: {cache_path}") from exc
    if (
        payload.get("format") != REINDEX_CACHE_FORMAT
        or payload.get("version") != REINDEX_CACHE_VERSION
        or payload.get("source_snapshot") != str(source_snapshot.resolve())
        or payload.get("source_integrity_hash") != source_integrity_hash
        or payload.get("target_compatibility_hash") != target_compatibility_hash
        or payload.get("method_name") != method_name
        or str(payload.get("context_id")) != str(context_id)
        or payload.get("integrity_hash") != _integrity_hash(payload)
    ):
        raise ValueError(f"Reindexed embedding cache is incompatible or corrupt: {cache_path}")
    state = payload.get("memory_state")
    details = payload.get("reindex_details")
    if not isinstance(state, dict) or not isinstance(details, dict):
        raise ValueError(f"Reindexed embedding cache is invalid: {cache_path}")
    load_memory_state_embedding_artifacts(state, cache_path)
    return state, {**details, "cache_hit": True, "cache_path": str(cache_path)}


def publish_reindexed_memory_cache(
    cache_path: Path,
    state: Dict[str, Any],
    details: Dict[str, Any],
    *,
    source_snapshot: Path,
    source_integrity_hash: str,
    target_compatibility_hash: str,
    method_name: str,
    context_id: Any,
) -> Dict[str, Any]:
    """Atomically publish a derived state beside content-addressed sidecars."""
    persisted_state = copy.deepcopy(state)
    publish_memory_state_embedding_artifacts(persisted_state, cache_path)
    persisted_details = {
        **copy.deepcopy(details),
        "cache_hit": False,
        "cache_path": str(cache_path),
    }
    payload = {
        "format": REINDEX_CACHE_FORMAT,
        "version": REINDEX_CACHE_VERSION,
        "created_at": datetime.now().isoformat(),
        "source_snapshot": str(source_snapshot.resolve()),
        "source_integrity_hash": source_integrity_hash,
        "target_compatibility_hash": target_compatibility_hash,
        "method_name": method_name,
        "context_id": context_id,
        "reindex_details": persisted_details,
        "memory_state": persisted_state,
    }
    payload["integrity_hash"] = _integrity_hash(payload)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(f".{cache_path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        dump_json_artifact(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, cache_path)
    fsync_directory(cache_path.parent)
    cleanup_memory_state_embedding_artifacts(persisted_state, cache_path)
    return persisted_details
