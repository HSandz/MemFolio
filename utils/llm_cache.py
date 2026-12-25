"""Local exact replay of successful OpenAI-compatible chat responses."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeAlias
from urllib.parse import urlsplit, urlunsplit


CACHE_SCHEMA_VERSION = 1
LOCAL_CACHE_MODES = frozenset({"off", "read_write", "read_only", "refresh"})
BAD_LOCAL_CACHE_FINISH_REASONS = frozenset({
    "length", "max_tokens", "content_filter", "safety", "error",
    "cancelled", "canceled", "incomplete", "failed", "failure", "aborted",
})


def _response_finish_reason(value: Any) -> str | None:
    """Read the first OpenAI-compatible choice finish reason from raw data."""
    if isinstance(value, dict):
        choices = value.get("choices")
    else:
        choices = getattr(value, "choices", None)
    if not isinstance(choices, (list, tuple)) or not choices:
        return None
    choice = choices[0]
    reason = choice.get("finish_reason") if isinstance(choice, dict) else getattr(choice, "finish_reason", None)
    return reason if isinstance(reason, str) and reason.strip() else None


def local_cache_finish_reason(
    normalized: Any,
    *,
    raw_response: Any = None,
    metadata: Any = None,
) -> str | None:
    """Return the known finish reason using normalized/metadata/raw precedence."""
    reason = normalized.get("finish_reason") if isinstance(normalized, dict) else None
    if not isinstance(reason, str) or not reason.strip():
        reason = metadata.get("finish_reason") if isinstance(metadata, dict) else None
    if not isinstance(reason, str) or not reason.strip():
        reason = _response_finish_reason(raw_response)
    return reason.strip().casefold() if isinstance(reason, str) and reason.strip() else None


def local_cache_response_is_usable(
    normalized: Any,
    *,
    raw_response: Any = None,
    metadata: Any = None,
) -> bool:
    """Reject objectively incomplete/empty records while allowing unknown legacy reasons."""
    if not isinstance(normalized, dict):
        return False
    content = normalized.get("content")
    if not isinstance(content, str) or not content.strip():
        return False

    reason = local_cache_finish_reason(
        normalized, raw_response=raw_response, metadata=metadata,
    )
    return reason not in BAD_LOCAL_CACHE_FINISH_REASONS
LocalCachePreference: TypeAlias = bool | str | None
_TRANSPORT_FIELDS = {"prompt_cache_key", "timeout", "request_timeout"}
_SECRET_FIELDS = {"api_key", "authorization", "cookie", "set-cookie", "x-api-key", "proxy-authorization"}


def validate_local_cache_preference(value: Any, field: str = "local_cache") -> LocalCachePreference:
    """Validate a per-model local cache preference, including legacy booleans."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str) and value in LOCAL_CACHE_MODES:
        return value
    allowed = ", ".join(sorted(LOCAL_CACHE_MODES))
    raise ValueError(
        f"{field} must be null, a legacy boolean, or one of: {allowed}"
    )


def resolve_local_cache_mode(preference: LocalCachePreference, env_mode: str | None = None) -> str:
    """Resolve a model preference over the shared environment mode."""
    validate_local_cache_preference(preference)
    if isinstance(preference, str):
        return preference
    mode = os.environ.get("LLM_LOCAL_CACHE_MODE", "off") if env_mode is None else env_mode
    mode = str(mode).lower()
    if mode not in LOCAL_CACHE_MODES:
        raise ValueError(f"Invalid LLM_LOCAL_CACHE_MODE: {mode!r}")
    if preference is False:
        return "off"
    if preference is True and mode == "off":
        return "read_write"
    return mode


def canonical_json(value: Any) -> str:
    """Serialize only deterministic JSON values, preserving strings and list order."""
    def check(item: Any) -> None:
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float) and math.isfinite(item):
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                check(child)
            return
        if isinstance(item, dict) and all(isinstance(key, str) for key in item):
            for child in item.values():
                check(child)
            return
        raise TypeError(f"non-JSON request value: {type(item).__name__}")

    check(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def endpoint_identity(base_url: str) -> str:
    """Identify the route without retaining URL credentials or path secrets."""
    parsed = urlsplit(str(base_url))
    host = (parsed.hostname or "").lower()
    port = f":{parsed.port}" if parsed.port else ""
    path_hash = hashlib.sha256(parsed.path.rstrip("/").encode("utf-8")).hexdigest()[:16]
    return urlunsplit((parsed.scheme.lower(), host + port, f"/{path_hash}", "", ""))


def _has_secret_field(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            (isinstance(key, str) and key.lower() in _SECRET_FIELDS) or _has_secret_field(child)
            for key, child in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_has_secret_field(child) for child in value)
    return False


def semantic_request(namespace: str, provider: str, endpoint: str, params: dict[str, Any]) -> tuple[str, str]:
    """Return the digest and canonical request, excluding transport hints."""
    effective = {key: value for key, value in params.items() if key not in _TRANSPORT_FIELDS}
    if set(effective) & {"cache_schema_version", "namespace", "provider", "endpoint_identity"}:
        raise ValueError("request uses a reserved cache identity field")
    if _has_secret_field(effective):
        raise ValueError("request contains a credential-like field")
    request = {
        **effective,
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "namespace": namespace,
        "provider": provider,
        "endpoint_identity": endpoint,
    }
    serialized = canonical_json(request)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest(), serialized


def serialize_provider_response(response: Any) -> Any:
    """Use supported SDK serialization, never object internals or repr()."""
    if hasattr(response, "model_dump"):
        try:
            response = response.model_dump(mode="json")
        except TypeError:
            response = response.model_dump()
    elif hasattr(response, "to_dict"):
        response = response.to_dict()
    canonical_json(response)
    if _has_secret_field(response):
        raise ValueError("provider response contains a credential-like field")
    return response


class LLMResponseCache:
    """A connection per operation avoids cross-thread SQLite connection sharing."""

    def __init__(self, mode: str, path: Path, namespace: str):
        if mode not in LOCAL_CACHE_MODES:
            raise ValueError(f"Invalid LLM_LOCAL_CACHE_MODE: {mode!r}")
        self.mode = mode
        self.path = Path(path)
        self.namespace = namespace

    @classmethod
    def from_environment(cls, preference: LocalCachePreference = None) -> "LLMResponseCache":
        return cls(
            resolve_local_cache_mode(preference),
            Path(os.environ.get("LLM_LOCAL_CACHE_PATH", ".cache/llm_response_cache.sqlite")),
            os.environ.get("LLM_LOCAL_CACHE_NAMESPACE", "default"),
        )

    def _connect(self, *, create: bool) -> sqlite3.Connection | None:
        if not create and not self.path.is_file():
            return None
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if create:
            connection = sqlite3.connect(self.path, timeout=10)
        else:
            connection = sqlite3.connect(
                f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=10,
            )
        try:
            connection.execute("PRAGMA busy_timeout=10000")
            if create:
                # Switching journal modes can return SQLITE_BUSY immediately,
                # even with busy_timeout, when another connection is active.
                deadline = time.monotonic() + 10
                while True:
                    try:
                        connection.execute("PRAGMA journal_mode=WAL")
                        break
                    except sqlite3.OperationalError as exc:
                        code = getattr(exc, "sqlite_errorcode", None)
                        if code not in {5, 6} and not (code is None and str(exc).lower() in {"database is locked", "database table is locked"}):
                            raise
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise
                        time.sleep(min(0.05, remaining))
                try:
                    os.chmod(self.path, 0o600)
                except OSError:
                    pass
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS llm_response_cache (
                        cache_key TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        model TEXT NOT NULL,
                        endpoint_identity TEXT NOT NULL,
                        request_json TEXT NOT NULL,
                        response_json TEXT NOT NULL,
                        normalized_response_json TEXT NOT NULL,
                        metadata_json TEXT NOT NULL
                    )
                """)
            return connection
        except Exception:
            connection.close()
            raise

    def lookup(self, key: str) -> dict[str, Any] | None:
        if self.mode in {"off", "refresh"}:
            return None
        connection = self._connect(create=False)
        if connection is None:
            return None
        try:
            row = connection.execute(
                "SELECT normalized_response_json, response_json, metadata_json "
                "FROM llm_response_cache WHERE cache_key = ? AND namespace = ?",
                (key, self.namespace),
            ).fetchone()
            if row is None:
                return None
            return {"normalized": json.loads(row[0]), "raw": json.loads(row[1]), "metadata": json.loads(row[2])}
        finally:
            connection.close()

    def save(
        self, key: str, request_json: str, provider: str, model: str,
        endpoint: str, raw_response: Any, normalized: dict[str, Any], metadata: dict[str, Any],
    ) -> None:
        if self.mode not in {"read_write", "refresh"}:
            return
        if not local_cache_response_is_usable(
            normalized, raw_response=raw_response, metadata=metadata,
        ):
            return
        raw_json = canonical_json(serialize_provider_response(raw_response))
        normalized_json = canonical_json(normalized)
        metadata_json = canonical_json(metadata)
        connection = self._connect(create=True)
        assert connection is not None
        try:
            with connection:
                connection.execute("""
                    INSERT OR REPLACE INTO llm_response_cache
                    (cache_key, namespace, created_at, provider, model, endpoint_identity,
                     request_json, response_json, normalized_response_json, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    key, self.namespace, datetime.now(timezone.utc).isoformat(), provider,
                    model, endpoint, request_json, raw_json, normalized_json, metadata_json,
                ))
        finally:
            connection.close()
