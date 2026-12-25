"""Centralized credential classification, sanitization, and defensive validation."""

from __future__ import annotations

import re
from dataclasses import is_dataclass, asdict
from typing import Any, Dict, List, Set, Union


# Substrings that unequivocally mark credential-bearing keys
EXACT_CREDENTIAL_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "api_keys",
    "client_secret",
    "private_key",
    "secret_key",
    "access_key",
    "auth_token",
    "access_token",
    "refresh_token",
    "bearer_token",
    "id_token",
    "oauth_token",
    "session_token",
    "secret_token",
    "proxy_authorization",
    "auth_header",
    "passwd",
)

# Markers for algorithmic / token count keys that are never credentials
BENIGN_TOKEN_MARKERS: tuple[str, ...] = (
    "count",
    "limit",
    "budget",
    "max",
    "min",
    "prompt",
    "completion",
    "context",
    "total",
    "input",
    "output",
    "rendered",
    "size",
    "reserve",
    "capacity",
    "usage",
    "cost",
    "tokenizer",
    "tokenize",
    "chunk",
    "top_k",
    "keyword",
)

SAFE_CREDENTIAL_STRING_VALUES: Set[str] = {
    "",
    "<redacted>",
    "[redacted]",
    "redacted",
    "none",
    "null",
}


def is_credential_key(key: Any) -> bool:
    """Return True if key represents a secret or credential field name.

    Accurately classifies credential markers while preserving legitimate
    algorithmic parameters like top_k, keyword_rewrite, max_tokens, etc.
    """
    if not isinstance(key, str):
        key = str(key)

    norm = key.strip().lower().replace("-", "_")

    # Fast check for explicit credential substrings
    for sub in EXACT_CREDENTIAL_KEY_SUBSTRINGS:
        if sub in norm:
            return True

    # Check for authorization / bearer
    if norm == "authorization" or norm.endswith("_authorization") or norm.startswith("authorization_"):
        return True
    if norm == "bearer" or norm.startswith("bearer_") or norm.endswith("_bearer") or "_bearer_" in norm:
        return True

    # Check for password
    if norm == "password" or norm.endswith("_password") or norm.startswith("password_") or "_password_" in norm:
        return True

    # Check for credential / credentials
    if norm in ("credential", "credentials") or norm.endswith(("_credential", "_credentials")) or norm.startswith(("credential_", "credentials_")):
        return True

    # Check for secret
    if norm == "secret" or norm.endswith("_secret") or norm.startswith("secret_") or "_secret_" in norm:
        # Guard against benign names like secret_santa if any, but in ML configs secret usually means secret
        return True

    # Check for auth / authentication
    if norm in ("auth", "authentication") or norm.endswith(("_auth", "_authentication")) or norm.startswith(("auth_", "authentication_")):
        return True

    # Check for token / tokens
    if "token" in norm:
        # TokenUsage emits these counters in saved manifests. Match exact
        # fields, so credential names containing them stay secret.
        if norm in {"thinking_tokens", "provider_cache_write_tokens"}:
            return False
        # If it has token-count / budget / algorithmic markers, it's NOT a credential
        if any(marker in norm for marker in BENIGN_TOKEN_MARKERS):
            return False
        if norm in ("token", "tokens"):
            return True
        if norm.endswith(("_token", "_tokens")) or norm.startswith(("token_", "tokens_")):
            if any(marker in norm for marker in ("auth", "secret", "bearer", "access", "cred", "api", "oauth", "session", "jwt")):
                return True
            # Bare session_token or token is credential
            return True

    return False


def is_safe_credential_value(val: Any) -> bool:
    """Return True if a credential field contains a safe placeholder or empty value."""
    if val is None:
        return True
    if isinstance(val, str):
        cleaned = val.strip().lower()
        if cleaned in SAFE_CREDENTIAL_STRING_VALUES:
            return True
        if cleaned.startswith("bearer "):
            token = cleaned[7:].strip()
            return token in SAFE_CREDENTIAL_STRING_VALUES
    if isinstance(val, (dict, list, tuple, set)) and len(val) == 0:
        return True
    return False


def is_sensitive_header_value(val: Any) -> bool:
    """Check if an arbitrary string contains an unsafe Bearer token."""
    if not isinstance(val, str):
        return False
    norm = val.strip()
    if norm.lower().startswith("bearer "):
        token = norm[7:].strip()
        if token and token.lower() not in SAFE_CREDENTIAL_STRING_VALUES:
            return True
    return False


def sanitize_behavior_config(value: Any, *, drop_keys: bool = True) -> Any:
    """Recursively sanitize configs, parameters, and metadata.

    When drop_keys is True (preferred publication behavior), credential-bearing
    keys are omitted entirely. When drop_keys is False (legacy redaction),
    values are replaced with '<redacted>'.
    """
    if is_dataclass(value):
        value = asdict(value)
    elif hasattr(value, "__dict__") and not isinstance(value, type):
        value = vars(value)

    if isinstance(value, dict):
        sanitized: Dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if is_credential_key(key_str):
                if drop_keys:
                    continue
                else:
                    sanitized[key_str] = "<redacted>" if item else item
                    continue

            # If the item is a string header value with a secret bearer token
            if isinstance(item, str) and is_sensitive_header_value(item):
                if drop_keys:
                    continue
                else:
                    sanitized[key_str] = "Bearer <redacted>"
                    continue

            sanitized[key_str] = sanitize_behavior_config(item, drop_keys=drop_keys)
        return sanitized

    if isinstance(value, (list, tuple)):
        sanitized_list = []
        for item in value:
            if isinstance(item, str) and is_sensitive_header_value(item):
                if not drop_keys:
                    sanitized_list.append("Bearer <redacted>")
                continue
            sanitized_list.append(sanitize_behavior_config(item, drop_keys=drop_keys))
        return type(value)(sanitized_list) if isinstance(value, tuple) else sanitized_list

    return value


def check_no_credential_fields(data: Any, path: str = "") -> None:
    """Recursively check that no unsafe credential or secret values exist in publication data.

    Allows safe redaction (<redacted>, null, empty) for compatibility, but fails
    closed on real secret values. Never prints the secret value in exception messages.
    """
    if isinstance(data, dict):
        for key, value in data.items():
            key_str = str(key)
            field_path = f"{path}.{key_str}" if path else key_str
            if is_credential_key(key_str):
                if not is_safe_credential_value(value):
                    raise ValueError(f"Unsafe credential-bearing field detected at: {field_path}")
            elif isinstance(value, str) and is_sensitive_header_value(value):
                raise ValueError(f"Unsafe credential-bearing field detected at: {field_path}")
            check_no_credential_fields(value, field_path)
    elif isinstance(data, (list, tuple)):
        for idx, item in enumerate(data):
            field_path = f"{path}[{idx}]"
            if isinstance(item, str) and is_sensitive_header_value(item):
                raise ValueError(f"Unsafe credential-bearing field detected at: {field_path}")
            check_no_credential_fields(item, field_path)
