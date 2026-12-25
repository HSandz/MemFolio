"""Usage telemetry must survive the shared credential checks and sanitizer."""

import pytest

from utils.credentials import (
    check_no_credential_fields,
    is_credential_key,
    sanitize_behavior_config,
)
from utils.llm_client import TokenUsage


@pytest.mark.parametrize("count", [0, 17])
def test_usage_counters_are_preserved_and_validate(count):
    payload = {"snapshots": [{"memorize_usage_delta": TokenUsage(
        thinking_tokens=count, provider_cache_write_tokens=count,
    ).to_dict()}]}
    assert not is_credential_key("thinking_tokens")
    assert not is_credential_key("provider_cache_write_tokens")
    assert sanitize_behavior_config(payload) == payload
    assert sanitize_behavior_config(payload, drop_keys=False) == payload
    check_no_credential_fields(payload, "manifest")


@pytest.mark.parametrize("key", ["api_key", "access_token", "session_token", "token", "tokens",
                                 "auth_thinking_tokens", "thinking_tokens_secret",
                                 "provider_cache_write_tokens_api_key"])
def test_real_credentials_still_rejected_and_redacted(key):
    assert is_credential_key(key)
    payload = {key: "test-secret"}
    with pytest.raises(ValueError, match="Unsafe credential-bearing field"):
        check_no_credential_fields(payload)
    assert sanitize_behavior_config(payload) == {}
    assert sanitize_behavior_config(payload, drop_keys=False) == {key: "<redacted>"}
