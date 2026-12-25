"""Keep mocked LLM calls independent of experiment caches and test order."""

import pytest


@pytest.fixture(autouse=True)
def isolate_llm_cache(monkeypatch, tmp_path):
    """Cache tests can override these defaults within their own temporary path."""
    monkeypatch.setenv("LLM_LOCAL_CACHE_MODE", "off")
    monkeypatch.setenv("LLM_LOCAL_CACHE_PATH", str(tmp_path / "llm_response_cache.sqlite"))
    monkeypatch.setenv("LLM_LOCAL_CACHE_NAMESPACE", "pytest")
