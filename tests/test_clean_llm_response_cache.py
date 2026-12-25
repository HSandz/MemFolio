"""Safety checks for the local response-cache maintenance utility."""

import json
import sqlite3

import pytest

from scripts.clean_llm_response_cache import apply_cleanup, scan_cache


def _make_cache(path, rows):
    with sqlite3.connect(path) as connection:
        connection.execute("""
            CREATE TABLE llm_response_cache (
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
        for index, normalized, raw, metadata in rows:
            connection.execute(
                "INSERT INTO llm_response_cache VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    f"key-{index}", "test", "2026-10-02T00:00:00Z", "openai",
                    "gpt-5.1", "route", "{}", json.dumps(raw),
                    json.dumps(normalized), json.dumps(metadata),
                ),
            )


def _good_row(index):
    return index, {"content": "valid", "finish_reason": "stop"}, {
        "choices": [{"finish_reason": "stop"}],
    }, {}


def test_scanner_uses_reason_precedence_and_separates_invalid_content(tmp_path):
    path = tmp_path / "cache.sqlite"
    _make_cache(path, [
        ("raw-reason", {"content": "partial"}, {"choices": [{"finish_reason": " LENGTH "}]}, {}),
        ("empty", {"content": "  "}, {}, {}),
        ("unknown-reason", {"content": "valid", "finish_reason": "future_success"}, {}, {}),
    ])
    result = scan_cache(path)
    assert result["total_rows"] == 3
    assert len(result["bad_rows"]) == 2
    assert result["counts_by_reason"] == {
        "finish_reason:length": 1,
        "invalid_content": 1,
    }


def test_apply_creates_verified_full_backup_before_exact_deletion(tmp_path):
    path = tmp_path / "cache.sqlite"
    _make_cache(path, [
        ("bad", {"content": "partial", "finish_reason": "max_tokens"},
         {"choices": [{"finish_reason": "max_tokens"}]}, {}),
        *[_good_row(index) for index in range(99)],
    ])
    before = scan_cache(path)
    report = apply_cleanup(path, before)
    backup = tmp_path / report["backup_cache"].split("/")[-1]
    assert report["pre_cleanup_rows"] == 100
    assert report["deleted_rows"] == 1
    assert report["post_cleanup_rows"] == 99
    assert report["backup_integrity_check"] == "ok"
    assert report["post_cleanup_integrity_check"] == "ok"
    assert report["backup_retains_deleted_rows"] is True
    assert scan_cache(path)["bad_rows"] == []
    assert len(scan_cache(backup)["bad_rows"]) == 1
    with sqlite3.connect(backup) as connection:
        assert connection.execute("SELECT COUNT(*) FROM llm_response_cache").fetchone()[0] == 100


def test_apply_aborts_when_bad_row_fraction_exceeds_safety_threshold(tmp_path):
    path = tmp_path / "cache.sqlite"
    _make_cache(path, [
        (f"bad-{index}", {"content": "partial", "finish_reason": "length"},
         {"choices": [{"finish_reason": "length"}]}, {})
        for index in range(2)
    ] + [_good_row(index) for index in range(98)])
    with pytest.raises(RuntimeError, match="Safety threshold exceeded"):
        apply_cleanup(path, scan_cache(path))
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM llm_response_cache").fetchone()[0] == 100
    assert not list(tmp_path.glob("*.backup-*.sqlite"))
