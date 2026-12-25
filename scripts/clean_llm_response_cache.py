#!/usr/bin/env python3
"""Conservatively identify and remove unusable local LLM cache records."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(REPOSITORY_ROOT / ".env")
except ImportError:
    pass

from utils.llm_cache import (  # noqa: E402
    BAD_LOCAL_CACHE_FINISH_REASONS,
    local_cache_finish_reason,
    local_cache_response_is_usable,
)


TABLE = "llm_response_cache"
JSON_COLUMNS = ("response_json", "normalized_response_json", "metadata_json")


def _decode_json(value: Any) -> tuple[Any, bool]:
    try:
        return json.loads(value), True
    except (TypeError, ValueError, json.JSONDecodeError):
        return None, False


def scan_cache(path: Path) -> dict[str, Any]:
    """Read-only scan returning safe row identifiers and bad-reason counts."""
    if not path.is_file():
        raise FileNotFoundError(f"Cache database does not exist: {path}")
    uri = f"{path.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=10) as connection:
        rows = connection.execute(
            "SELECT cache_key, namespace, created_at, provider, model, "
            "response_json, normalized_response_json, metadata_json "
            f"FROM {TABLE}"
        ).fetchall()

    bad_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for row in rows:
        cache_key, namespace, created_at, provider, model, raw_text, normalized_text, metadata_text = row
        raw, raw_ok = _decode_json(raw_text)
        normalized, normalized_ok = _decode_json(normalized_text)
        metadata, metadata_ok = _decode_json(metadata_text)
        reasons: set[str] = set()
        for column, decoded, valid in zip(
            JSON_COLUMNS, (raw, normalized, metadata), (raw_ok, normalized_ok, metadata_ok),
        ):
            if not valid or not isinstance(decoded, dict):
                reasons.add(f"invalid_json:{column}")

        reason = local_cache_finish_reason(
            normalized, raw_response=raw, metadata=metadata,
        )
        if reason in BAD_LOCAL_CACHE_FINISH_REASONS:
            reasons.add(f"finish_reason:{reason}")

        usable = local_cache_response_is_usable(
            normalized, raw_response=raw, metadata=metadata,
        )
        if isinstance(normalized, dict):
            content = normalized.get("content")
            if not isinstance(content, str) or not content.strip():
                reasons.add("invalid_content")
        elif normalized_ok:
            reasons.add("invalid_content")
        if not usable and not reasons:
            # This is a defensive catch-all for an objectively unusable normalized row.
            reasons.add("invalid_content")

        if reasons:
            counts.update(reasons)
            bad_rows.append({
                "cache_key": cache_key,
                "namespace": namespace,
                "created_at": created_at,
                "provider": provider,
                "model": model,
                "finish_reason": reason,
                "reasons": sorted(reasons),
            })
    return {"total_rows": len(rows), "bad_rows": bad_rows, "counts_by_reason": dict(sorted(counts.items()))}


def _integrity_and_count(path: Path) -> tuple[str, int]:
    with sqlite3.connect(path, timeout=10) as connection:
        integrity = str(connection.execute("PRAGMA integrity_check").fetchone()[0])
        count = int(connection.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0])
    return integrity, count


def _new_backup_path(source: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = source.with_name(f"{source.stem}.backup-{stamp}{source.suffix or '.sqlite'}")
    index = 1
    while candidate.exists():
        candidate = source.with_name(
            f"{source.stem}.backup-{stamp}-{index}{source.suffix or '.sqlite'}"
        )
        index += 1
    return candidate


def _sqlite_backup(source: Path, destination: Path) -> None:
    with sqlite3.connect(source, timeout=10) as source_connection:
        with sqlite3.connect(destination, timeout=10) as destination_connection:
            source_connection.backup(destination_connection)
    try:
        os.chmod(destination, 0o600)
    except OSError:
        pass


def _is_over_safety_threshold(total: int, bad: int) -> bool:
    return bad > 20 or (total > 0 and bad * 100 > total)


def apply_cleanup(path: Path, scan: dict[str, Any] | None = None) -> dict[str, Any]:
    """Back up, verify, delete exact bad keys transactionally, then verify again."""
    scan = scan or scan_cache(path)
    bad_rows = scan["bad_rows"]
    total = int(scan["total_rows"])
    if _is_over_safety_threshold(total, len(bad_rows)):
        raise RuntimeError(
            f"Safety threshold exceeded: {len(bad_rows)} bad rows out of {total}; no rows deleted"
        )

    backup_path = _new_backup_path(path)
    original_integrity, original_count = _integrity_and_count(path)
    if original_integrity != "ok" or original_count != total:
        raise RuntimeError("Source cache integrity/count check failed; no rows deleted")

    _sqlite_backup(path, backup_path)
    backup_integrity, backup_count = _integrity_and_count(backup_path)
    backup_scan = scan_cache(backup_path)
    target_keys = {(row["cache_key"], row["namespace"]) for row in bad_rows}
    backup_bad_keys = {
        (row["cache_key"], row["namespace"]) for row in backup_scan["bad_rows"]
    }
    if (
        backup_integrity != "ok"
        or backup_count != original_count
        or backup_bad_keys != target_keys
    ):
        raise RuntimeError("Backup verification failed; no rows deleted")

    deleted = 0
    with sqlite3.connect(path, timeout=10) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            for row in bad_rows:
                cursor = connection.execute(
                    f"DELETE FROM {TABLE} WHERE cache_key = ? AND namespace = ?",
                    (row["cache_key"], row["namespace"]),
                )
                deleted += cursor.rowcount
            if deleted != len(bad_rows):
                raise RuntimeError(
                    f"Deleted {deleted} rows, expected {len(bad_rows)}; rolling back"
                )
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    post_integrity, post_count = _integrity_and_count(path)
    post_scan = scan_cache(path)
    backup_final_integrity, backup_final_count = _integrity_and_count(backup_path)
    backup_final_scan = scan_cache(backup_path)
    backup_final_bad_keys = {
        (row["cache_key"], row["namespace"])
        for row in backup_final_scan["bad_rows"]
    }
    if (
        post_integrity != "ok"
        or post_count != original_count - deleted
        or post_scan["bad_rows"]
        or backup_final_integrity != "ok"
        or backup_final_count != original_count
        or backup_final_bad_keys != target_keys
    ):
        raise RuntimeError("Post-clean verification failed; inspect active cache and backup")

    by_reason = dict(sorted(Counter(
        reason for row in bad_rows for reason in row["reasons"]
    ).items()))
    report = {
        "source_cache": str(path.resolve()),
        "backup_cache": str(backup_path.resolve()),
        "pre_cleanup_rows": original_count,
        "deleted_rows": deleted,
        "post_cleanup_rows": post_count,
        "deleted_by_reason": by_reason,
        "source_integrity_check": original_integrity,
        "backup_integrity_check": backup_integrity,
        "post_cleanup_integrity_check": post_integrity,
        "backup_post_cleanup_integrity_check": backup_final_integrity,
        "backup_post_cleanup_rows": backup_final_count,
        "backup_retains_deleted_rows": backup_final_bad_keys == target_keys,
    }
    report_path = backup_path.with_suffix(backup_path.suffix + ".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(report_path, 0o600)
    except OSError:
        pass
    report["audit_report"] = str(report_path.resolve())
    return report


def _print_scan(path: Path, scan: dict[str, Any]) -> None:
    print(f"cache_path: {path.resolve()}")
    print(f"total_rows: {scan['total_rows']}")
    print(f"bad_rows: {len(scan['bad_rows'])}")
    print(f"counts_by_reason: {json.dumps(scan['counts_by_reason'], sort_keys=True)}")
    for row in scan["bad_rows"]:
        print(
            "candidate: "
            + json.dumps({
                "cache_key_prefix": str(row["cache_key"])[:12],
                "namespace": row["namespace"],
                "provider": row["provider"],
                "model": row["model"],
                "created_at": row["created_at"],
                "finish_reason": row["finish_reason"],
                "reasons": row["reasons"],
            }, sort_keys=True)
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-path", type=Path, help="cache path (defaults to LLM_LOCAL_CACHE_PATH or .cache/llm_response_cache.sqlite)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="inspect only; delete nothing")
    mode.add_argument("--apply", action="store_true", help="back up, verify, and delete identified bad rows")
    args = parser.parse_args(argv)
    path = args.cache_path or Path(os.environ.get("LLM_LOCAL_CACHE_PATH", ".cache/llm_response_cache.sqlite"))
    path = path.expanduser().resolve()
    try:
        scan = scan_cache(path)
        _print_scan(path, scan)
        if not args.apply:
            return 0
        report = apply_cleanup(path, scan)
    except (FileNotFoundError, sqlite3.Error, RuntimeError, OSError) as exc:
        print(f"cleanup_aborted: {exc}", file=sys.stderr)
        return 2
    print("apply_report: " + json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
