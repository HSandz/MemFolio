"""MedMemoryBench checkpoint module for resumable evaluation (independent mode only)."""

import json
import hashlib
from src.method_identity import fingerprint_config, normalize_method_name
import copy
import os
import threading
import uuid
from functools import wraps
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict, replace
from typing import Dict, List, Any, Optional

from utils.json_artifacts import dump_json_artifact


MEMORY_MANIFEST_VERSIONS = {
    "medmemorybench.memory_manifest": {1},
    "locomo.memfolio_memory_manifest": {1, 2},
    "locomo.event_state_memory_manifest": {1, 2},
}

# Result payloads can include detailed retrieval diagnostics. Bound full
# checkpoint serialization while preserving immediate memory-build markers.
QUERY_CHECKPOINT_FLUSH_INTERVAL = 25
RESULT_JOURNAL_VERSION = 1
USAGE_LEDGER_VERSION = 1
QUERY_STATE_VERSION = 2


def _synchronized(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return locked


def is_supported_memory_manifest(manifest: Dict[str, Any]) -> bool:
    """Return whether a staged-memory manifest uses a supported schema."""
    if not isinstance(manifest, dict):
        return False
    versions = MEMORY_MANIFEST_VERSIONS.get(manifest.get("format"))
    return bool(versions and manifest.get("version") in versions)


@dataclass
class MedMemoryBenchCheckpoint:
    """Checkpoint data structure for MedMemoryBench (independent mode only)."""

    checkpoint_id: str
    created_at: str
    updated_at: str

    method_name: str
    model_name: str
    dataset_name: str = "medmemorybench"
    config_hash: str = ""
    checkpoint_version: int = 3
    integrity_hash: str = ""
    # Keeps each fresh batch run separate while allowing its resume to find it.
    batch_manifest_scope: str = ""

    status: str = "in_progress"
    evaluation_mode: str = "independent"

    completed_personas: List[int] = field(default_factory=list)
    current_persona_id: Optional[int] = None
    current_persona_completed_queries: List[str] = field(default_factory=list)
    current_persona_injected_sessions: List[str] = field(default_factory=list)
    active_unit_id: Optional[int] = None
    active_session_id: Optional[str] = None
    active_session_started_at: Optional[str] = None

    completed_results: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    completed_memory_builds: List[Dict[str, Any]] = field(default_factory=list)
    result_journal: Dict[str, Any] = field(default_factory=dict)
    usage_ledger: Dict[str, Any] = field(default_factory=dict)
    finalization: Dict[str, Any] = field(default_factory=dict)
    config_hash_kind: str = "build"
    config_hash_version: int = 1
    judge_refresh: Dict[str, Any] = field(default_factory=dict)

    total_personas: int = 0
    total_queries: int = 0
    completed_query_count: int = 0
    accumulated_runtime_seconds: float = 0.0

    last_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MedMemoryBenchCheckpoint":
        defaults = {
            "checkpoint_id": "",
            "created_at": "",
            "updated_at": "",
            "method_name": "",
            "model_name": "",
            "dataset_name": "medmemorybench",
            "config_hash": "",
            "checkpoint_version": 1,
            "integrity_hash": "",
            "batch_manifest_scope": "",
            "status": "in_progress",
            "evaluation_mode": "independent",
            "completed_personas": [],
            "current_persona_id": None,
            "current_persona_completed_queries": [],
            "current_persona_injected_sessions": [],
            "active_unit_id": None,
            "active_session_id": None,
            "active_session_started_at": None,
            "completed_results": {},
            "completed_memory_builds": [],
            "result_journal": {},
            "usage_ledger": {},
            "finalization": {},
            "config_hash_kind": "build",
            "config_hash_version": 1,
            "judge_refresh": {},
            "total_personas": 0,
            "total_queries": 0,
            "completed_query_count": 0,
            "accumulated_runtime_seconds": 0.0,
            "last_error": None,
        }
        merged = {**defaults, **data}
        return cls(**merged)


class MedMemoryBenchCheckpointManager:
    """Checkpoint manager for MedMemoryBench evaluation."""

    def __init__(
        self,
        method_name: str,
        model_name: str,
        checkpoint_dir: Path,
        config_hash: str = "",
        config_hash_kind: str = "build",
        memfolio_unit_atomic: bool = False,
        result_journal_only: bool = False,
    ):
        self.method_name = method_name
        self.model_name = model_name
        self.checkpoint_dir = Path(checkpoint_dir)
        self.config_hash = config_hash
        self.config_hash_kind = config_hash_kind
        self.memfolio_unit_atomic = bool(memfolio_unit_atomic)
        self.result_journal_only = bool(result_journal_only)
        self._checkpoint: Optional[MedMemoryBenchCheckpoint] = None
        self.recovered_from_backup = False
        self._pending_query_writes = 0
        self._completed_query_ids: Dict[str, set[str]] = {}
        self._pending_journal_records: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        self._usage_records: Optional[Dict[str, Dict[str, Any]]] = None
        self._query_states: Optional[Dict[str, Dict[str, Any]]] = None
        self._query_order: Dict[tuple[str, str], tuple[int, int, int]] = {}
        self._journal_valid_sizes: Dict[Path, int] = {}
        self._result_revisions: Dict[tuple[str, str], int] = {}

    @_synchronized
    def set_query_order(self, units: List[Any]) -> None:
        """Freeze the dataset order used by journals and operation identity."""
        self._query_order = {
            (str(unit.context_id), str(query.query_id)): (
                index, int(unit.unit_id), query_index
            )
            for index, unit in enumerate(units)
            for query_index, query in enumerate(unit.queries_to_evaluate)
        }

    def _rebuild_completed_query_ids(self) -> None:
        if self._checkpoint is None:
            self._completed_query_ids = {}
            return
        if self.result_journal_only and self._uses_result_journal():
            # _restore_result_journal rebuilt the lightweight identity index.
            return
        self._completed_query_ids = {
            persona_key: {
                str(result.get("query_id"))
                for result in results
                if isinstance(result, dict) and result.get("query_id") is not None
            }
            for persona_key, results in self._checkpoint.completed_results.items()
            if isinstance(results, list)
        }

    @property
    def checkpoint_path(self) -> Path:
        safe_method = self.method_name.replace("/", "-").replace("\\", "-")
        safe_model = self.model_name.replace("/", "-").replace("\\", "-")
        subdir = f"{safe_method}_{safe_model}"
        return self.checkpoint_dir / "medmemorybench" / subdir / "checkpoint.json"

    @property
    def backup_path(self) -> Path:
        return self.checkpoint_path.with_name("checkpoint.prev.json")

    @property
    def temporary_path(self) -> Path:
        return self.checkpoint_path.with_name(f"{self.checkpoint_path.name}.tmp")

    @property
    def result_journal_path(self) -> Path:
        return self.checkpoint_path.with_name("results.jsonl")

    @property
    def usage_ledger_path(self) -> Path:
        return self.checkpoint_path.with_name("usage_ledger.jsonl")

    @property
    def query_state_path(self) -> Path:
        return self.checkpoint_path.with_name("query_states.jsonl")

    @property
    def api_failure_path(self) -> Path:
        return self.checkpoint_path.with_name("api_failures.jsonl")

    @_synchronized
    def record_api_failure(self, failure: Dict[str, Any]) -> None:
        if self._checkpoint is None:
            return
        failure_id = failure.get("failure_id") if isinstance(failure, dict) else None
        if failure_id:
            existing = {
                item.get("failure", {}).get("failure_id")
                for item in self._read_jsonl(self.api_failure_path)
                if isinstance(item.get("failure"), dict)
            }
            if failure_id in existing:
                return
        self._append_jsonl(self.api_failure_path, [{
            "schema_version": 1,
            "failure": failure,
        }])

    @_synchronized
    def get_api_failures(self) -> List[Dict[str, Any]]:
        return [
            item["failure"]
            for item in self._read_jsonl(self.api_failure_path)
            if isinstance(item.get("failure"), dict)
        ]

    @staticmethod
    def _record_digest(record: Dict[str, Any]) -> str:
        content = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _repair_jsonl_tail(self, path: Path, *, result_journal: bool = False) -> None:
        """Remove an interrupted last record before the next append.

        Readers stop at the first invalid row.  Appending behind a truncated
        tail would make every later committed row invisible on the next
        restart, so first retain the original bytes and restore the valid
        prefix.  The backup remains available for manual inspection.
        """
        if not path.exists():
            return
        current_size = path.stat().st_size
        if self._journal_valid_sizes.get(path) == current_size:
            return
        valid_offset = 0
        with path.open("rb") as handle:
            while line := handle.readline():
                try:
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        break
                    if result_journal:
                        persona_id = str(row["persona_id"])
                        result = row["result"]
                        valid = (
                            isinstance(result, dict)
                            and row.get("digest") == self._journal_digest(persona_id, result)
                        )
                        if valid:
                            self._result_revision(result)
                    else:
                        digest = row.get("digest")
                        body = dict(row)
                        body.pop("digest", None)
                        valid = bool(digest and digest == self._record_digest(body))
                    if not valid:
                        break
                except (KeyError, TypeError, ValueError, UnicodeDecodeError):
                    break
                valid_offset = handle.tell()
        if valid_offset == current_size:
            self._journal_valid_sizes[path] = current_size
            return
        original = path.read_bytes()
        backup = path.with_name(f"{path.name}.invalid-tail.{hashlib.sha256(original).hexdigest()[:16]}")
        if not backup.exists():
            temporary = backup.with_name(f".{backup.name}.{uuid.uuid4().hex}.tmp")
            with temporary.open("wb") as handle:
                handle.write(original)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, backup)
        with path.open("r+b") as handle:
            handle.truncate(valid_offset)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError:
            pass
        self._journal_valid_sizes[path] = valid_offset

    def _append_jsonl(self, path: Path, records: List[Dict[str, Any]]) -> None:
        if not records:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self._repair_jsonl_tail(path)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            for record in records:
                payload = dict(record)
                payload.setdefault("digest", self._record_digest(payload))
                handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._journal_valid_sizes[path] = path.stat().st_size
        try:
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError:
            pass

    def _read_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        if not path.exists():
            return records
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        if not line.endswith("\n"):
                            break
                        value = json.loads(line)
                        if not isinstance(value, dict):
                            break
                        digest = value.get("digest")
                        body = dict(value)
                        body.pop("digest", None)
                        if digest and digest != self._record_digest(body):
                            break
                        records.append(value)
                    except (json.JSONDecodeError, TypeError):
                        break
        except OSError:
            pass
        return records

    @_synchronized
    def record_usage(self, operation_id: str, *, phase: str, operation: str,
                     status: str = "completed", usage: Optional[Dict[str, Any]] = None,
                     **metadata: Any) -> bool:
        """Commit one logical operation exactly once.

        The operation ID is the scientific identity. Re-recording an identical
        operation is a no-op; a conflicting payload is rejected.
        """
        if self._checkpoint is None or not operation_id:
            return False
        if self._usage_records is None:
            self._usage_records = {
                str(item.get("operation_id")): item
                for item in self._read_jsonl(self.usage_ledger_path)
                if item.get("operation_id")
            }
        existing = self._usage_records
        payload = {
            "schema_version": USAGE_LEDGER_VERSION,
            "operation_id": str(operation_id),
            "phase": phase,
            "operation": operation,
            "status": status,
            "usage": dict(usage or {}),
            **metadata,
        }
        previous = existing.get(str(operation_id))
        if previous is not None:
            if metadata.get("failure_id") and previous.get("failure_id") == metadata.get("failure_id"):
                return False
            comparable = dict(previous)
            comparable.pop("digest", None)
            # A recovery boundary may learn optional provider metadata (for
            # example request_id) after the usage row was committed.  The
            # scientific accounting payload must remain identical; enrichments
            # do not create a second logical operation.
            for key in ("request_id", "provider", "model", "transport", "restored_from_snapshot"):
                comparable.pop(key, None)
                payload.pop(key, None)
            if comparable != payload:
                raise ValueError(f"Usage ledger operation conflict: {operation_id}")
            return False
        self._append_jsonl(self.usage_ledger_path, [payload])
        existing[str(operation_id)] = payload
        self._checkpoint.usage_ledger = {
            "version": USAGE_LEDGER_VERSION,
            "path": self.usage_ledger_path.name,
        }
        self.save()
        return True

    @_synchronized
    def get_usage_ledger(self) -> List[Dict[str, Any]]:
        return self._read_jsonl(self.usage_ledger_path)

    @_synchronized
    def get_usage_record(self, operation_id: str) -> Optional[Dict[str, Any]]:
        """Return one canonical logical operation without rereading the ledger."""
        if self._usage_records is None:
            self._usage_records = {
                str(item.get("operation_id")): item
                for item in self._read_jsonl(self.usage_ledger_path)
                if item.get("operation_id")
            }
        record = self._usage_records.get(str(operation_id))
        return dict(record) if isinstance(record, dict) else None

    @_synchronized
    def record_query_state(self, key: str, state: str, payload: Dict[str, Any]) -> bool:
        """Persist a monotonic query operation state for crash-safe recovery."""
        if self.result_journal_only or self._checkpoint is None or not key:
            return False
        if self._query_states is None:
            self.get_query_states()
        rank = {"QUERY_PREPARED": 1, "ANSWER_COMPLETE": 2, "JUDGE_COMPLETE": 3, "RESULT_COMPLETE": 4}
        prior = self._query_states.get(key) if self._query_states is not None else None
        if prior and rank.get(state, 0) <= rank.get(str(prior.get("state")), 0):
            return False
        record = {
            "schema_version": QUERY_STATE_VERSION,
            "key": key,
            "state": state,
            "payload": payload,
        }
        key_parts = str(key).split(":", 2)
        if len(key_parts) == 3:
            order = self._query_order.get((key_parts[0], key_parts[2]))
            if order is not None:
                record["canonical_order"] = list(order)
        self._append_jsonl(self.query_state_path, [record])
        self._query_states[key] = record
        return True

    @_synchronized
    def get_query_states(self) -> Dict[str, Dict[str, Any]]:
        if self.result_journal_only:
            return {}
        if self._query_states is not None:
            return dict(self._query_states)
        states: Dict[str, Dict[str, Any]] = {}
        rank = {"QUERY_PREPARED": 1, "ANSWER_COMPLETE": 2, "JUDGE_COMPLETE": 3, "RESULT_COMPLETE": 4}
        for item in self._read_jsonl(self.query_state_path):
            key = item.get("key")
            if not key:
                continue
            if rank.get(str(item.get("state")), 0) >= rank.get(str(states.get(key, {}).get("state")), 0):
                states[str(key)] = item
        self._query_states = states
        return dict(states)

    def _uses_result_journal(self) -> bool:
        return bool(
            self._checkpoint
            and self._checkpoint.result_journal.get("version") == RESULT_JOURNAL_VERSION
        )

    @staticmethod
    def _journal_digest(persona_id: str, result: Dict[str, Any]) -> str:
        content = json.dumps(
            {"persona_id": persona_id, "result": result},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _append_result_journal(self) -> None:
        if not self._pending_journal_records:
            return
        self.result_journal_path.parent.mkdir(parents=True, exist_ok=True)
        self._repair_jsonl_tail(self.result_journal_path, result_journal=True)
        with self.result_journal_path.open("a", encoding="utf-8") as handle:
            for record in self._pending_journal_records:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._journal_valid_sizes[self.result_journal_path] = self.result_journal_path.stat().st_size
        try:
            directory_descriptor = os.open(self.result_journal_path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        except OSError:
            pass
        self._pending_journal_records = []

    def _iter_result_journal(self):
        """Yield valid committed result rows without retaining their payloads."""
        if not self.result_journal_path.exists():
            return
        try:
            with self.result_journal_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        if not line.endswith("\n"):
                            break
                        record = json.loads(line)
                        persona_id = str(record["persona_id"])
                        result = record["result"]
                        if (
                            not isinstance(result, dict)
                            or record.get("digest") != self._journal_digest(persona_id, result)
                        ):
                            break
                        self._result_revision(result)
                        order = record.get("canonical_order")
                        if (
                            isinstance(order, list)
                            and len(order) == 3
                            and all(isinstance(value, int) for value in order)
                        ):
                            order = tuple(order)
                        else:
                            order = None
                    except (KeyError, TypeError, ValueError):
                        # An interrupted final JSONL write cannot invalidate prior records.
                        break
                    yield persona_id, result, order
        except OSError:
            return

    def _restore_result_journal(self) -> None:
        if self._checkpoint is None or not self._uses_result_journal():
            return
        if self.result_journal_only and self._uses_result_journal():
            # The journal is authoritative for this mode. Keep only identities
            # and the count in checkpoint state; evaluator restoration reads
            # payloads once from the journal when rebuilding its report state.
            self._checkpoint.completed_results = {}
            self._completed_query_ids = {}
            self._checkpoint.current_persona_completed_queries = []
            seen = set()
            for persona_id, result, order in self._iter_result_journal():
                query_id = result.get("query_id")
                if query_id is None:
                    continue
                identity = (persona_id, str(query_id))
                self._result_revisions[identity] = max(
                    self._result_revisions.get(identity, 0), self._result_revision(result)
                )
                if identity in seen:
                    continue
                seen.add(identity)
                self._completed_query_ids.setdefault(persona_id, set()).add(str(query_id))
                if order is not None:
                    self._query_order[identity] = order
                if (
                    str(self._checkpoint.current_persona_id) == persona_id
                    and str(query_id) not in self._checkpoint.current_persona_completed_queries
                ):
                    self._checkpoint.current_persona_completed_queries.append(str(query_id))
            self._checkpoint.completed_query_count = len(seen)
            return
        if not self.result_journal_path.exists():
            return
        results = self._checkpoint.completed_results
        latest = {
            (str(persona_id), str(result.get("query_id"))): result
            for persona_id, items in results.items()
            if isinstance(items, list)
            for result in items
            if isinstance(result, dict) and result.get("query_id") is not None
        }
        journal_seen = set()
        try:
            for persona_id, result, order in self._iter_result_journal():
                query_id = result.get("query_id")
                if query_id is not None and order is not None:
                    self._query_order[(persona_id, str(query_id))] = order
                if query_id is None:
                    continue
                identity = (persona_id, str(query_id))
                previous = latest.get(identity)
                if identity not in journal_seen or previous is None or self._result_revision(result) > self._result_revision(previous):
                    latest[identity] = result
                journal_seen.add(identity)
                self._result_revisions[identity] = self._result_revision(latest[identity])
        except OSError:
            return
        results = {}
        for (persona_id, _query_id), result in latest.items():
            results.setdefault(persona_id, []).append(result)
        self._checkpoint.completed_results = results
        self._checkpoint.completed_query_count = sum(len(items) for items in results.values())

    @staticmethod
    def _result_revision(result: Dict[str, Any]) -> int:
        # Revision and judge identity live inside the digest-protected result.
        revision = (result.get("details") or {}).get("result_revision", 0)
        if not isinstance(revision, int) or revision < 0:
            raise ValueError("Invalid result revision")
        return revision

    def exists(self) -> bool:
        return self.checkpoint_path.exists() or self.backup_path.exists()

    @_synchronized
    def load(self) -> Optional[MedMemoryBenchCheckpoint]:
        if not self.exists():
            return None

        self.recovered_from_backup = False
        self._usage_records = None
        self._query_states = None
        self._journal_valid_sizes = {}
        self._result_revisions = {}
        for path, is_backup in (
            (self.checkpoint_path, False),
            (self.backup_path, True),
        ):
            data = self._read_valid_payload(path)
            if data is None:
                continue
            try:
                self._checkpoint = MedMemoryBenchCheckpoint.from_dict(data)
            except (TypeError, ValueError):
                continue
            self._restore_result_journal()
            self._rebuild_completed_query_ids()
            if is_backup:
                self.recovered_from_backup = True
                self._write_payload_atomic(self.checkpoint_path, data)
            return self._checkpoint
        return None

    @_synchronized
    def save(self) -> None:
        if self._checkpoint is None:
            return

        self._append_result_journal()
        self._checkpoint.updated_at = datetime.now().isoformat()
        self._checkpoint.checkpoint_version = 3
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if self.result_journal_only and self._uses_result_journal():
            # Detailed result payloads live in the fsynced append-only journal.
            # Use a shallow dataclass copy so discarded query payloads are not
            # recursively copied by dataclasses.asdict first.
            payload = dict(vars(self._checkpoint))
            payload["completed_results"] = {}
        else:
            payload = self._checkpoint.to_dict()
        payload["integrity_hash"] = self._compute_integrity_hash(payload)
        self._checkpoint.integrity_hash = payload["integrity_hash"]

        current_payload = self._read_valid_payload(self.checkpoint_path)
        if current_payload is not None:
            self._write_payload_atomic(self.backup_path, current_payload)
        self._write_payload_atomic(self.checkpoint_path, payload)
        self._pending_query_writes = 0

    def flush_query_progress(self, *, force: bool = False) -> None:
        """Durably save a bounded batch of completed query results."""
        if not self._pending_query_writes or (
            not force and self._pending_query_writes < QUERY_CHECKPOINT_FLUSH_INTERVAL
        ):
            return
        self.save()

    @staticmethod
    def _compute_integrity_hash(payload: Dict[str, Any]) -> str:
        hash_payload = dict(payload)
        hash_payload.pop("integrity_hash", None)
        content = json.dumps(
            hash_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _read_valid_payload(self, path: Path) -> Optional[Dict[str, Any]]:
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None

        integrity_hash = payload.get("integrity_hash", "")
        if integrity_hash and integrity_hash != self._compute_integrity_hash(payload):
            return None
        if not self._has_valid_structure(payload):
            return None
        return payload

    @staticmethod
    def _has_valid_structure(payload: Dict[str, Any]) -> bool:
        return (
            isinstance(payload.get("completed_personas", []), list)
            and isinstance(payload.get("current_persona_completed_queries", []), list)
            and isinstance(payload.get("current_persona_injected_sessions", []), list)
            and isinstance(payload.get("completed_results", {}), dict)
        )

    def _write_payload_atomic(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(f"{path.name}.tmp")
        with open(temporary_path, "w", encoding="utf-8") as handle:
            dump_json_artifact(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        try:
            directory_descriptor = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_descriptor)
        except OSError:
            pass
        finally:
            os.close(directory_descriptor)

    @_synchronized
    def create(
        self,
        total_personas: int,
        total_queries: int,
        evaluation_mode: str,
    ) -> MedMemoryBenchCheckpoint:
        import uuid

        checkpoint_id = str(uuid.uuid4())
        self._checkpoint = MedMemoryBenchCheckpoint(
            checkpoint_id=checkpoint_id,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
            method_name=self.method_name,
            model_name=self.model_name,
            config_hash=self.config_hash,
            batch_manifest_scope=checkpoint_id,
            evaluation_mode=evaluation_mode,
            total_personas=total_personas,
            total_queries=total_queries,
            result_journal={
                "version": RESULT_JOURNAL_VERSION,
                "path": self.result_journal_path.name,
            },
            usage_ledger={
                "version": USAGE_LEDGER_VERSION,
                "path": self.usage_ledger_path.name,
            },
            finalization={"state": "RUNNING", "version": 1},
            config_hash_kind=self.config_hash_kind,
            config_hash_version=(2 if self.config_hash_kind == "query" else 1),
        )
        self._rebuild_completed_query_ids()
        self.save()
        return self._checkpoint

    def validate_config(self) -> bool:
        if self._checkpoint is None:
            return False
        if not self._checkpoint.config_hash:
            return True
        return self._checkpoint.config_hash == self.config_hash

    def is_independent_mode(self) -> bool:
        if self._checkpoint is None:
            return False
        return self._checkpoint.evaluation_mode == "independent"

    def start_persona(self, persona_id: int, preserve_progress: bool = False) -> None:
        if self._checkpoint is None:
            return

        keep_progress = (
            preserve_progress
            and self._checkpoint.current_persona_id == persona_id
        )
        self._checkpoint.current_persona_id = persona_id
        if not keep_progress:
            self._checkpoint.current_persona_completed_queries = []
            self._checkpoint.current_persona_injected_sessions = []
        self.save()

    def mark_session_injected(self, session_id: str) -> None:
        if self._checkpoint is None:
            return

        if session_id not in self._checkpoint.current_persona_injected_sessions:
            self._checkpoint.current_persona_injected_sessions.append(session_id)
        if str(self._checkpoint.active_session_id) == str(session_id):
            self._checkpoint.active_unit_id = None
            self._checkpoint.active_session_id = None
            self._checkpoint.active_session_started_at = None
        self.save()

    def mark_session_started(self, session_id: str, unit_id: int) -> None:
        """Persist the intent to build a session before touching agent memory."""
        if self._checkpoint is None:
            return
        self._checkpoint.active_unit_id = unit_id
        self._checkpoint.active_session_id = session_id
        self._checkpoint.active_session_started_at = datetime.now().isoformat()
        self.save()

    def rollback_incomplete_session(self) -> Optional[Dict[str, Any]]:
        """Discard an unfinished session marker and return its recovery details."""
        if self._checkpoint is None or self._checkpoint.active_session_id is None:
            return None

        active_session_id = self._checkpoint.active_session_id
        rollback = {
            "persona_id": self._checkpoint.current_persona_id,
            "unit_id": self._checkpoint.active_unit_id,
            "session_id": active_session_id,
            "started_at": self._checkpoint.active_session_started_at,
        }
        self._checkpoint.current_persona_injected_sessions = [
            session_id
            for session_id in self._checkpoint.current_persona_injected_sessions
            if str(session_id) != str(active_session_id)
        ]
        self._checkpoint.active_unit_id = None
        self._checkpoint.active_session_id = None
        self._checkpoint.active_session_started_at = None
        self.save()
        return rollback

    def is_session_injected(self, session_id: str, persona_id: Optional[int] = None) -> bool:
        if self._checkpoint is None:
            return False
        if persona_id is not None and persona_id != self._checkpoint.current_persona_id:
            return False
        return any(
            str(injected_id) == str(session_id)
            for injected_id in self._checkpoint.current_persona_injected_sessions
        )

    def adopt_config_hash(self) -> None:
        """Make a forced resume use the current config on later resumes."""
        if self._checkpoint is None:
            return
        self._checkpoint.config_hash = self.config_hash
        self.save()

    @_synchronized
    def mark_query_completed(
        self,
        query_id: str,
        result_dict: Dict[str, Any],
        persona_id: Optional[int] = None,
        *,
        replace: bool = False,
    ) -> None:
        if self._checkpoint is None:
            return

        persona_id = persona_id if persona_id is not None else self._checkpoint.current_persona_id
        if persona_id is None:
            return

        persona_key = str(persona_id)
        completed_ids = self._completed_query_ids.get(persona_key, set())
        already_completed = query_id in completed_ids
        if already_completed and not replace:
            return
        if replace and not already_completed:
            raise ValueError("Result replacement requires a completed query")
        if replace:
            result_dict = copy.deepcopy(result_dict)
            result_dict.setdefault("details", {})["result_revision"] = (
                self._result_revisions.get((persona_key, str(query_id)), 0) + 1
            )
            if not self._uses_result_journal():
                # Seed legacy checkpoint results once; retain their original
                # history before appending a replacement.
                self._checkpoint.result_journal = {
                    "version": RESULT_JOURNAL_VERSION, "path": self.result_journal_path.name,
                }
                for key, items in self._checkpoint.completed_results.items():
                    for item in items:
                        self._pending_journal_records.append({
                            "persona_id": str(key), "result": item,
                            "digest": self._journal_digest(str(key), item),
                        })
                self._append_result_journal()
                self.save()

        order = self._query_order.get((str(persona_id), str(query_id)))
        unit_id = order[1] if order is not None else result_dict.get("unit_id", "unknown")
        journal_only = self.result_journal_only and self._uses_result_journal()
        if not journal_only and not replace:
            self.record_query_state(
                f"{persona_id}:{unit_id}:{query_id}",
                "RESULT_COMPLETE",
                {"result": result_dict},
            )

        # The fsynced result journal is the query commit point. Do not expose
        # the result through compact checkpoint state until this write succeeds:
        # error cleanup may save the checkpoint even after a journal failure.
        if self._uses_result_journal():
            self._pending_journal_records.append({
                "persona_id": persona_key,
                "result": result_dict,
                "canonical_order": list(order) if order is not None else None,
                "digest": self._journal_digest(persona_key, result_dict),
            })
            self._append_result_journal()

        completed_ids = self._completed_query_ids.setdefault(persona_key, set())
        self._result_revisions[(persona_key, str(query_id))] = self._result_revision(result_dict)
        if not replace:
            self._checkpoint.completed_query_count += 1

        if (
            persona_id == self._checkpoint.current_persona_id
            and query_id not in self._checkpoint.current_persona_completed_queries
        ):
            self._checkpoint.current_persona_completed_queries.append(query_id)

        if not journal_only:
            if persona_key not in self._checkpoint.completed_results:
                self._checkpoint.completed_results[persona_key] = []
            items = self._checkpoint.completed_results[persona_key]
            if replace:
                items[:] = [result_dict if str(item.get("query_id")) == str(query_id) else item
                            for item in items]
            else:
                items.append(result_dict)
        details = result_dict.get("details") if isinstance(result_dict, dict) else None
        execution_usage = details.get("execution_usage") if isinstance(details, dict) else None
        if isinstance(execution_usage, dict) and not journal_only:
            for operation, usage in execution_usage.items():
                if isinstance(usage, dict):
                    reference = (details.get("artifact_references", {}) or {}).get(operation)
                    request_id = (
                        reference.get("request_id", reference.get("correlation_id"))
                        if isinstance(reference, dict) else None
                    )
                    fingerprint = details.get("judge_fingerprint") if str(operation).startswith("judge") else None
                    suffix = f"judge:{fingerprint}:{operation}" if fingerprint else str(operation)
                    if fingerprint and details.get("judge_generation") is not None:
                        suffix = f"judge:{fingerprint}:revision:{details['judge_generation']}:{operation}"
                    if replace and not str(operation).startswith("judge"):
                        continue
                    self.record_usage(
                        f"query:{persona_key}:{unit_id}:{query_id}:{suffix}",
                        phase=("judge" if str(operation).startswith("judge") else "query"),
                        operation=str(operation), usage=usage,
                        request_id=request_id,
                    )
        completed_ids.add(query_id)
        self._pending_query_writes += 1
        self.flush_query_progress()

    @_synchronized
    def record_memory_build(self, build_log: Dict[str, Any]) -> None:
        """Persist one completed memory-unit build for faithful report recovery."""
        if self._checkpoint is None or not isinstance(build_log, dict):
            return
        unit_id = build_log.get("unit_id")
        context_id = build_log.get("context_id")
        self._checkpoint.completed_memory_builds = [
            item for item in self._checkpoint.completed_memory_builds
            if not (
                isinstance(item, dict)
                and item.get("unit_id") == unit_id
                and item.get("context_id") == context_id
            )
        ]
        self._checkpoint.completed_memory_builds.append(dict(build_log))
        metrics = build_log.get("build_metrics")
        usage = metrics.get("usage") if isinstance(metrics, dict) else None
        # Non-atomic methods commit usage at each durable source-session
        # boundary. MemFolio instead stores its aggregate on the committed
        # unit snapshot, so it must not add a second ledger contribution.
        if (
            isinstance(usage, dict)
            and not self.memfolio_unit_atomic
            and not build_log.get("usage_ledger_operations")
        ):
            context_id = build_log.get("context_id", "unknown")
            unit_id = build_log.get("unit_id", "unknown")
            self.record_usage(
                f"memory:{context_id}:{unit_id}:build",
                phase="memory", operation="build", usage=usage,
            )
        self.save()

    def set_accumulated_runtime(self, seconds: float) -> None:
        if self._checkpoint is None:
            return
        self._checkpoint.accumulated_runtime_seconds = max(float(seconds), 0.0)
        self.save()

    def get_accumulated_runtime(self) -> float:
        if self._checkpoint is None:
            return 0.0
        return float(self._checkpoint.accumulated_runtime_seconds or 0.0)

    def complete_persona(self, persona_id: int) -> None:
        if self._checkpoint is None:
            return

        if persona_id not in self._checkpoint.completed_personas:
            self._checkpoint.completed_personas.append(persona_id)

        self._checkpoint.current_persona_id = None
        self._checkpoint.current_persona_completed_queries = []
        self._checkpoint.current_persona_injected_sessions = []
        self._checkpoint.active_unit_id = None
        self._checkpoint.active_session_id = None
        self._checkpoint.active_session_started_at = None
        self.save()

    def mark_completed(self) -> None:
        if self._checkpoint is None:
            return

        self._checkpoint.status = "completed"
        finalization = dict(self._checkpoint.finalization or {})
        finalization.update({"version": 1, "state": "COMPLETE"})
        self._checkpoint.finalization = finalization
        self.save()

    @_synchronized
    def mark_artifacts_published(self, artifact_manifest_hash: str = "") -> None:
        """Commit the artifact publication boundary before outer run commit."""
        if self._checkpoint is None:
            return
        self._checkpoint.status = "artifacts_published"
        self._checkpoint.finalization = {
            "version": 1,
            "state": "ARTIFACTS_PUBLISHED",
            "artifact_manifest_sha256": artifact_manifest_hash,
        }
        self.save()

    def mark_failed(self, error: str) -> None:
        if self._checkpoint is None:
            return

        self._checkpoint.status = "failed"
        self._checkpoint.last_error = error
        self.save()

    def is_persona_completed(self, persona_id: int) -> bool:
        if self._checkpoint is None:
            return False
        return persona_id in self._checkpoint.completed_personas

    def is_query_completed(self, query_id: str, persona_id: Optional[int] = None) -> bool:
        if self._checkpoint is None:
            return False
        if persona_id is not None:
            return query_id in self._completed_query_ids.get(str(persona_id), set())
        return query_id in self._checkpoint.current_persona_completed_queries

    def get_completed_results(self) -> Dict[int, List[Dict[str, Any]]]:
        if self._checkpoint is None:
            return {}
        if self.result_journal_only and self._uses_result_journal():
            results: Dict[str, List[Dict[str, Any]]] = {}
            latest = {}
            for persona_id, result, _order in self._iter_result_journal():
                query_id = result.get("query_id")
                if query_id is None:
                    continue
                identity = (persona_id, str(query_id))
                previous = latest.get(identity)
                if previous is None or self._result_revision(result) > self._result_revision(previous):
                    latest[identity] = result
                self._result_revisions[identity] = self._result_revision(latest[identity])
            for (persona_id, _query_id), result in latest.items():
                results.setdefault(persona_id, []).append(result)
            return {int(key): value for key, value in results.items()}
        return {
            int(k): v
            for k, v in self._checkpoint.completed_results.items()
        }

    def get_completed_memory_builds(self) -> List[Dict[str, Any]]:
        if self._checkpoint is None:
            return []
        return [
            dict(item)
            for item in self._checkpoint.completed_memory_builds
            if isinstance(item, dict)
        ]

    def get_current_persona_id(self) -> Optional[int]:
        if self._checkpoint is None:
            return None
        return self._checkpoint.current_persona_id

    def get_batch_manifest_scope(self) -> str:
        """Return the persisted batch namespace for a fresh/resumed run."""
        if self._checkpoint is None:
            return ""
        return self._checkpoint.batch_manifest_scope

    def get_resume_info(self) -> Dict[str, Any]:
        if self._checkpoint is None:
            return {}

        return {
            "checkpoint_id": self._checkpoint.checkpoint_id,
            "completed_personas": len(self._checkpoint.completed_personas),
            "total_personas": self._checkpoint.total_personas,
            "completed_queries": self._checkpoint.completed_query_count,
            "total_queries": self._checkpoint.total_queries,
            "current_persona": self._checkpoint.current_persona_id,
            "current_persona_completed_queries": len(self._checkpoint.current_persona_completed_queries),
            "current_persona_injected_sessions": len(self._checkpoint.current_persona_injected_sessions),
            "active_unit_id": self._checkpoint.active_unit_id,
            "active_session_id": self._checkpoint.active_session_id,
        }

    @_synchronized
    def write_completion_receipt(self, artifact_manifest_hash: str = "") -> Path:
        """Publish an auditable commit receipt without discarding recovery data."""
        if self._checkpoint is None:
            raise RuntimeError("Cannot write receipt without a checkpoint")
        if not artifact_manifest_hash:
            artifact_manifest_hash = str(
                (self._checkpoint.finalization or {}).get("artifact_manifest_sha256", "")
            )
        receipt = self.checkpoint_path.with_name("completion_receipt.json")
        usage_hash = (
            hashlib.sha256(self.usage_ledger_path.read_bytes()).hexdigest()
            if self.usage_ledger_path.exists() else ""
        )
        payload = {
            "schema_version": 1,
            "checkpoint_id": self._checkpoint.checkpoint_id,
            "status": self._checkpoint.status,
            "finalization": self._checkpoint.finalization,
            "result_count": self._checkpoint.completed_query_count,
            "usage_ledger_sha256": usage_hash,
            "artifact_manifest_sha256": artifact_manifest_hash,
        }
        self._write_payload_atomic(receipt, payload)
        return receipt

    @_synchronized
    def delete(self) -> None:
        # Explicit garbage collection still leaves the immutable receipt.
        if self._checkpoint is not None:
            try:
                self.write_completion_receipt()
            except OSError:
                pass
        for path in (
            self.checkpoint_path,
            self.backup_path,
            self.temporary_path,
            self.backup_path.with_name(f"{self.backup_path.name}.tmp"),
            self.result_journal_path,
            self.query_state_path,
            self.api_failure_path,
        ):
            path.unlink(missing_ok=True)
        self._checkpoint = None
        self._pending_query_writes = 0
        self._pending_journal_records = []
        self._completed_query_ids = {}
        self._usage_records = None
        self._query_states = None


def _snapshot_dataset_config(dataset_config) -> Dict[str, Any]:
    """Return only dataset settings that determine injected memory contents."""
    return {
        "dataset_name": getattr(dataset_config, "dataset_name", ""),
        "language": getattr(dataset_config, "language", ""),
        "data_root_dir": getattr(dataset_config, "data_root_dir", ""),
        "data_files": getattr(dataset_config, "data_files", {}),
        "evaluation_mode": getattr(dataset_config, "evaluation_mode", ""),
        "persona_ids": getattr(dataset_config, "persona_ids", None),
        "max_personas": getattr(dataset_config, "max_personas", None),
        "max_sessions_per_persona": getattr(
            dataset_config, "max_sessions_per_persona", None
        ),
        "evaluation_interval": getattr(dataset_config, "evaluation_interval", None),
        "inject_noise": getattr(dataset_config, "inject_noise", None),
    }


def _snapshot_model_config(model_config) -> Optional[Dict[str, Any]]:
    """Serialize model settings without changing legacy hashes for unset options."""
    if model_config is None:
        return None
    value = vars(model_config).copy()
    value.pop("batch", None)  # Transport does not change memory or answer semantics.
    value.pop("local_cache", None)
    for key in (
        "openrouter_provider",
        "openrouter_service_tier",
        "service_tier",
        "nim_thinking_enabled",
        "nim_reasoning_budget",
    ):
        if value.get(key) is None:
            value.pop(key, None)
    return value


def _snapshot_query_dataset_config(dataset_config) -> Dict[str, Any]:
    """Serialize dataset fields that determine query units and scoring."""
    return {
        "dataset_name": getattr(dataset_config, "dataset_name", ""),
        "language": getattr(dataset_config, "language", ""),
        "data_root_dir": getattr(dataset_config, "data_root_dir", ""),
        "data_files": getattr(dataset_config, "data_files", {}),
        "evaluation_mode": getattr(dataset_config, "evaluation_mode", ""),
        "persona_ids": getattr(dataset_config, "persona_ids", None),
        "max_personas": getattr(dataset_config, "max_personas", None),
        "max_sessions_per_persona": getattr(
            dataset_config, "max_sessions_per_persona", None
        ),
        "inject_noise": getattr(dataset_config, "inject_noise", None),
        "query_types": [
            vars(item) for item in getattr(dataset_config, "query_types", [])
        ],
    }


def _snapshot_evaluation_selection(dataset_config) -> Dict[str, Any]:
    """Serialize the config-owned controls that choose evaluation queries."""
    raw_config = getattr(dataset_config, "raw_config", {}) or {}
    evaluation = raw_config.get("evaluation", {}) if isinstance(raw_config, dict) else {}
    if not isinstance(evaluation, dict):
        evaluation = {}
    return {
        **({"evidence_budget_tokens": evaluation["evidence_budget_tokens"]}
           if "evidence_budget_tokens" in evaluation else {}),
        "category_filter": evaluation.get("category_filter"),
        "sample_ids": evaluation.get("sample_ids"),
        "max_samples": evaluation.get("max_samples"),
    }


def _snapshot_embedding_config(embedding_config) -> Optional[Dict[str, Any]]:
    if embedding_config is None:
        return None
    value = vars(embedding_config).copy()
    # Credentials do not change retrieval semantics and must never affect hashes.
    value.pop("api_key", None)
    return value


def _snapshot_query_model_config(model_config) -> Optional[Dict[str, Any]]:
    """Serialize query-model settings without credentials."""
    value = _snapshot_model_config(model_config)
    if value is not None:
        value.pop("api_key", None)
    return value


def _query_memory_build_config(method_config) -> Dict[str, Any]:
    """Return build semantics required to safely read a memory snapshot.

    MemFolio snapshots encode the complete normalized build configuration,
    not merely an embedding index.  Query-only selection and answer settings
    intentionally remain outside this fingerprint.
    """
    if getattr(method_config, "method_name", "") == "memfolio":
        build_config = (
            method_config.snapshot_build_config()
            if hasattr(method_config, "snapshot_build_config")
            else getattr(method_config, "agent_params", {})
        )
        return {key: build_config[key] for key in sorted(build_config)}
    return {}


def compute_memory_query_compatibility_hash(method_config, dataset_config) -> str:
    """Hash only settings required to consume an existing memory snapshot."""
    try:
        dataset = _snapshot_dataset_config(dataset_config)
        if getattr(method_config, "method_name", "") == "memfolio":
            # Persona selection controls which independent contexts are queried;
            # it does not change the serialized MemFolio snapshot format.
            dataset.pop("persona_ids", None)
        content = json.dumps(fingerprint_config({
            "method_name": getattr(method_config, "method_name", ""),
            "method_type": getattr(method_config, "method_type", ""),
            "embedding": _snapshot_embedding_config(
                getattr(method_config, "embedding", None)
            ),
            "query_memory_build_config": _query_memory_build_config(method_config),
            "dataset": dataset,
        }), sort_keys=True, default=str)
        return hashlib.md5(content.encode()).hexdigest()[:16]
    except Exception:
        return ""


def compute_memory_query_reindex_compatibility_hash(
    method_config,
    dataset_config,
) -> str:
    """Hash snapshot-reader invariants while excluding embedding identity."""
    try:
        content = json.dumps(fingerprint_config({
            "method_name": getattr(method_config, "method_name", ""),
            "method_type": getattr(method_config, "method_type", ""),
            "query_memory_build_config": (
                _query_memory_build_config(method_config)
                if getattr(method_config, "method_name", "") == "memfolio"
                else {}
            ),
            "dataset": _snapshot_dataset_config(dataset_config),
        }), sort_keys=True, default=str)
        return hashlib.md5(content.encode()).hexdigest()[:16]
    except Exception:
        return ""


def compute_build_config_hash(method_config, dataset_config) -> str:
    """Hash only settings that can change a serialized memory snapshot."""
    try:
        embedding = getattr(method_config, "embedding", None)
        memorize_model = getattr(method_config, "memorize_model", None)
        build_config = (
            method_config.snapshot_build_config()
            if hasattr(method_config, "snapshot_build_config")
            else getattr(method_config, "agent_params", {})
        )
        build_semantic_version = None
        if getattr(method_config, "method_name", "") == "memfolio":
            # MemFolio semantic fixes invalidate pre-fix scientific builds;
            # keep this separate from execution settings such as worker count.
            from methods.memfolio.store import MemFolioStore
            build_semantic_version = build_config.get(
                "memfolio_semantic_version",
                MemFolioStore.SEMANTIC_VERSION,
            )
        content = json.dumps(fingerprint_config({
            "method_name": getattr(method_config, "method_name", ""),
            "method_type": getattr(method_config, "method_type", ""),
            "embedding": vars(embedding) if embedding is not None else None,
            "memorize_model": _snapshot_model_config(memorize_model),
            "build_config": build_config,
            "semantic_version": build_semantic_version,
            "dataset": _snapshot_dataset_config(dataset_config),
        }), sort_keys=True, default=str)
        return hashlib.md5(content.encode()).hexdigest()[:16]
    except Exception:
        return ""


def compute_judge_config_hash(judge_config) -> str:
    """Fingerprint effective scoring semantics without secrets or transport policy."""
    from src.config import judge_configuration_snapshot
    snapshot = (dict(judge_config) if isinstance(judge_config, dict)
                else judge_configuration_snapshot(judge_config))
    snapshot.pop("batch", None)
    snapshot.pop("local_cache", None)
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True, default=str).encode()).hexdigest()


def judge_refresh_configs_compatible(payload, method_config, dataset_config, stage) -> bool:
    """Prove compatibility from stored effective configs, ignoring only the judge."""
    from src.config import method_config_from_snapshot, dataset_config_from_snapshot
    if getattr(dataset_config, "dataset_name", "").lower() != "medmemorybench" or stage not in {"all", "query"}:
        return False
    try:
        stored_method = method_config_from_snapshot(payload["method_config"])
        stored_dataset = dataset_config_from_snapshot(payload["dataset_config"])
        for old_model, new_model in (
            (stored_method.model, method_config.model),
            (stored_method.memorize_model or stored_method.model,
             method_config.memorize_model or method_config.model),
        ):
            if old_model.batch != new_model.batch:
                return False
        core = compute_query_config_hash(stored_method, stored_dataset, include_judge=False)
        if not core or core != compute_query_config_hash(method_config, dataset_config, include_judge=False):
            return False
        if stage == "all":
            build = compute_build_config_hash(stored_method, stored_dataset)
            if not build or build != compute_build_config_hash(method_config, dataset_config):
                return False
        return isinstance(payload.get("judge_configuration"), dict)
    except (KeyError, TypeError, ValueError):
        return False


def compute_query_config_hash(
    method_config,
    dataset_config,
    *,
    include_judge: bool = True,
    judge_configuration: Optional[Dict[str, Any]] = None,
    _include_legacy_memfolio_controls: bool = False,
) -> str:
    """Hash the effective method/query configuration for query artifacts."""
    try:
        judge_config = None
        if include_judge and getattr(dataset_config, "dataset_name", "").lower() == "medmemorybench":
            from src.config import (get_api_config, resolve_judge_model_config,
                                    judge_configuration_snapshot)
            judge_config = dict(judge_configuration) if judge_configuration is not None else judge_configuration_snapshot(
                resolve_judge_model_config(method_config, get_api_config())
            )
            judge_config.pop("batch", None)  # Transport is not answer semantics.
            judge_config.pop("local_cache", None)
        retrieval_config = (
            method_config.query_config()
            if hasattr(method_config, "query_config")
            else {}
        )
        if (
            getattr(method_config, "method_name", "") == "memfolio"
            and not _include_legacy_memfolio_controls
        ):
            # These legacy RAM/reuse options remain in snapshots for auditability,
            # but MemFolio no longer reads them at query time.
            from src.config import MEMFOLIO_INERT_RETRIEVAL_CONFIG_KEYS
            retrieval_config = {
                key: value for key, value in retrieval_config.items()
                if key not in MEMFOLIO_INERT_RETRIEVAL_CONFIG_KEYS
            }
        query_payload = {
            "method_name": getattr(method_config, "method_name", ""),
            "method_type": getattr(method_config, "method_type", ""),
            "model": _snapshot_query_model_config(
                getattr(method_config, "model", None)
            ),
            "embedding": _snapshot_embedding_config(
                getattr(method_config, "embedding", None)
            ),
            "retrieval_config": retrieval_config,
            "query_relevant_build_config": {},
            # This changes answer construction, so query work cannot be
            # resumed across protocols. It does not affect memory snapshots.
            "prompt_protocol": getattr(dataset_config, "prompt_protocol", "type_aware"),
            "answer_grounding_mode": getattr(dataset_config, "answer_grounding_mode", "standard"),
            "dataset": _snapshot_query_dataset_config(dataset_config),
            "evaluation_selection": _snapshot_evaluation_selection(dataset_config),
        }
        if judge_config is not None:
            query_payload["judge_config"] = judge_config
        content = json.dumps(fingerprint_config(query_payload), sort_keys=True, default=str)
        return hashlib.md5(content.encode()).hexdigest()[:16]
    except Exception:
        return ""


def compute_legacy_query_config_hash(method_config, dataset_config) -> str:
    """Hash query settings as written by pre-v2 MedMemoryBench checkpoints."""
    return compute_query_config_hash(
        method_config,
        dataset_config,
        include_judge=False,
        _include_legacy_memfolio_controls=True,
    )


def compute_config_hash(method_config, dataset_config) -> str:
    """Backward-compatible alias for the memory build compatibility hash."""
    return compute_build_config_hash(method_config, dataset_config)


def derive_legacy_build_config_hash(
    manifest: Dict[str, Any],
    manifest_path: Optional[Path] = None,
) -> str:
    """Derive a build-only hash for a legacy manifest using its run snapshot."""
    explicit_hash = manifest.get("build_config_hash")
    if isinstance(explicit_hash, str) and explicit_hash:
        return explicit_hash
    if manifest_path is None:
        return str(manifest.get("config_hash") or "")

    run_config_path = Path(manifest_path).resolve().parent.parent / "run_config.json"
    if not run_config_path.exists():
        return str(manifest.get("config_hash") or "")
    try:
        run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        from src.config import method_config_from_snapshot, dataset_config_from_snapshot

        method_config = method_config_from_snapshot(run_config["method_config"])
        dataset_config = dataset_config_from_snapshot(run_config["dataset_config"])
        dataset_overrides = method_config.raw_config.get("dataset_overrides", {})
        if dataset_overrides:
            dataset_config = replace(dataset_config, **dataset_overrides)
        return compute_build_config_hash(method_config, dataset_config)
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return str(manifest.get("config_hash") or "")


def is_manifest_build_compatible(
    manifest: Dict[str, Any],
    expected_hash: str,
    manifest_path: Optional[Path] = None,
) -> bool:
    """Accept new hashes and safely derived hashes from legacy run configs."""
    if not expected_hash:
        return False
    explicit_hash = str(manifest.get("build_config_hash") or "")
    if explicit_hash:
        return explicit_hash == expected_hash
    legacy_hash = str(manifest.get("config_hash") or "")
    return bool(
        legacy_hash == expected_hash
        or derive_legacy_build_config_hash(manifest, manifest_path) == expected_hash
    )


def is_manifest_query_compatible(
    manifest: Dict[str, Any],
    method_config,
    dataset_config,
    manifest_path: Optional[Path] = None,
    *,
    allow_embedding_reindex: bool = False,
) -> bool:
    """Validate settings that affect reading and querying a memory snapshot.

    Older manifests only contain hashes that also included build settings and
    the original query model. When a run snapshot is available, recompute the
    new memory-consumer fingerprint from both configurations so those runs can
    be queried with a different LLM or changed build-only options.
    """
    expected_hash = compute_memory_query_compatibility_hash(
        method_config, dataset_config
    )
    if not expected_hash:
        return False

    if manifest_path is not None:
        run_config_path = Path(manifest_path).resolve().parent.parent / "run_config.json"
        try:
            run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
            stored_method = run_config.get("method_config")
            stored_dataset = run_config.get("dataset_config")
            if (
                isinstance(stored_method, dict)
                and isinstance(stored_dataset, dict)
                and isinstance(stored_method.get("raw_config"), dict)
                and isinstance(stored_dataset.get("raw_config"), dict)
            ):
                from src.config import method_config_from_snapshot, dataset_config_from_snapshot

                if normalize_method_name(stored_method.get("method_name")) == "memfolio":
                    # Older run configs mistakenly redacted this numeric
                    # retrieval budget because its key contains "session_token".
                    raw_config = dict(stored_method["raw_config"])
                    retrieval_config = dict(raw_config.get("retrieval_config") or {})
                    if retrieval_config.get("raw_evidence_per_session_token_budget") == "<redacted>":
                        retrieval_config["raw_evidence_per_session_token_budget"] = 0
                        raw_config["retrieval_config"] = retrieval_config
                        stored_method = {**stored_method, "raw_config": raw_config}

                stored_method_config = method_config_from_snapshot(stored_method)
                stored_dataset_config = dataset_config_from_snapshot(stored_dataset)
                query_match = (
                    compute_memory_query_compatibility_hash(
                        stored_method_config, stored_dataset_config
                    )
                    == expected_hash
                )
                if query_match:
                    return True
                if allow_embedding_reindex:
                    stored_reindex_hash = (
                        compute_memory_query_reindex_compatibility_hash(
                            stored_method_config,
                            stored_dataset_config,
                        )
                    )
                    expected_reindex_hash = (
                        compute_memory_query_reindex_compatibility_hash(
                            method_config,
                            dataset_config,
                        )
                    )
                    if stored_reindex_hash and stored_reindex_hash == expected_reindex_hash:
                        return True
                # Test/legacy manifests without retrieval metadata predate the
                # stage-specific contract; retain their build-hash behavior.
                if manifest.get("retrieval_config_hash") or manifest.get(
                    "retrieval_compatibility_hash"
                ):
                    return False
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass

    # Minimal/legacy manifests may not have a complete run_config snapshot. In
    # that case retain the historical build-hash check as a conservative
    # fallback; complete snapshots use the stage-specific comparison above.
    return str(manifest.get("retrieval_compatibility_hash") or "") == expected_hash or (
        str(manifest.get("build_config_hash") or manifest.get("config_hash") or "")
        == compute_build_config_hash(method_config, dataset_config)
    )
