b"""Verified retrieval-only Native-Unified control backends."""

import json
from pathlib import Path

from utils.json_artifacts import atomic_dump_json
from utils.llm_client import get_usage_tracker
from utils.progress import progress_iter

from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..dataset import normalize_locomo_timestamp
from .base import NativeLoCoMoMemory, NativeMemoryBuildError, NativeRetrievalError, validate_retrieval_inputs
from .types import CanonicalLoCoMoConversation, NativeBuildResult, NativeRetrievalResult, RetrievedEvidence
from .canonical import canonical_turn_content


def conversation_chunks(turns, chunk_size, chunk_overlap, tokenize):
    """Window chronological tokens and keep all source turns touched by each window."""
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Invalid conversation chunk size or overlap")
    tokens = [
        (token, turn.turn_id, turn.session_id, turn.session_timestamp, turn.speaker)
        for turn in turns for token in tokenize(canonical_turn_content(turn))
    ]
    chunks = []
    for start in range(0, len(tokens), chunk_size - chunk_overlap):
        window = tokens[start:start + chunk_size]
        chunks.append({
            "text": " ".join(item[0] for item in window),
            "source_turn_ids": list(dict.fromkeys(item[1] for item in window)),
            "source_session_ids": list(dict.fromkeys(item[2] for item in window)),
            "visible_timestamp": window[0][3],
            "visible_speaker": window[0][4],
            "token_start": start,
            "token_end": start + len(window),
        })
        if start + chunk_size >= len(tokens):
            break
    return chunks


class AdapterRetrievalBackend(NativeLoCoMoMemory):
    """Bridge an adapter's retrieval preparation without invoking its answer call.

    Only ranked records cross the boundary. The common reader supplies its own
    prompt after fitting the retrieved evidence.
    """

    def __init__(self, agent, provenance, **_kwargs):
        self.agent = agent
        self.provenance = provenance
        self.conversation = None
        self._turns_by_id: Dict[str, List] = {}
        self.progress_callback = None

    @property
    def supports_snapshot(self) -> bool:
        """Expose only adapters with an explicit, durable native contract."""
        capability = getattr(self.agent, "supports_memory_snapshots", None)
        return bool(
            callable(capability)
            and capability()
            and callable(getattr(self.agent, "export_memory_state", None))
            and callable(getattr(self.agent, "import_memory_state", None))
        )

    def save_snapshot(self, path) -> None:
        if not self.supports_snapshot:
            raise NotImplementedError("This Native-Unified adapter cannot faithfully snapshot memory")
        path = Path(path)
        from benchmarks.snapshot_artifacts import publish_memory_state_embedding_artifacts
        context_id = getattr(self.conversation, "sample_id", None)
        try:
            exported = self.agent.export_memory_state(context_id=context_id)
        except TypeError:
            exported = self.agent.export_memory_state()
        binary_exporter = getattr(self.agent, "export_memory_binary_artifacts", None)
        if callable(binary_exporter):
            try:
                binary_artifacts = binary_exporter(context_id=context_id)
            except TypeError:
                binary_artifacts = binary_exporter()
            if isinstance(binary_artifacts, dict):
                if "embedding_artifacts" not in exported or not isinstance(exported["embedding_artifacts"], dict):
                    exported["embedding_artifacts"] = {}
                for name, artifact in binary_artifacts.items():
                    if isinstance(artifact, dict) and "values" in artifact:
                        if name not in exported["embedding_artifacts"]:
                            exported["embedding_artifacts"][name] = {k: v for k, v in artifact.items() if k != "values"}
                        exported["embedding_artifacts"][name]["values"] = artifact["values"]
        publish_memory_state_embedding_artifacts(exported, path)
        atomic_dump_json(path, {
            "schema_version": 1,
            "adapter_class": type(self.agent).__name__,
            "context_id": context_id,
            "native_memory_state": self._json_snapshot_value(exported),
        })

    @staticmethod
    def _json_snapshot_value(value: Any) -> Any:
        """Serialize native numeric arrays without lossy quantization."""
        if isinstance(value, dict):
            return {
                str(key): AdapterRetrievalBackend._json_snapshot_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [AdapterRetrievalBackend._json_snapshot_value(item) for item in value]
        to_list = getattr(value, "tolist", None)
        if callable(to_list):
            return AdapterRetrievalBackend._json_snapshot_value(to_list())
        item = getattr(value, "item", None)
        if callable(item):
            return item()
        return value

    def load_snapshot(self, path) -> None:
        if not self.supports_snapshot:
            raise NotImplementedError("This Native-Unified adapter cannot faithfully restore memory")
        path = Path(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Native-Unified adapter snapshot is missing or invalid") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != 1
            or payload.get("adapter_class") not in ({"MemFolioAgent", "EventStateAgent"} if type(self.agent).__name__ == "MemFolioAgent" else {type(self.agent).__name__})
            or not isinstance(payload.get("native_memory_state"), dict)
        ):
            raise ValueError("Native-Unified adapter snapshot does not match this adapter")
        state = payload["native_memory_state"]
        from benchmarks.snapshot_artifacts import load_memory_state_embedding_artifacts
        load_memory_state_embedding_artifacts(state, path)
        self.agent.import_memory_state(state)

    def bind_conversation(self, conversation) -> None:
        """Restore source lookups used to enrich native retrieval provenance."""
        self.conversation = conversation
        self._turns_by_id = {}
        for turn in conversation.turns:
            self._turns_by_id.setdefault(turn.turn_id, []).append(turn)
        self.agent.set_context_id(conversation.sample_id)

    def memory_state_digest(self) -> Optional[str]:
        import hashlib
        context_id = getattr(self.conversation, "sample_id", None) if self.conversation else None
        if hasattr(self.agent, "memory_state_digest") and callable(self.agent.memory_state_digest):
            digest = self.agent.memory_state_digest(context_id)
            if digest is not None:
                return str(digest)
        if hasattr(self.agent, "_memory") and getattr(self.agent, "_memory", None) is not None:
            try:
                user_id = getattr(self.agent, "_get_user_id", lambda: "locomo_user")()
                all_m = self.agent._memory.get_all(user_id=user_id)
                if isinstance(all_m, dict) and "results" in all_m:
                    sorted_m = sorted(
                        [{"id": str(x.get("id")), "memory": str(x.get("memory")), "hash": str(x.get("hash", ""))} for x in all_m["results"]],
                        key=lambda item: item["id"]
                    )
                    return hashlib.sha256(json.dumps(sorted_m, sort_keys=True).encode("utf-8")).hexdigest()
            except Exception:
                pass
        if self.supports_snapshot:
            try:
                exported = self.agent.export_memory_state()
                canonical = self._json_snapshot_value(exported)
                return hashlib.sha256(
                    json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
                ).hexdigest()
            except Exception:
                pass
        # Do NOT return id(instance) or a fake adapter/context_id fallback.
        # If the state cannot be deterministically represented, return None (unavailable).
        return None

    @staticmethod
    def _session_text(turns):
        timestamp = turns[0].session_timestamp if turns else ""
        lines = [f"DATE: {timestamp}", "CONVERSATION:"]
        for turn in turns:
            text = f'{turn.speaker} said, "{canonical_turn_content(turn)}"'
            lines.append(text)
        return "\n".join(lines)

    @staticmethod
    def _structured_session(conversation, session_id: str, turns: List) -> Dict[str, Any]:
        """Project canonical source turns into the adapters' LoCoMo contract.

        The native bridge must not flatten a conversation before adapters that
        support structured source ingestion see it.  This projection contains
        source data only; it intentionally has no query or benchmark labels.
        """
        first = turns[0]
        return {
            "session_id": session_id,
            "source_session_id": session_id,
            "source_session_index": first.session_index,
            "date_time": first.session_timestamp,
            "timestamp": first.session_timestamp,
            "speaker_a": conversation.speaker_a,
            "speaker_b": conversation.speaker_b,
            "dialogues": [
                {
                    "dia_id": turn.turn_id,
                    "source_turn_id": turn.turn_id,
                    "speaker": turn.speaker,
                    # Every adapter receives the same source projection as
                    # the controls.  Keep source captions out of a second
                    # adapter-only field so native formatters cannot
                    # accidentally drop or duplicate them.
                    "text": canonical_turn_content(turn),
                    "blip_caption": None,
                    "timestamp": turn.session_timestamp,
                    "source_session_id": turn.session_id,
                    "source_session_index": turn.session_index,
                }
                for turn in turns
            ],
        }

    @staticmethod
    def _record_provenance(record: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        """Read direct and nested adapter provenance without fabricating it."""
        turn_ids: List[str] = []
        session_ids: List[str] = []

        def append_unique(target: List[str], value: Any) -> None:
            if value is None:
                return
            value = str(value)
            if value not in target:
                target.append(value)

        def values(value: Any) -> List[Any]:
            if value is None:
                return []
            return list(value) if isinstance(value, (list, tuple, set)) else [value]

        def visit(value: Any) -> None:
            if not isinstance(value, dict):
                return
            for key in ("source_turn_ids", "episode_evidence_turn_ids"):
                for turn_id in values(value.get(key)):
                    append_unique(turn_ids, turn_id)
            append_unique(turn_ids, value.get("source_turn_id"))
            for key in ("source_session_ids",):
                for session_id in values(value.get(key)):
                    append_unique(session_ids, session_id)
            for key in ("source_session_id", "session_id", "source_uid"):
                append_unique(session_ids, value.get(key))
            for key in ("provenance_evidence", "all_provenance_evidence", "evidence"):
                nested = value.get(key)
                if isinstance(nested, list):
                    for item in nested:
                        visit(item)
                else:
                    visit(nested)

        visit(record)
        return turn_ids, session_ids

    def build(self, conversation):
        self.bind_conversation(conversation)
        by_session: Dict[str, List] = {}
        for turn in conversation.turns:
            by_session.setdefault(turn.session_id, []).append(turn)
        sessions = list(by_session.items())
        with progress_iter(
            self, enumerate(sessions, start=1),
            f"Memory build [context {conversation.sample_id}]", total=len(sessions),
            unit="session", enabled=getattr(self, "verbose", False),
        ) as progress_items:
            for index, (session_id, turns) in progress_items:
                if callable(self.progress_callback):
                    self.progress_callback(f"  session {index}/{len(sessions)}")
                structured_session = self._structured_session(
                    conversation, session_id, turns
                )
                # Both projections contain only source dialogue and session metadata.
                try:
                    build_result = self.agent.memorize(
                        self._session_text(turns),
                        memory_sessions=[structured_session],
                        memory_items=structured_session["dialogues"],
                        source_session_id=session_id,
                        source_session_index=turns[0].session_index,
                        timestamp=structured_session["timestamp"],
                        is_last_session=index == len(sessions),
                        context_id=conversation.sample_id,
                    )
                except Exception as exc:
                    raise NativeMemoryBuildError(type(self.agent).__name__, conversation.sample_id, session_id, type(exc).__name__) from exc
                if build_result is not None:
                    # Adapters use both MemoryBuildResult objects and legacy dict
                    # reports. Treat either explicit failure form as fatal: a
                    # partially built native store is not a retrieval miss.
                    if isinstance(build_result, Mapping):
                        success = build_result.get("success", True)
                        failures = build_result.get("failures") or build_result.get("errors")
                        summary = build_result.get("action") or build_result.get("error")
                    else:
                        success = getattr(build_result, "success", True)
                        failures = getattr(build_result, "failures", None) or getattr(build_result, "errors", None)
                        summary = getattr(build_result, "action", None) or getattr(build_result, "error", None)
                        extra = getattr(build_result, "extra", {})
                    if isinstance(build_result, Mapping):
                        extra = build_result.get("extra", {})
                    # Several native adapters return a successful aggregate after
                    # retaining some failed sub-builds for interactive use. That
                    # is not a complete scientific memory build: fail closed
                    # before any query can treat its partial store as valid.
                    if isinstance(extra, Mapping) and int(extra.get("failed_chunks", 0) or 0) > 0:
                        failures = failures or f"{extra['failed_chunks']} native build chunk(s) failed"
                    if success is False or failures:
                        detail = str(summary or "native adapter reported an incomplete build")
                        raise NativeMemoryBuildError(
                            type(self.agent).__name__, conversation.sample_id, session_id, detail,
                        )
        # Source-turn count is not a native memory count. Only report an
        # adapter-provided count when it explicitly exposes one.
        native_count = getattr(self.agent, "native_memory_item_count", None)
        return NativeBuildResult(native_count, {"native_memory_item_count_available": native_count is not None})

    def retrieve(self, question: str, **kwargs):
        validate_retrieval_inputs(kwargs)
        try:
            if hasattr(self.agent, "retrieve_native_evidence"):
                native_records = self.agent.retrieve_native_evidence(question)
                prepared = {"retrieved_memories": native_records}
                preparation = "adapter_retrieve_native_evidence"
            else:
                prepared = self.agent.prepare_batch_query(question, raw_question=question)
                preparation = "adapter_prepare_batch_query"
            if not isinstance(prepared, dict):
                raise ValueError("invalid retrieval result")
            return self._records_from_prepared(prepared, preparation)
        except Exception as exc:
            raise NativeRetrievalError(type(self.agent).__name__, getattr(self.conversation, "sample_id", None), type(exc).__name__) from exc

    def _records_from_prepared(self, prepared: Dict[str, Any], preparation: str) -> NativeRetrievalResult:
        native_records = prepared.get("native_evidence")
        if native_records is None:
            native_records = prepared.get("retrieved_memories")
        if not isinstance(native_records, (list, tuple)):
            raise ValueError("native retrieval records must be a list")
        records = []
        for rank, record in enumerate(native_records, start=1):
            if not isinstance(record, dict):
                raise ValueError("native retrieval record must be an object")
            text = str(record.get("text") or record.get("memory") or record.get("content") or record.get("original_memory") or "").strip()
            if not text:
                raise ValueError("native retrieval record has no evidence text")
            source_turn_ids, source_session_ids = self._record_provenance(record)
            if self._turns_by_id and any(len(self._turns_by_id.get(turn_id, [])) != 1 for turn_id in source_turn_ids):
                raise ValueError("native evidence cites an unknown or ambiguous source turn")
            source_turns = [
                candidates[0]
                for turn_id in source_turn_ids
                if len(candidates := self._turns_by_id.get(turn_id, [])) == 1
            ]
            for turn in source_turns:
                if turn.session_id not in source_session_ids:
                    source_session_ids.append(turn.session_id)
            metadata = {
                key: value for key, value in record.items()
                if key not in {"text", "memory", "content", "type", "native_id", "native_type", "native_rank", "metadata"}
            }
            if isinstance(record.get("metadata"), dict):
                metadata.update(record["metadata"])
            records.append(RetrievedEvidence(
                text=text,
                native_id=str(record.get("native_id", record.get("memory_id", record.get("id")))) if record.get("native_id", record.get("memory_id", record.get("id"))) is not None else None,
                native_type=record.get("native_type", record.get("type")), native_rank=int(record.get("native_rank", record.get("rank", rank))),
                score=record.get("score"), source_turn_ids=[str(value) for value in source_turn_ids],
                source_session_ids=[str(value) for value in source_session_ids],
                # Provenance is evaluator-only. Only explicit native fields
                # named visible_* can change the benchmark-owned reader input.
                visible_timestamp=record.get("visible_timestamp"),
                visible_speaker=record.get("visible_speaker"), metadata=metadata,
            ))
        return NativeRetrievalResult(records, {"native_preparation": preparation, "native_retrieved_count": len(records)})

    def reset(self):
        self.conversation = None
        self._turns_by_id = {}
        self.agent.reset()


class MemFolioRetrievalBackend(AdapterRetrievalBackend):
    """Stop MemFolio after native retrieval, never after answer generation."""

    RECORD_TIME_PROJECTION_VERSION = "locomo_iso_record_time_v1"

    def __init__(self, agent, provenance, *, normalize_time=True, **kwargs):
        super().__init__(agent, provenance, **kwargs)
        self.normalize_time = normalize_time

    def _structured_session(self, conversation, session_id: str, turns: List) -> Dict[str, Any]:
        """Use canonical record time while retaining the original source date."""
        session = AdapterRetrievalBackend._structured_session(conversation, session_id, turns)
        if not self.normalize_time:
            return session
        raw = session["timestamp"]
        recorded_at = normalize_locomo_timestamp(raw)
        session.update(timestamp=recorded_at, recorded_at_raw=raw)
        # MemFolio groups these items in both serial and parallel builds;
        # a top-level timestamp alone does not reach the parallel build path.
        for item in session["dialogues"]:
            item.update(timestamp=recorded_at, recorded_at_raw=raw)
        return session

    def _records_from_prepared(self, prepared, preparation):
        result = super()._records_from_prepared(prepared, preparation)
        diagnostics = dict(prepared.get("extra") or {})
        # Final block text is already saved as evidence; avoid duplicating it.
        diagnostics.pop("final_source_evidence", None)
        result.metadata["method_retrieval"] = diagnostics
        return result

    def build(self, conversation):
        if getattr(self.agent, "memfolio_workers", 1) == 1:
            return super().build(conversation)
        from methods.memfolio.subjects import normalize_scope

        self.bind_conversation(conversation)
        by_session = {}
        for turn in conversation.turns:
            by_session.setdefault(turn.session_id, []).append(turn)
        if len(by_session) < 2:
            return super().build(conversation)
        items = []
        for session_id, turns in by_session.items():
            scope = normalize_scope(self._session_text(turns))
            items.extend({**item, "conversation_scope": scope} for item in
                         self._structured_session(conversation, session_id, turns)["dialogues"])
        try:
            prepared = self.agent.prepare_memory_sessions(
                "", memory_items=items, context_id=conversation.sample_id,
            )
        except Exception as exc:
            raise NativeMemoryBuildError(
                type(self.agent).__name__, conversation.sample_id, None, type(exc).__name__,
            ) from exc
        # Preparation is independent; compilation must retain source order.
        with progress_iter(self, prepared, f"Memory commit [context {conversation.sample_id}]",
                           unit="session", enabled=getattr(self, "verbose", False)) as progress_items:
            for session in progress_items:
                session_id = session.session["source_session_id"]
                try:
                    result = self.agent.commit_prepared_memory(
                        [session], text=self._session_text(by_session[session_id]),
                        context_id=conversation.sample_id,
                    )
                    if not result.success:
                        raise RuntimeError("MemFolio commit returned an incomplete memory result")
                except Exception as exc:
                    raise NativeMemoryBuildError(
                        type(self.agent).__name__, conversation.sample_id, session_id, type(exc).__name__,
                    ) from exc
        native_count = getattr(self.agent, "native_memory_item_count", None)
        return NativeBuildResult(native_count, {"native_memory_item_count_available": native_count is not None})

    def prepare_query_compiler_gate(self, question: str):
        """Run the local compiler gate without producing an answer.

        The returned object is deliberately kept opaque to the evaluator.  It
        contains either native retrieval prepared by the gate or the exact
        provider-visible compiler request that a later batch stage must run.
        """
        validate_retrieval_inputs({})
        if getattr(self.agent, "planner_mode", "off") != "query_compiler":
            raise NativeRetrievalError(
                "memfolio", getattr(self.conversation, "sample_id", None),
                "query compiler preparation requested for a different planner mode",
            )
        try:
            return self.agent.prepare_query_compiler_gate(question, raw_question=question)
        except Exception as exc:
            raise NativeRetrievalError(
                "memfolio", getattr(self.conversation, "sample_id", None),
                type(exc).__name__,
            ) from exc

    def retrieve_from_query_compiler_gate(self, question: str, gate: Dict[str, Any], content: str | None = None):
        """Finish a previously prepared compiler gate at the evidence boundary."""
        validate_retrieval_inputs({})
        try:
            prepared = gate.get("prepared")
            if prepared is None:
                if content is None:
                    raise ValueError("missing query compiler response")
                prepared = self.agent.prepare_query_compiler_result(
                    question,
                    content,
                    raw_question=question,
                    query_compiler_gate_telemetry=gate.get("telemetry"),
                )
        except Exception as exc:
            raise NativeRetrievalError(
                "memfolio", getattr(self.conversation, "sample_id", None),
                type(exc).__name__,
            ) from exc
        return self._records_from_prepared(prepared, "memfolio_query_compiler_retrieval")

    def retrieve(self, question: str, **kwargs):
        validate_retrieval_inputs(kwargs)
        mode = getattr(self.agent, "planner_mode", "off")
        if mode == "iterative":
            raise NativeRetrievalError("memfolio", getattr(self.conversation, "sample_id", None), "iterative planner has no verified retrieval-only boundary")
        try:
            if mode == "query_compiler":
                gate = self.prepare_query_compiler_gate(question)
                prepared = gate.get("prepared")
                if prepared is None:
                    with get_usage_tracker().scope("native_query_compiler"):
                        compiler = gate["compiler"]
                        try:
                            response = self.agent._llm_client.chat(
                                compiler["messages"], temperature=compiler["temperature"],
                                max_tokens=compiler["max_tokens"], response_format=compiler.get("response_format"),
                                response_json_schema=compiler.get("response_json_schema"),
                            )
                        except TypeError:
                            response = self.agent._llm_client.chat(
                                compiler["messages"], temperature=compiler["temperature"],
                                max_tokens=compiler["max_tokens"],
                            )
                    return self.retrieve_from_query_compiler_gate(
                        question, gate, str(getattr(response, "content", "")),
                    )
                preparation = "memfolio_query_compiler_retrieval"
            else:
                prepared = self.agent.prepare_batch_query(question, raw_question=question)
                preparation = "memfolio_planner_off_retrieval"
        except Exception as exc:
            raise NativeRetrievalError("memfolio", getattr(self.conversation, "sample_id", None), type(exc).__name__) from exc
        return self._records_from_prepared(prepared, preparation)
