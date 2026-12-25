"""Canonical source conversion shared by every Native-Unified backend."""

from typing import Iterable

from .types import CanonicalLoCoMoConversation, CanonicalLoCoMoTurn


CANONICAL_TURN_CONTENT_VERSION = "locomo_turn_text_plus_caption_v1"


def canonical_turn_content(turn: CanonicalLoCoMoTurn) -> str:
    """Return the method-visible source text for one canonical dialogue turn.

    A caption is source content, not evaluator provenance.  Keeping this
    projection here prevents controls and adapters from accidentally seeing
    different multimodal inputs when ``include_images`` is enabled.
    """
    text = str(turn.text or "")
    caption = str(turn.blip_caption or "").strip()
    if not caption:
        return text
    return f"{text}\n\n[Image description: {caption}]"


def canonical_conversation(sample_id: str, sessions: Iterable[object], speaker_a: str, speaker_b: str) -> CanonicalLoCoMoConversation:
    """Convert parsed LoCoMo sessions without exposing QA annotations."""
    turns = []
    for session_index, session in enumerate(sessions, start=1):
        session_id = str(getattr(session, "session_id", session_index))
        timestamp = str(getattr(session, "date_time", "") or "")
        for turn_index, turn in enumerate(getattr(session, "dialogues", []), start=1):
            raw_turn_id = turn.get("dia_id") if isinstance(turn, dict) else None
            turn_id = str(raw_turn_id or f"{session_id}:{turn_index}")
            turns.append(CanonicalLoCoMoTurn(
                sample_id=str(sample_id), session_id=session_id, session_index=session_index,
                session_timestamp=timestamp, turn_id=turn_id,
                speaker=str(turn.get("speaker", "Unknown")), text=str(turn.get("text", "")),
                blip_caption=(turn.get("blip_caption") if isinstance(turn, dict) else None),
            ))
    return CanonicalLoCoMoConversation(str(sample_id), speaker_a, speaker_b, tuple(turns))
