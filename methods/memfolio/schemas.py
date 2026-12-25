"""Explicit, JSON-serializable records used by MemFolio Hybrid Memory."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence


EPISODE_RETRIEVAL_MAX_TURNS = 8
EPISODE_RETRIEVAL_MAX_CHARS = 4000


@dataclass
class TurnEvidence:
    turn_id: Optional[Any]
    speaker: str
    role: Optional[str]
    text: str
    timestamp: Optional[str] = None
    image_caption: Optional[str] = None
    source_session_id: Optional[Any] = None
    source_session_index: Optional[int] = None
    source_event_id: Optional[Any] = None


@dataclass
class NormalizedTurn:
    """Canonical turn form shared by extraction, storage, and provenance."""

    source_turn_id: Optional[Any]
    source_session_id: Optional[Any]
    source_session_index: Optional[int]
    source_event_id: Optional[Any]
    role: Optional[str]
    speaker: str
    canonical_speaker_id: str
    text: str
    image_caption: Optional[str]
    timestamp: Optional[str]


@dataclass
class EvidenceRef:
    episode_id: str
    source_session_id: Optional[Any] = None
    source_turn_ids: List[Any] = field(default_factory=list)
    support_type: str = "origin"


@dataclass
class Episode:
    episode_id: str
    context_id: Optional[Any]
    source_session_id: Optional[Any]
    source_session_index: Optional[int]
    source_event_id: Optional[Any]
    recorded_at: Optional[str]
    participants: List[str]
    conversation_scope: Optional[str]
    raw_text: str
    summary: str
    turn_evidence: List[TurnEvidence] = field(default_factory=list)
    # Dataset adapters may retain an authoritative human-readable record time.
    recorded_at_raw: Optional[str] = None
    # Compact, stable prompt-facing handle. The internal episode_id remains the
    # canonical key for storage, retrieval, and provenance.
    code: str = ""

    def retrieval_text(self) -> str:
        """Return an information-dense but bounded embedding representation."""
        salient = " ".join(
            f"{turn.speaker}{f' ({turn.role})' if turn.role else ''}: "
            f"{turn.text} {turn.image_caption or ''}".strip()
            for turn in select_episode_retrieval_turns(self.turn_evidence)
        )
        return f"{self.summary} {salient}".strip()[:EPISODE_RETRIEVAL_MAX_CHARS]


def select_episode_retrieval_turns(
    turns: Sequence[TurnEvidence], max_turns: int = EPISODE_RETRIEVAL_MAX_TURNS,
) -> List[TurnEvidence]:
    """Return a deterministic source-ordered sample spanning an episode."""
    limit = max(0, int(max_turns))
    if len(turns) <= limit:
        return list(turns)
    if limit == 0:
        return []
    if limit == 1:
        return [turns[0]]
    indices = {
        int(index * (len(turns) - 1) / (limit - 1))
        for index in range(limit)
    }
    return [turn for index, turn in enumerate(turns) if index in indices]


@dataclass
class Claim:
    claim_id: str
    subject: str
    subject_key: str
    predicate: str
    value: str
    qualifiers: Dict[str, Any] = field(default_factory=dict)
    polarity: str = "positive"
    modality: str = "asserted"
    persistence: str = "state"
    recorded_at: Optional[str] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None
    valid_time_text: Optional[str] = None
    status: str = "active"
    evidence: List[EvidenceRef] = field(default_factory=list)
    confidence: float = 1.0
    # Added at the end to preserve compatibility with early positional callers.
    subject_id: str = ""
    # A value-independent semantic variable used only by state compilation.
    state_slot: Optional[str] = None
    # Kept at the end so legacy positional Claim callers remain valid.
    event_time_start: Optional[str] = None
    event_time_end: Optional[str] = None
    event_time_precision: str = "unknown"
    # Compact, stable prompt-facing handle; claim_id remains the internal key.
    code: str = ""

    def semantic_text(self) -> str:
        qualifiers = ", ".join(f"{key}: {value}" for key, value in self.qualifiers.items())
        return f"Subject: {self.subject}. Subject ID: {self.subject_id or self.subject_key}. Predicate: {self.predicate}. Value: {self.value}. Qualifiers: {qualifiers}. Polarity: {self.polarity}. Modality: {self.modality}. Persistence: {self.persistence}."


@dataclass
class StateOperation:
    operation_id: str
    episode_id: str
    observation: Dict[str, Any]
    matched_claim_id: Optional[str]
    result_claim_id: Optional[str]
    operation: str
    confidence: float
    rationale: str
    recorded_at: Optional[str]
    # Operations are persisted memory records too, although never prompt data.
    code: str = ""


def to_dict(value: Any) -> Dict[str, Any]:
    return asdict(value)


def episode_from_dict(value: Dict[str, Any]) -> Episode:
    turns = [TurnEvidence(**item) for item in value.get("turn_evidence", [])]
    value = dict(value)
    value.setdefault("code", "")
    return Episode(**{**value, "turn_evidence": turns})


def claim_from_dict(value: Dict[str, Any]) -> Claim:
    evidence = [EvidenceRef(**item) for item in value.get("evidence", [])]
    value = dict(value)
    value.setdefault("subject_id", value.get("subject_key", ""))
    value.setdefault("state_slot", None)
    value.setdefault("event_time_start", None)
    value.setdefault("event_time_end", None)
    value.setdefault("event_time_precision", "unknown")
    value.setdefault("code", "")
    claim = Claim(**{**value, "evidence": evidence})
    if claim.persistence == "history":
        claim.state_slot = None
    return claim
