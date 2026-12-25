"""Data types crossing the Native-Unified hard boundary.

These types intentionally contain source material and a visible question only.
Benchmark labels are represented by :class:`LoCoMoQuery` outside this package.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class CanonicalLoCoMoTurn:
    sample_id: str
    session_id: str
    session_index: int
    session_timestamp: str
    turn_id: str
    speaker: str
    text: str
    blip_caption: Optional[str] = None


@dataclass(frozen=True)
class CanonicalLoCoMoConversation:
    sample_id: str
    speaker_a: str
    speaker_b: str
    turns: Tuple[CanonicalLoCoMoTurn, ...]


@dataclass
class RetrievedEvidence:
    text: str
    native_id: Optional[str] = None
    native_type: Optional[str] = None
    native_rank: int = 0
    score: Optional[float] = None
    source_turn_ids: List[str] = field(default_factory=list)
    source_session_ids: List[str] = field(default_factory=list)
    # Only metadata emitted by the native retriever may cross into the reader.
    visible_timestamp: Optional[str] = None
    visible_speaker: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NativeBuildResult:
    memory_item_count: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NativeRetrievalResult:
    evidence: List[RetrievedEvidence] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
