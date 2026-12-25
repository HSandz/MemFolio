"""Native retrieval plus common-reader LoCoMo evaluation protocol."""

from .canonical import canonical_conversation
from .base import NativeMemoryBuildError, NativeRetrievalError
from .validation import validate_native_unified_run
from .types import (
    CanonicalLoCoMoConversation,
    CanonicalLoCoMoTurn,
    NativeBuildResult,
    NativeRetrievalResult,
    RetrievedEvidence,
)

PROTOCOL_NAME = "native_unified"
# v3 adds durable batch-stage telemetry and stable report paths for a resumed
# logical run. It must not reuse v2 retrieval/cache artifacts as equivalent.
PROTOCOL_VERSION = "locomo_native_unified_v3"

__all__ = [
    "CanonicalLoCoMoConversation",
    "CanonicalLoCoMoTurn",
    "NativeBuildResult",
    "NativeRetrievalResult",
    "RetrievedEvidence",
    "PROTOCOL_NAME",
    "PROTOCOL_VERSION",
    "canonical_conversation",
    "NativeMemoryBuildError",
    "NativeRetrievalError",
    "validate_native_unified_run",
]
