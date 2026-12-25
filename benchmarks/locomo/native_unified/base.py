"""Retrieval-only backend contract for Native-Unified LoCoMo."""

from abc import ABC, abstractmethod
from typing import Any, Mapping

from .types import CanonicalLoCoMoConversation, NativeBuildResult, NativeRetrievalResult


class NativeMemoryBuildError(RuntimeError):
    """A native memory write failed and must not be scored as a retrieval miss."""

    def __init__(self, method: str, context_id: str, session_id: str, summary: str):
        self.method = method
        self.context_id = context_id
        self.session_id = session_id
        self.summary = summary
        super().__init__(f"Native memory build failed for {method} context={context_id} session={session_id}: {summary}")


class NativeRetrievalError(RuntimeError):
    """A native retrieval execution failed; this is not valid empty evidence."""

    def __init__(self, method: str, context_id: str | None, summary: str):
        self.method = method
        self.context_id = context_id
        self.summary = summary
        super().__init__(f"Native retrieval failed for {method} context={context_id}: {summary}")


FORBIDDEN_RETRIEVAL_KEYS = frozenset({
    "answer", "reference_answer", "expected_answer", "expected_answers",
    "category", "evidence", "gold_evidence_ids", "judge_output",
    "correctness", "label", "explanation", "adversarial_answer",
})


def validate_retrieval_inputs(values: Mapping[str, Any]) -> None:
    """Fail closed if evaluator-only annotations reach a native backend."""
    leaked = sorted(FORBIDDEN_RETRIEVAL_KEYS.intersection(values))
    if leaked:
        raise ValueError("Native-Unified retrieval received evaluator-only fields: " + ", ".join(leaked))


class NativeLoCoMoMemory(ABC):
    """A memory system that terminates before benchmark answer generation."""

    provenance: Mapping[str, Any]
    supports_snapshot = False

    @abstractmethod
    def build(self, conversation: CanonicalLoCoMoConversation) -> NativeBuildResult:
        pass

    @abstractmethod
    def retrieve(self, question: str, **kwargs: Any) -> NativeRetrievalResult:
        validate_retrieval_inputs(kwargs)
        pass

    @abstractmethod
    def reset(self) -> None:
        pass

    def memory_state_digest(self) -> str:
        """Fingerprint the active memory contents of this backend."""
        return ""

    def save_snapshot(self, path) -> None:
        raise NotImplementedError("This Native-Unified backend cannot faithfully snapshot memory")

    def load_snapshot(self, path) -> None:
        raise NotImplementedError("This Native-Unified backend cannot faithfully restore memory")
