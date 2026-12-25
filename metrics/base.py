"""Base metric classes."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional


@dataclass
class MetricResult:
    """Metric evaluation result."""
    query_id: str
    query_type: str
    score: Optional[float]
    is_correct: Optional[bool]
    model_output: str
    expected_answer: str
    question: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    memory_construction_time: float = 0.0
    query_time: float = 0.0
    retrieved_memories: List[Dict[str, Any]] = field(default_factory=list)
    retrieved_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query_type": self.query_type,
            "score": self.score,
            "is_correct": self.is_correct,
            "model_output": self.model_output,
            "expected_answer": self.expected_answer,
            "question": self.question,
            "details": self.details,
            "memory_construction_time": self.memory_construction_time,
            "query_time": self.query_time,
            "retrieved_memories": self.retrieved_memories,
            "retrieved_count": self.retrieved_count,
        }

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "MetricResult":
        """Restore every persisted scientific field, including retrieval data."""
        if not isinstance(value, dict):
            raise TypeError("MetricResult payload must be an object")
        return cls(
            query_id=value.get("query_id", ""),
            query_type=value.get("query_type", ""),
            score=value.get("score"),
            is_correct=value.get("is_correct"),
            model_output=value.get("model_output", ""),
            expected_answer=value.get("expected_answer", ""),
            question=value.get("question", ""),
            details=value.get("details", {}) or {},
            memory_construction_time=value.get("memory_construction_time", 0.0) or 0.0,
            query_time=value.get("query_time", 0.0) or 0.0,
            retrieved_memories=value.get("retrieved_memories", []) or [],
            retrieved_count=value.get("retrieved_count", 0) or 0,
        )


class BaseMetric(ABC):
    """Base class for evaluation metrics."""

    NAME = "base"

    @abstractmethod
    def compute(
        self,
        query_id: str,
        query_type: str,
        model_output: str,
        expected_answers: List[str],
        question: str = "",
        **kwargs
    ) -> MetricResult:
        pass

    @classmethod
    def get_name(cls) -> str:
        return cls.NAME
