"""Methods module - memory agent implementations."""

from .base import BaseAgent, MemoryBuildResult, AgentResponse

__all__ = [
    "BaseAgent",
    "MemoryBuildResult",
    "AgentResponse",
    "MemFolioAgent",
]


def __getattr__(name):
    """Expose the sole implementation lazily without constructing clients."""
    if name == "MemFolioAgent":
        from .memfolio_agent import MemFolioAgent
        return MemFolioAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
