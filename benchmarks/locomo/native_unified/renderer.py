"""Method-neutral evidence representation for the common reader."""

from typing import Iterable

from .types import RetrievedEvidence

RENDERER_VERSION = "native_unified_evidence_renderer_v1"


def render_evidence(evidence: Iterable[RetrievedEvidence]) -> str:
    blocks = []
    for index, item in enumerate(evidence, start=1):
        lines = [f"[Evidence {index}]"]
        if item.visible_timestamp:
            lines.append(f"Date: {item.visible_timestamp}")
        if item.visible_speaker:
            lines.append(f"Speaker: {item.visible_speaker}")
        lines.append(item.text)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
