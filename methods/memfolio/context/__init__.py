"""Evidence selection, rendering, expansion, and answer-context construction."""

from .rendering import (
    SelectedClaimEvidence,
    RenderedClaimEvidence,
    evidence_identity,
    episode_turn_embedding_text,
    expand_claim_evidence,
    fit_context,
    render_claim,
    render_claim_legacy,
    render_episode,
    render_episode_evidence,
    render_selected_claim_evidence,
    select_claim_evidence,
    selected_claim_evidence_turn_keys,
    select_episode_evidence,
    select_global_episode_evidence,
    select_joint_episode_evidence,
    select_joint_episode_support_evidence,
    select_soft_support_global_episode_evidence,
    claim_evidence_turn_keys,
)
from .expansion import RawSupportRecord, _expanded_raw_evidence_blocks
from .builder import _compile_query_context

__all__ = [
    "SelectedClaimEvidence", "RenderedClaimEvidence", "RawSupportRecord",
    "evidence_identity", "episode_turn_embedding_text", "expand_claim_evidence",
    "fit_context", "render_claim", "render_claim_legacy", "render_episode",
    "render_episode_evidence", "render_selected_claim_evidence", "select_claim_evidence",
    "selected_claim_evidence_turn_keys", "select_episode_evidence",
    "select_global_episode_evidence", "select_joint_episode_evidence",
    "select_joint_episode_support_evidence", "select_soft_support_global_episode_evidence",
    "claim_evidence_turn_keys", "_expanded_raw_evidence_blocks", "_compile_query_context",
]
