"""Provenance diagnostics and verified, final delivered annotated-source coverage."""

from typing import Iterable


def evidence_recall(gold_turn_ids: Iterable[object], retrieved_turn_ids: Iterable[object]) -> dict:
    """Historical attached-ID provenance coverage, not delivered-source recall."""
    gold = list(dict.fromkeys(str(value) for value in gold_turn_ids if value is not None))
    retrieved = list(dict.fromkeys(str(value) for value in retrieved_turn_ids if value is not None))
    if not gold:
        return {"available": False, "unavailable_reason": "no gold evidence turn IDs"}
    matched = [value for value in gold if value in set(retrieved)]
    recall = len(matched) / len(gold)
    return {
        "available": True, "gold_turn_ids": gold, "retrieved_turn_ids": retrieved,
        "provenance_metric_label": "attached source IDs (diagnostic; not delivered text)",
        "provenance_gold_turn_recall": recall,
        "provenance_complete_support": float(len(matched) == len(gold)),
        "matched_turn_ids": matched, "evidence_recall_at_context_budget": recall,
        "full_evidence_chain_recall": float(len(matched) == len(gold)),
    }
