#!/usr/bin/env python3
"""Compare two MemFolio LoCoMo query artifacts by final visible evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            result = json.loads(line)["result"]
            rows[str(result["query_id"])] = result
    return rows


def _evidence(result: dict[str, Any]) -> tuple[set[str], set[str], bool]:
    quality = result.get("details", {}).get("locomo_retrieval_quality", {})
    visible = quality.get("answer_visible_exact_turn", {})
    if not isinstance(visible, dict):
        return set(), set(), False
    return (
        set(visible.get("gold_turn_ids", [])),
        set(visible.get("answer_visible_turn_ids", [])),
        True,
    )


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    details = result.get("details", {})
    retrieval = details.get("method_retrieval", {})
    gold, visible, available = _evidence(result)
    final_fields_available = "final_visible_immutable_turn_keys" in retrieval
    return {
        "answer": result.get("model_output"),
        "official_f1": details.get("official_f1", details.get("f1_score")),
        "category": details.get("category"),
        "gold_turn_ids": sorted(gold),
        "final_visible_gold_turn_ids": sorted(gold & visible),
        "final_visible_turn_ids": sorted(visible),
        "final_visible_evidence_available": available,
        "final_visible_representation_counts": retrieval.get("final_visible_representation_counts"),
        "final_visible_source_session_count": retrieval.get("final_visible_source_session_count"),
        "prebudget_selected_source_session_count": retrieval.get("prebudget_source_session_count"),
        "final_selected_source_session_count": retrieval.get("final_selected_source_session_count"),
        "selected_ids": retrieval.get("selected_ids", []),
        "selected_not_final_diagnostics": True,
        "new_final_visible_fields_available": final_fields_available,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    baseline, candidate = _rows(args.baseline), _rows(args.candidate)
    output = []
    for query_id in sorted(set(baseline) & set(candidate)):
        before, after = _summary(baseline[query_id]), _summary(candidate[query_id])
        added_gold = sorted(set(after["final_visible_gold_turn_ids"]) - set(before["final_visible_gold_turn_ids"]))
        before_f1, after_f1 = before["official_f1"], after["official_f1"]
        scored = isinstance(before_f1, (int, float)) and isinstance(after_f1, (int, float))
        if added_gold and scored:
            if after_f1 > before_f1:
                bucket = "candidate_adds_gold_f1_improves"
            elif after_f1 < before_f1:
                bucket = "candidate_adds_gold_f1_worsens"
            else:
                bucket = "candidate_adds_gold_f1_unchanged"
        elif before_f1 == 1.0 and not before["final_visible_gold_turn_ids"]:
            bucket = "baseline_correct_without_annotated_gold"
        else:
            continue
        output.append({
            "query_id": query_id,
            "bucket": bucket,
            "category": before["category"],
            "newly_visible_gold_turn_ids": added_gold,
            "baseline": before,
            "candidate": after,
        })
    args.output.write_text(json.dumps({
        "records": output,
        "note": (
            "Old artifacts expose evaluator-derived final visible turn IDs, but lack the new "
            "final representation/source diagnostics. Pre-budget ordering and final "
            "structured selection source-session counts are explicitly distinct."
        ),
    }, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"wrote {len(output)} disagreement records to {args.output}")


if __name__ == "__main__":
    main()
