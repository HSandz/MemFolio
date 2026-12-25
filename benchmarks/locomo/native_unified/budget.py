"""Deterministic, order-preserving evidence packing."""

from dataclasses import replace
from typing import Callable, List, Optional, Tuple

from .types import RetrievedEvidence


def pack_evidence(
    evidence: List[RetrievedEvidence], budget_tokens: int,
    count_tokens: Callable[[str], int], truncate: Callable[[str, int], str],
    render: Optional[Callable[[List[RetrievedEvidence]], str]] = None,
) -> Tuple[List[RetrievedEvidence], int]:
    """Pack ranked evidence while charging the exact reader-visible rendering.

    ``render`` is optional for the historical standalone helper API.  Native-
    Unified always provides it, which includes headers and separators in the
    cap rather than treating them as free context.
    """
    packed: List[RetrievedEvidence] = []
    used = 0
    seen_ids = set()
    # Rendering/tokenizing every growing prefix is quadratic.  Keep a cheap
    # additive estimate while walking the ranked records, then perform exact
    # renderer checks only at the budget boundary and once for the final pack.
    # The exact repair pass preserves the historical longest-prefix behavior.
    estimated_used = 0
    rendered_costs = []
    if render:
        for index, item in enumerate(evidence, start=1):
            header = f"[Evidence {index}]\n"
            if item.visible_timestamp:
                header += f"Date: {item.visible_timestamp}\n"
            if item.visible_speaker:
                header += f"Speaker: {item.visible_speaker}\n"
            rendered_costs.append(count_tokens(header + item.text))
    for item_index, item in enumerate(evidence):
        # Only exact native transport duplicates can be removed.
        duplicate_key = item.native_id
        if duplicate_key is not None and duplicate_key in seen_ids:
            continue
        if duplicate_key is not None:
            seen_ids.add(duplicate_key)
        candidate = [*packed, item]
        estimate = estimated_used + (rendered_costs[item_index] if render else count_tokens(item.text))
        cost = estimate
        if render and estimate > budget_tokens:
            cost = count_tokens(render(candidate))
        if cost <= budget_tokens:
            packed.append(item)
            used = cost
            estimated_used = estimate
            continue
        if budget_tokens > used:
            # Find the longest token prefix whose *final rendered block* fits.
            encoded_cost = count_tokens(item.text)
            low, high, best = 1, encoded_cost, None
            while low <= high:
                middle = (low + high) // 2
                text = truncate(item.text, middle)
                partial = replace(item, text=text, metadata={**item.metadata, "truncated": True})
                partial_cost = (
                    count_tokens(render([*packed, partial]))
                    if render else used + count_tokens(text)
                )
                if text and partial_cost <= budget_tokens:
                    best = (partial, partial_cost)
                    low = middle + 1
                else:
                    high = middle - 1
            if best is not None:
                packed.append(best[0])
                used = best[1]
        break
    if render and packed:
        original_packed = list(packed)
        exact_used = count_tokens(render(packed))
        if exact_used > budget_tokens:
            # An additive estimate can differ at token boundaries.  Recover
            # the exact largest fitting prefix without rescanning every step.
            low, high, best = 0, len(packed), 0
            while low <= high:
                middle = (low + high) // 2
                candidate_cost = count_tokens(render(packed[:middle]))
                if candidate_cost <= budget_tokens:
                    best = middle
                    low = middle + 1
                else:
                    high = middle - 1
            prefix = packed[:best]
            exact_used = count_tokens(render(prefix)) if prefix else 0
            if best < len(original_packed) and budget_tokens > exact_used:
                item = original_packed[best]
                encoded_cost = count_tokens(item.text)
                low, high, truncated = 1, encoded_cost, None
                while low <= high:
                    middle = (low + high) // 2
                    text = truncate(item.text, middle)
                    partial = replace(item, text=text, metadata={**item.metadata, "truncated": True})
                    partial_cost = count_tokens(render([*prefix, partial]))
                    if text and partial_cost <= budget_tokens:
                        truncated = (partial, partial_cost)
                        low = middle + 1
                    else:
                        high = middle - 1
                if truncated is not None:
                    prefix, exact_used = [*prefix, truncated[0]], truncated[1]
            packed = prefix
        used = exact_used
    return packed, used
