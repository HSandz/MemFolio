"""Pure dense and score calibration helpers used by MemFolio retrieval."""

import math
from typing import Dict, List, Sequence, Tuple

from ..embeddings import cosine


def dense_rank(query: Sequence[float], vectors: Dict[str, Sequence[float]], top_k: int) -> List[Tuple[str, float]]:
    rows = [(key, cosine(query, value)) for key, value in vectors.items()]
    return sorted(rows, key=lambda item: (-item[1], item[0]))[:max(0, int(top_k))]


def dense_rank_cached(query: Sequence[float], vectors: Dict[str, Sequence[float]], top_k: int, cache: Dict[str, float] | None = None) -> List[Tuple[str, float]]:
    rows = []
    for key, value in vectors.items():
        score = cache.get(key) if cache is not None else None
        if score is None:
            score = cosine(query, value)
            if cache is not None:
                cache[key] = score
        rows.append((key, score))
    return sorted(rows, key=lambda item: (-item[1], item[0]))[:max(0, int(top_k))]


def normalize_scores(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high <= low:
        return [1.0] * len(values)
    return [(value - low) / (high - low) for value in values]


def calibrate_scores(values: Sequence[float], mode: str) -> List[float]:
    """Calibrate one query-local representation list without NaNs."""
    if not values:
        return []
    if mode == "none":
        return [float(value) for value in values]
    if mode == "minmax":
        return normalize_scores(values)
    median = sorted(values)[len(values) // 2]
    deviations = sorted(abs(value - median) for value in values)
    scale = deviations[len(deviations) // 2] * 1.4826
    if scale <= 1e-12:
        return [0.5] * len(values)
    return [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (value - median) / scale)))) for value in values]
