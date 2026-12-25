"""Dataset-aware embedding selection at the adapter boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.config import EmbeddingConfig


@dataclass(frozen=True)
class ResolvedEmbedding:
    provider: str
    model: str
    model_path: Optional[str]
    dim: Optional[int]
    api_key: Optional[str]
    base_url: Optional[str]


# LoCoMo is English.  These are the matching BGE checkpoint and its published
# sentence embedding size; the model is still allowed to report its own size at
# runtime, but vector stores must never be configured with the zh checkpoint.
_LOCOMO_REPLACEMENTS = {
    "bge-small-zh-v1.5": "BAAI/bge-small-en-v1.5",
}

# Published sentence-vector dimensions.  In particular, the superficially
# corresponding small checkpoints are different: zh is 512d and en is 384d.
_KNOWN_MODEL_DIMS = {
    "bge-small-zh-v1.5": 512,
    "bge-small-en-v1.5": 384,
    "bge-base-zh-v1.5": 768,
    "bge-base-en-v1.5": 768,
    "bge-large-zh-v1.5": 1024,
    "bge-large-en-v1.5": 1024,
    "bge-m3": 1024,
}


def resolve_embedding_for_dataset(
    embedding: Optional[EmbeddingConfig], dataset_name: str,
) -> Optional[ResolvedEmbedding]:
    """Return the embedding configuration effective for one dataset.

    Existing method YAML remains the MedMemoryBench default.  A LoCoMo run
    transparently replaces only known Chinese-only defaults with the matching
    English checkpoint.  Explicit non-Chinese models (including multilingual
    models) are retained unchanged.
    """
    if embedding is None:
        return None

    model = embedding.model
    model_path = embedding.model_path
    dim = embedding.dim
    if dataset_name.lower() == "locomo":
        normalized = model.lower().rstrip("/").split("/")[-1]
        replacement = _LOCOMO_REPLACEMENTS.get(normalized)
        if replacement:
            model = replacement
            # A path equal to the configured hub identifier is not a local
            # artifact; replace it too so SentenceTransformer resolves en.
            if model_path is None or model_path.lower().endswith(normalized):
                model_path = model

    normalized = model.lower().rstrip("/").split("/")[-1]
    if normalized in _KNOWN_MODEL_DIMS:
        # Prefer the model's published dimension over stale YAML values.
        dim = _KNOWN_MODEL_DIMS[normalized]

    return ResolvedEmbedding(
        provider=embedding.provider,
        model=model,
        model_path=model_path,
        dim=dim,
        api_key=embedding.api_key,
        base_url=embedding.base_url,
    )
