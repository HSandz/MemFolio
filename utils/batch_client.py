"""Provider selection and lifecycle logging for offline batch transports."""

import hashlib
import re
from pathlib import Path
from typing import Any, Callable, Optional

from utils.llm_client import OpenAIClient, OpenRouterClient
from utils.openai_batch import OpenAICompatibleBatchClient
from utils.openrouter_batch import OpenRouterBatchClient
from utils.vertex_batch import VertexBatchClient


def _default_batch_progress(message: str) -> None:
    """Keep a batch run observable when a caller has no evaluator logger."""
    print(message, flush=True)


def scoped_batch_stage(stage: str, context_id: Any, mode: str = "sequential") -> str:
    """Name a durable stage for one context while retaining combined names."""
    if mode != "sequential":
        return stage
    value = str(context_id)
    label = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-_")[:32]
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{stage}-{label or 'context'}-{digest}"


def create_batch_client(
    client: Any,
    *,
    gcs_uri: Optional[str],
    manifest_path: Path,
    wait: bool,
    config_hash: str = "",
    poll_interval: int = 30,
    progress_callback: Optional[Callable[[str], None]] = None,
    vertex_batch_class=VertexBatchClient,
):
    """Create the batch transport matching an existing managed LLM client.

    Transports report submission, polling, collection, and completion through
    one callback. Evaluators supply their run logger; the fallback prevents a
    method-specific caller from accidentally running an unobservable batch.
    """
    progress_callback = progress_callback or _default_batch_progress
    if isinstance(client, OpenRouterClient):
        return OpenRouterBatchClient.from_openrouter_client(
            client,
            manifest_path=manifest_path,
            wait=wait,
            config_hash=config_hash,
            poll_interval=poll_interval,
            progress_callback=progress_callback,
        )
    if isinstance(client, OpenAIClient):
        return OpenAICompatibleBatchClient.from_openai_client(
            client,
            manifest_path=manifest_path,
            wait=wait,
            config_hash=config_hash,
            poll_interval=poll_interval,
            progress_callback=progress_callback,
        )
    return vertex_batch_class.from_gemini_client(
        client,
        gcs_uri=gcs_uri,
        manifest_path=manifest_path,
        wait=wait,
        config_hash=config_hash,
        poll_interval=poll_interval,
        progress_callback=progress_callback,
    )


__all__ = ["create_batch_client"]
