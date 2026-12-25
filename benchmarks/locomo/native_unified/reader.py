"""The canonical shared LoCoMo reader contract."""

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional

from utils.llm_client import create_llm_client
from utils.llm_cache import LocalCachePreference

ANSWER_PROMPT_PROFILE = "locomo_official_shared"
ANSWER_PROMPT_VERSION = "locomo_official_shared_v2"
ABSTENTION_ANSWER = "No information available"


@dataclass(frozen=True)
class ReaderConfig:
    provider: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 200
    max_completion_tokens: Optional[int] = None
    reasoning_effort: Any = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    openrouter_provider: Optional[Dict[str, Any]] = None
    openrouter_service_tier: Optional[str] = None
    service_tier: Optional[str] = None
    nim_thinking_enabled: Optional[bool] = None
    nim_reasoning_budget: Optional[int] = None
    think: Optional[bool] = None
    batch: bool = True
    local_cache: LocalCachePreference = None

    @property
    def effective_max_tokens(self) -> int:
        return self.max_completion_tokens or self.max_tokens

    def client_options(self) -> Dict[str, Any]:
        options = {"local_cache": self.local_cache}
        for key in (
            "reasoning_effort", "service_tier", "think", "nim_thinking_enabled",
            "nim_reasoning_budget",
        ):
            value = getattr(self, key)
            if value is not None:
                options[key] = value
        if self.openrouter_provider is not None:
            options["provider_routing"] = self.openrouter_provider
        return options


def prepare_reader_messages(
    question: str,
    rendered_evidence: str,
) -> List[Dict[str, str]]:
    """Build the category-blind reader request for every native method."""
    context = rendered_evidence or "No retrieved evidence was available."
    return [{
        "role": "user",
        "content": (
            f"{context}\n\n"
            "Answer using only the evidence above. Give the shortest supported answer, "
            "including every fact needed for a multi-part question. Resolve relative dates "
            "against the dates in the evidence and use an absolute date when appropriate. "
            f"If the evidence is insufficient, answer exactly {ABSTENTION_ANSWER}. "
            "Return only the answer: no explanation, citation, evidence number, Markdown, "
            "label, or introductory phrase.\n\n"
            f"Question: {question}\nAnswer:"
        ),
    }]


def normalize_answer(value: str) -> str:
    """Remove formatting wrappers without changing semantic answer text."""
    text = str(value or "").strip()
    text = re.sub(r"^```(?:\w+)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^\s*Short answer:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\*\*(.*?)\*\*$", r"\1", text, flags=re.DOTALL).strip()
    text = re.sub(r"^\*(.*?)\*$", r"\1", text, flags=re.DOTALL).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'\"', "'"}:
        text = text[1:-1].strip()
    return text


class CommonReader:
    def __init__(self, config: ReaderConfig, api_key=None, base_url=None):
        self.config = config
        self.client = create_llm_client(
            config.provider,
            config.model,
            config.temperature,
            config.effective_max_tokens,
            api_key=config.api_key or api_key,
            base_url=config.base_url or base_url,
            **config.client_options(),
        )

    def prepare(self, question: str, rendered_evidence: str) -> Dict[str, Any]:
        return {
            "messages": prepare_reader_messages(question, rendered_evidence),
            "temperature": self.config.temperature,
            "max_tokens": self.config.effective_max_tokens,
            "reasoning_effort": self.config.reasoning_effort,
        }

    def answer(self, prepared: Dict[str, Any]):
        return self.client.chat(
            prepared["messages"],
            temperature=prepared.get("temperature", self.config.temperature),
            max_tokens=prepared.get("max_tokens", self.config.effective_max_tokens),
            reasoning_effort=prepared.get("reasoning_effort"),
        )
