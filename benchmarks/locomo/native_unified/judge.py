"""Common, cacheable correctness judge for Native-Unified LoCoMo."""

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from utils.llm_client import create_llm_client
from utils.llm_cache import LocalCachePreference

JUDGE_PROMPT_VERSION = "locomo_native_unified_judge_v1"


@dataclass(frozen=True)
class JudgeConfig:
    provider: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 200
    votes: int = 1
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
    include_reason: bool = True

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


def prepare_judge_messages(
    question: str,
    reference_answer: str,
    model_answer: str,
    include_reason: bool = True,
) -> List[Dict[str, str]]:
    """Build one judge contract for every memory backend and LoCoMo category."""
    output_contract = (
        '{"is_correct": true/false, "reason": "brief reason"}'
        if include_reason else '{"is_correct": true/false}'
    )
    return [{
        "role": "user",
        "content": (
            "Judge whether the model answer correctly answers the question using the reference answer. "
            "Ignore harmless formatting differences, but reject missing, contradictory, or materially different answers. "
            f"Return JSON only: {output_contract}.\n\n"
            f"Question: {question}\nReference answer: {reference_answer}\nModel answer: {model_answer}"
        ),
    }]


def judge_identity(question: str, reference_answer: str, model_answer: str, config: JudgeConfig) -> str:
    payload = {
        "question": question, "reference_answer": reference_answer,
        "model_answer": model_answer,
        "config": {
            key: value for key, value in config.__dict__.items()
            if key not in {"local_cache", "api_key", "batch"}
        },
        "prompt_version": JUDGE_PROMPT_VERSION,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class CommonJudge:
    def __init__(self, config: JudgeConfig, api_key=None, base_url=None):
        self.config = config
        self.client = create_llm_client(
            config.provider, config.model, config.temperature, config.effective_max_tokens,
            api_key=config.api_key or api_key,
            base_url=config.base_url or base_url,
            **config.client_options(),
        )

    def prepare(self, question: str, reference_answer: str, model_answer: str) -> Dict[str, Any]:
        return {
            "messages": prepare_judge_messages(
                question, reference_answer, model_answer,
                include_reason=self.config.include_reason,
            ),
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

    @staticmethod
    def parse(value: str) -> Dict[str, Any]:
        text = str(value or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            if start < 0:
                raise ValueError("Common judge did not return a JSON object")
            try:
                parsed, consumed = json.JSONDecoder().raw_decode(text[start:])
            except json.JSONDecodeError as exc:
                raise ValueError("Common judge did not return a valid JSON object") from exc
            # Some providers append an unmatched closing brace after the one
            # complete verdict. A second object or any other suffix is ambiguous.
            if text[start + consumed:].strip() not in {"", "}"}:
                raise ValueError("Common judge returned content after its JSON verdict")
        if not isinstance(parsed, dict) or not isinstance(parsed.get("is_correct"), bool):
            raise ValueError("Common judge must return a JSON object with boolean is_correct")
        return {"is_correct": parsed["is_correct"], "reason": str(parsed.get("reason", ""))}
