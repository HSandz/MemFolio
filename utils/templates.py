"""Prompt template management module."""

from typing import Dict, Optional
import hashlib
import json
import re

from .prompts_memorize import MEMORIZE_TEMPLATES
from .prompts_qa import NEUTRAL_QUERY_SYSTEM_PROMPTS, QA_TEMPLATES
from .prompts_judge import JUDGE_TEMPLATES


def _remove_top_level_judge_reason(template: str) -> str:
    """Remove only the top-level reason key from the requested judge JSON."""
    template = re.sub(
        r'(\{\{"is_correct": true/false), "reason": "[^"\n]*"\}\}',
        r'\1}}',
        template,
    )
    return re.sub(
        r'(?m)^([ \t]*"is_correct": true/false),\n[ \t]*"reason": "[^"\n]*"$',
        r'\1',
        template,
    )


SYSTEM_MESSAGES: Dict[str, str] = {
    "medmemorybench": "You are your patient's personalized medical assistant, able to accurately memorize their complete medical history. Please make an inference reply based on the patient information in your memory, use a friendly and professional tone, answer directly, and avoid lengthy explanations and clichés.",
    "medmemorybench_en": "You are the patient's personalized medical assistant, capable of accurately memorizing the patient's complete medical history. Please reason and respond based on patient information in memory, maintaining a warm yet professional tone, answering directly, and avoiding lengthy explanations and boilerplate.",
}

METHOD_TYPE_MAPPING: Dict[str, str] = {"memfolio": "agentic", "event_state": "agentic"}

MEMORY_SOURCE_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "medmemorybench": {
        "rag": "Retrieved related conversation records",
        "agentic": "Relevant information in the memory bank",
    },
    "medmemorybench_en": {
        "rag": "the retrieved relevant dialogue records",
        "agentic": "the relevant information from the memory store",
    },
}

NEUTRAL_MEMORY_SOURCE_DESCRIPTIONS: Dict[str, str] = {
    "medmemorybench": "相关的记忆信息",
    "medmemorybench_en": "Relevant remembered information",
}


class PromptManager:
    def __init__(self, dataset: str, method: str = None, language: str = "zh"):
        self.dataset = dataset.lower()
        self.method = method.lower() if method else None
        self.language = language.lower()
        self.method_type = METHOD_TYPE_MAPPING.get(self.method, "rag") if self.method else None

        # Determine the effective dataset key for template lookup
        # When dataset is "medmemorybench" and language is "en", use "medmemorybench_en" prefix
        if self.dataset == "medmemorybench" and self.language == "en":
            self._template_prefix = "medmemorybench_en"
        else:
            self._template_prefix = self.dataset

    def get_system_message(self) -> str:
        return SYSTEM_MESSAGES.get(self._template_prefix, "")

    def get_query_system_prompt(self, prompt_protocol: str = "type_aware") -> Optional[str]:
        """Return the neutral answer contract without consulting query metadata."""
        if prompt_protocol not in {"type_aware", "neutral"}:
            raise ValueError(
                "prompt_protocol must be one of neutral, type_aware; "
                f"got {prompt_protocol!r}"
            )
        if prompt_protocol == "type_aware":
            return None
        prompt = NEUTRAL_QUERY_SYSTEM_PROMPTS.get(self._template_prefix)
        if prompt is None:
            prompt = NEUTRAL_QUERY_SYSTEM_PROMPTS.get(self.dataset)
        if prompt is None:
            raise ValueError(f"No neutral query system prompt found for {self.dataset}")
        return prompt

    def format_memorize(self, context: str, timestamp: Optional[str] = None) -> str:
        key = f"{self._template_prefix}_{self.method_type}_memorize"
        template = MEMORIZE_TEMPLATES.get(key)

        if not template:
            # Fallback to base dataset key (without language suffix)
            key = f"{self.dataset}_{self.method_type}_memorize"
            template = MEMORIZE_TEMPLATES.get(key)

        if not template:
            return context

        params = {"context": context}
        if timestamp and "{timestamp}" in template:
            params["timestamp"] = timestamp

        return template.format(**params)

    def format_query(
        self,
        question: str,
        query_type: Optional[str] = None,
        prompt_protocol: str = "type_aware",
    ) -> str:
        """Format an answer-facing query without changing retrieval inputs."""
        if prompt_protocol not in {"type_aware", "neutral"}:
            raise ValueError(
                "prompt_protocol must be one of neutral, type_aware; "
                f"got {prompt_protocol!r}"
            )

        if prompt_protocol == "neutral":
            key = f"{self._template_prefix}_neutral_qa"
            template = QA_TEMPLATES.get(key)
            if not template:
                key = f"{self.dataset}_neutral_qa"
                template = QA_TEMPLATES.get(key)
            if not template:
                raise ValueError(f"No neutral QA template found for {self.dataset}")
            return template.format(
                question=question,
                memory_source=self._memory_source_description(prompt_protocol="neutral"),
            )

        key = f"{self._template_prefix}_{query_type}_qa"
        template = QA_TEMPLATES.get(key)

        if not template:
            # Fallback to base dataset key
            key = f"{self.dataset}_{query_type}_qa"
            template = QA_TEMPLATES.get(key)

        if not template:
            key = f"{self._template_prefix}_default_qa"
            template = QA_TEMPLATES.get(key)

        if not template:
            key = f"{self.dataset}_default_qa"
            template = QA_TEMPLATES.get(key, "Question: {question}\n\nAnswer:")

        return template.format(
            question=question,
            memory_source=self._memory_source_description(prompt_protocol="type_aware"),
        )

    def answer_contract_template(
        self, query_type: Optional[str], prompt_protocol: str = "type_aware"
    ) -> tuple[str, str]:
        """Return the stable answer-template variant without query data.

        The returned template intentionally retains placeholders.  It is the
        evaluator-owned answer contract, whereas questions and retrieved memory
        are runtime data and must never affect its identity.
        """
        if prompt_protocol == "neutral":
            key = f"{self._template_prefix}_neutral_qa"
            return key, QA_TEMPLATES.get(key, QA_TEMPLATES[f"{self.dataset}_neutral_qa"])
        for key in (
            f"{self._template_prefix}_{query_type}_qa",
            f"{self.dataset}_{query_type}_qa",
            f"{self._template_prefix}_default_qa",
            f"{self.dataset}_default_qa",
        ):
            if key in QA_TEMPLATES:
                return key, QA_TEMPLATES[key]
        return "fallback", "Question: {question}\n\nAnswer:"

    def _memory_source_description(self, prompt_protocol: str = "type_aware") -> str:
        if prompt_protocol == "neutral":
            return NEUTRAL_MEMORY_SOURCE_DESCRIPTIONS.get(
                self._template_prefix,
                NEUTRAL_MEMORY_SOURCE_DESCRIPTIONS.get(
                    self.dataset,
                    "相关的记忆信息" if self.language.startswith("zh") else "Relevant remembered information",
                ),
            )
        return MEMORY_SOURCE_DESCRIPTIONS.get(self._template_prefix, {}).get(
            self.method_type, MEMORY_SOURCE_DESCRIPTIONS.get(self.dataset, {}).get(
                self.method_type, "the relevant memories"
            )
        )

    def format_judge(
        self,
        query_type: str,
        question: str,
        model_output: str,
        expected_answer: str,
        explanation: str = "",
        include_reason: bool = True,
        **kwargs
    ) -> str:
        key = f"{self._template_prefix}_{query_type}_judge"
        template = JUDGE_TEMPLATES.get(key)

        if not template:
            # Fallback to base dataset key
            key = f"{self.dataset}_{query_type}_judge"
            template = JUDGE_TEMPLATES.get(key)

        if not template:
            raise ValueError(f"No judge template found: {self._template_prefix}_{query_type}_judge or {self.dataset}_{query_type}_judge")

        if not include_reason:
            template = _remove_top_level_judge_reason(template)

        params = {
            "question": question,
            "model_output": model_output,
            "expected_answer": expected_answer,
            "explanation": explanation,
        }
        params.update(kwargs)

        placeholders = re.findall(r'\{(\w+)\}', template)
        for ph in placeholders:
            if ph not in params:
                params[ph] = ""

        formatted = template.format(**params)
        prefix = (
            "[SCIENTIFIC BENCHMARK EVALUATION CONTEXT]\n"
            "You are an AI benchmark evaluation referee assessing an NLP memory model on synthetic conversational benchmark data for scientific research purposes. "
            "This evaluation is strictly academic and does not involve real patients, clinical diagnosis, or medical advice.\n\n"
        )
        if not formatted.startswith("[SCIENTIFIC BENCHMARK EVALUATION CONTEXT]"):
            formatted = f"{prefix}{formatted}"
        return formatted

    def has_judge_template(self, query_type: str) -> bool:
        key = f"{self._template_prefix}_{query_type}_judge"
        if key in JUDGE_TEMPLATES:
            return True
        # Fallback check
        key = f"{self.dataset}_{query_type}_judge"
        return key in JUDGE_TEMPLATES


def effective_prompt_contract_sha256(
    *, system_instruction: str, template_key: str, template: str, prompt_protocol: str
) -> str:
    """Hash stable answer instructions, excluding question and retrieved context."""
    payload = {
        "version": 1,
        "system_instruction": system_instruction,
        "template_key": template_key,
        "template": template,
        "prompt_protocol": prompt_protocol,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def get_prompt_manager(dataset: str, method: str = None, language: str = "zh") -> PromptManager:
    return PromptManager(dataset, method, language)


# Backward compatibility
class TemplateManager(PromptManager):
    def get_memorize_template(self, with_timestamp: bool = False) -> str:
        key = f"{self.dataset}_{self.method_type}_memorize"
        return MEMORIZE_TEMPLATES.get(key, "{context}")

    def get_query_template(self, method_name: str, query_type: Optional[str] = None) -> str:
        if query_type:
            key = f"{self.dataset}_{query_type}_qa"
            template = QA_TEMPLATES.get(key)
            if template:
                return template
        key = f"{self.dataset}_default_qa"
        return QA_TEMPLATES.get(key, "Question: {question}\n\nAnswer:")


def get_template_manager(dataset_name: str) -> TemplateManager:
    return TemplateManager(dataset_name)
