from types import SimpleNamespace

import pytest

from benchmarks.locomo.native_unified.judge import (
    CommonJudge,
    JudgeConfig,
    judge_identity,
    prepare_judge_messages,
)
from metrics.llm_judge import LLMJudge
from src.config import (
    APIConfig,
    JudgeModelConfig,
    MethodConfig,
    judge_configuration_snapshot,
    resolve_judge_model_config,
)
from utils.templates import PromptManager


def _method_config(judge_model=None):
    config = {
        "method_name": "test",
        "method_type": "baseline",
    }
    if judge_model is not None:
        config["judge_model"] = judge_model
    return MethodConfig.from_dict(config)


def test_judge_include_reason_defaults_true_and_is_resolved_into_snapshot():
    assert JudgeModelConfig().include_reason is True
    method = _method_config({"provider": "openrouter", "include_reason": False})
    resolved = resolve_judge_model_config(method, APIConfig())

    assert method.judge_model.include_reason is False
    assert resolved.include_reason is False
    assert judge_configuration_snapshot(resolved)["include_reason"] is False

    legacy = resolve_judge_model_config(_method_config({"provider": "openrouter"}), APIConfig())
    assert legacy.include_reason is True
    assert judge_configuration_snapshot(legacy)["include_reason"] is True


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_judge_include_reason_rejects_non_boolean_values(value):
    with pytest.raises(ValueError, match="include_reason must be a boolean"):
        _method_config({"include_reason": value})

    method = SimpleNamespace(raw_config={"judge_model": {"include_reason": value}})
    with pytest.raises(ValueError, match="include_reason must be a boolean"):
        resolve_judge_model_config(method, APIConfig())


def test_medmemorybench_reasonless_prompt_changes_only_output_reason_field():
    prompts = PromptManager("medmemorybench", language="en")
    args = {
        "query_type": "state_update",
        "question": "Question?",
        "model_output": "Answer",
        "expected_answer": "Reference",
    }
    reasonful = prompts.format_judge(**args)
    reasonless = prompts.format_judge(**args, include_reason=False)
    reason_field = '{"is_correct": true/false, "reason": "brief justification, must indicate whether the model demonstrated use of patient memory"}'

    assert reason_field in reasonful
    assert reasonless == reasonful.replace(
        reason_field, '{"is_correct": true/false}', 1
    )
    configured_prompt = LLMJudge(
        judge_config=JudgeModelConfig(include_reason=False), language="en"
    ).prepare_batch_prompt("state_update", "Question?", "Answer", "Reference")["prompt"]
    assert '{"is_correct": true/false}' in configured_prompt
    lowered = reasonless.lower()
    assert '"reason":' not in lowered
    assert "do not provide a reason" not in lowered
    assert "do not explain" not in lowered
    assert "no explanation" not in lowered


def test_medmemorybench_reasonless_response_keeps_binary_score_and_empty_reason():
    judge = LLMJudge(judge_config=JudgeModelConfig(include_reason=False), language="en")
    result = judge.finalize_batch_prompt(
        {"query_type": "state_update"}, '{"is_correct": true}'
    )

    assert result == {"is_correct": True, "score": 1.0, "reason": ""}


def test_mcd_reasonless_prompt_keeps_score_fields_and_node_notes_and_score():
    judge = LLMJudge(judge_config=JudgeModelConfig(include_reason=False), language="en")
    payload = judge.prepare_batch_prompt(
        "multi_hop_clinical_deduction", "Question?", "Answer", "Reference"
    )
    prompt = payload["prompt"]

    for field in (
        '"node_validations"', '"note"', '"ncr_score"', '"crc_score"',
        '"cc_score"', '"memory_retrieval_quality"',
        '"uses_patient_specific_info"', '"is_correct"',
    ):
        assert field in prompt
    assert '    "reason":' not in prompt

    result = judge.finalize_batch_prompt(
        payload,
        '{"node_validations": [{"note": "checked"}], "ncr_score": 0.8, '
        '"crc_score": 0.6, "cc_score": 0.7, "memory_retrieval_quality": "good", '
        '"uses_patient_specific_info": true, "is_correct": true}',
    )
    assert result["score"] == pytest.approx(0.63)
    assert result["reason"] == ""
    assert result["node_validations"] == [{"note": "checked"}]


def test_locomo_optional_reason_prompt_parse_and_identity():
    reasonful = prepare_judge_messages("Q", "R", "A")
    reasonless = prepare_judge_messages("Q", "R", "A", include_reason=False)
    assert reasonful[0]["content"] == (
        "Judge whether the model answer correctly answers the question using the reference answer. "
        "Ignore harmless formatting differences, but reject missing, contradictory, or materially different answers. "
        'Return JSON only: {"is_correct": true/false, "reason": "brief reason"}.\n\n'
        "Question: Q\nReference answer: R\nModel answer: A"
    )
    assert 'Return JSON only: {"is_correct": true/false}.' in reasonless[0]["content"]
    assert '"reason":' not in reasonless[0]["content"]

    enabled = JudgeConfig("openai", "judge", include_reason=True)
    from benchmarks.locomo.native_unified.evaluator import _role_config_from_model

    resolved = resolve_judge_model_config(
        _method_config({"provider": "openai", "include_reason": False}), APIConfig()
    )
    disabled = _role_config_from_model(resolved, JudgeConfig)
    assert disabled.include_reason is False
    prepared = object.__new__(CommonJudge)
    prepared.config = disabled
    assert '"is_correct": true/false}' in prepared.prepare("Q", "R", "A")["messages"][0]["content"]

    with_reason = CommonJudge.parse('{"is_correct": true, "reason": "correct match"}')
    without_reason = CommonJudge.parse('{"is_correct": true}')
    assert with_reason["is_correct"] == without_reason["is_correct"] is True
    assert without_reason["reason"] == ""
    assert judge_identity("Q", "R", "A", enabled) != judge_identity("Q", "R", "A", disabled)
