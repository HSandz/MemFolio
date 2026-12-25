"""Top-level failures must reach the run log before run-config finalization."""

import json

import pytest

from src.config import DatasetConfig, MethodConfig
from src.evaluator import DATASET_EVALUATOR_REGISTRY, Evaluator


def test_top_level_worker_failure_logs_bounded_traceback_and_run_config(tmp_path, monkeypatch):
    def failing_evaluator(**_kwargs):
        raise RuntimeError("synthetic worker exception with no secret payload")

    monkeypatch.setitem(DATASET_EVALUATOR_REGISTRY, "synthetic_failure", failing_evaluator)
    evaluator = Evaluator(
        MethodConfig.from_dict({
            "method_name": "memfolio", "method_type": "agentic_memory",
            "model": {"provider": "local", "name": "unit"},
        }),
        DatasetConfig.from_dict({"dataset_name": "synthetic_failure"}),
        output_dir=tmp_path,
        verbose=False,
    )
    with pytest.raises(RuntimeError, match="synthetic worker exception"):
        evaluator.run()

    log_text = (evaluator.output_dir / "evaluation.log").read_text(encoding="utf-8")
    run_config = json.loads((evaluator.output_dir / "run_config.json").read_text(encoding="utf-8"))
    assert "RuntimeError: synthetic worker exception" in log_text
    assert "Traceback" in log_text
    assert log_text.count("Top-level evaluation failure") == 1
    assert run_config["status"] == "failed"
    assert run_config["error"] == {
        "type": "RuntimeError",
        "message": "synthetic worker exception with no secret payload",
    }
    assert "completed" not in run_config.get("error", {})
