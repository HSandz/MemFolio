"""Public profiles, frozen query conditions and evidence budgets."""

import json
import sys
from copy import deepcopy
from dataclasses import asdict

import pytest
import yaml

import main
from benchmarks.locomo.native_unified.registry import backend_capability
from benchmarks.medmemorybench.checkpoint import (
    compute_build_config_hash,
    compute_memory_query_compatibility_hash,
    compute_query_config_hash,
)
from benchmarks.medmemorybench.dataset import MedMemoryBenchDataset
from methods.memfolio.context.rendering import fit_context
from scripts.prepare_data import medical_files
from src.agent import AgentManager
from src.config import (
    ConfigLoader,
    DatasetConfig,
    MethodConfig,
    method_config_from_snapshot,
)
from src.query_variants import ABLATIONS, EVIDENCE_COUNTS, query_variant


@pytest.mark.parametrize(
    "profile,dataset,judge",
    [
        ("memfolio_gpt-5.1", "medmemorybench", "openrouter/anthropic/claude-sonnet-4"),
        ("memfolio_qwen_medical", "medmemorybench", "anthropic/claude-sonnet-4"),
        ("memfolio_gpt4o_mini", "locomo", "openrouter/openai/gpt-4o-mini"),
        ("memfolio_qwen_locomo", "locomo", "openai/gpt-4o-mini"),
    ],
)
def test_profile_roles_and_snapshot_roundtrip(profile, dataset, judge):
    loader = ConfigLoader()
    method = loader.load_method_config(profile)
    data = loader.load_dataset_config(dataset)
    assert method.model.name == method.memorize_model.name
    assert method.judge_model.name == judge
    assert method.raw_config["native_unified"] == {
        "context_budget_tokens": 8192,
        "budgeting_tokenizer": "cl100k_base",
    }
    _, params = AgentManager.resolve_effective_init_params(method, data)
    assert params.get("evidence_budget_tokens") == (8192 if dataset == "medmemorybench" else None)
    assert params["raw_evidence_token_budget"] == 2000
    assert params["raw_evidence_window_radius"] == 1
    assert params["state_candidate_min_similarity"] == 0.45
    assert (params["evidence_count"], params["turn_evidence_count"]) == (12, 5)
    assert params["update_max_tokens"] == (12800 if "qwen" in profile else 1024)
    if "qwen" in profile:
        assert params["memory_base_url"] == params["base_url"] == "http://127.0.0.1:8000/v1"
    assert "preset" not in method.raw_config
    for flat in (
        MethodConfig.from_dict(method.raw_config),
        method_config_from_snapshot(asdict(method)),
    ):
        assert flat.build_config == method.build_config
        assert flat.retrieval_config == method.retrieval_config
        for fingerprint in (
            compute_build_config_hash,
            compute_memory_query_compatibility_hash,
            compute_query_config_hash,
        ):
            assert fingerprint(method, data)
            assert fingerprint(flat, data) == fingerprint(method, data)


def test_config_paths_overrides_and_unknown_keys(tmp_path):
    loader = ConfigLoader()
    path = tmp_path / "subset.yml"
    path.write_text("dataset_name: medmemorybench\nevaluation:\n  persona_ids: [7]\n")
    assert loader.load_dataset_config(str(path)).persona_ids == [7]
    profile = tmp_path / "local.yaml"
    raw = {
        "method_name": "memfolio",
        "preset": "memfolio-v1",
        "retrieval_config": {"evidence_count": 4},
    }
    profile.write_text(yaml.safe_dump(raw))
    config = loader.load_method_config(str(profile))
    assert config.retrieval_config["evidence_count"] == 4
    assert config.retrieval_config["raw_evidence_token_budget"] == 2000
    for key in ("evidnce_count", "context_budget_tokens"):
        raw["retrieval_config"] = {key: 512}
        profile.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match=key):
            ConfigLoader().load_method_config(str(profile))
    config.raw_config["native_unified"]["record_time_normalization_enabled"] = "false"
    with pytest.raises(ValueError, match="boolean"):
        backend_capability(config)


def test_all_retrieval_variants_change_only_query_and_keep_frozen_source():
    loader = ConfigLoader()
    method = loader.load_method_config("memfolio_gpt4o_mini")
    frozen = deepcopy(method)
    data = loader.load_dataset_config("locomo")
    hashes = {compute_query_config_hash(method, data)}
    for args in [{"ablation": a} for a in ABLATIONS] + [{"evidence_count": n} for n in EVIDENCE_COUNTS]:
        variant, delta = query_variant(method, data, **args)
        if "evidence_count" in args:
            assert delta == {"turn_evidence_count": 0, **args}
        assert variant.retrieval_config == {**method.retrieval_config, **delta}
        assert variant.raw_config["retrieval_config"] == variant.retrieval_config
        assert variant.agent_params == {**method.agent_params, **delta}
        assert compute_build_config_hash(variant, data) == compute_build_config_hash(method, data)
        hashes.add(compute_query_config_hash(variant, data))
    assert len(hashes) == 20
    assert method == frozen
    with pytest.raises(ValueError, match="LoCoMo"):
        query_variant(method, loader.load_dataset_config("medmemorybench"), ablation="topk")


@pytest.mark.parametrize(
    "args",
    [
        ["--ablation", "topk"],
        ["--stage", "query", "--memory-run", "id", "--evidence-count", "3"],
        ["--stage", "query", "--memory-run", "id", "--ablation", "topk", "-m", "other"],
        [
            "--stage",
            "query",
            "--memory-run",
            "id",
            "--ablation",
            "topk",
            "--evidence-count",
            "2",
        ],
    ],
)
def test_invalid_variant_cli(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["main.py", *args])
    with pytest.raises(SystemExit):
        main.parse_args()


def test_query_cli_uses_frozen_method(tmp_path, monkeypatch, capsys):
    loader = ConfigLoader()
    method = loader.load_method_config("memfolio_gpt4o_mini")
    data = loader.load_dataset_config("locomo")
    run = tmp_path / "runs" / "20270101_000000"
    run.mkdir(parents=True)
    (run / "run_config.json").write_text(
        json.dumps(
            {
                "format": "medmemorybench.run_config",
                "version": 2,
                "status": "complete",
                "method_config_name": "missing-profile",
                "dataset_config_name": "locomo",
                "method_config": asdict(method),
                "dataset_config": asdict(data),
            }
        )
    )
    (run / "native_unified_memory_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "build_identity": "fixture",
                "method": "memfolio",
                "snapshots": [{}],
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--stage",
            "query",
            "--memory-run",
            run.name,
            "-o",
            str(tmp_path),
            "--ablation",
            "no-structured",
            "--dry-run",
        ],
    )

    def check(config, dataset):
        assert dataset.dataset_name == "locomo"
        assert config.agent_params["retrieve_turns"]
        assert not config.agent_params["retrieve_episodes"]
        assert not config.agent_params["retrieve_claims"]
        return {}

    monkeypatch.setattr("src.preflight.dry_run_summary", check)
    assert main.main() == 0
    assert "retrieval_overrides" in capsys.readouterr().out


def test_medical_cap_changes_query_only_and_includes_separators():
    loader = ConfigLoader()
    method = loader.load_method_config("memfolio_gpt-5.1")
    data = loader.load_dataset_config("medmemorybench")
    raw = deepcopy(data.raw_config)
    raw["evaluation"]["evidence_budget_tokens"] = 7
    reduced = DatasetConfig.from_dict(raw)
    assert compute_build_config_hash(method, data) == compute_build_config_hash(method, reduced)
    assert compute_query_config_hash(method, data) != compute_query_config_hash(method, reduced)
    blocks = [{"text": "abc"}, {"text": "def"}, {"kind": "source", "text": "ghij"}]
    included, cost, details = fit_context(
        blocks,
        "system",
        "instruction",
        "question",
        90,
        10,
        len,
        lambda text, n: text[:n],
        return_block_details=True,
        evidence_budget_tokens=7,
    )
    assert included == ["abc", "gh"]
    assert cost == 7
    assert details[-1]["truncated"]
    with pytest.raises(ValueError, match="reserve"):
        fit_context(
            blocks,
            "system",
            "instruction",
            "question",
            15,
            10,
            len,
            None,
            evidence_budget_tokens=7,
        )


def test_preparation_keeps_turn_order_and_validates_checkpoints():
    common = {
        "persona_id": 1,
        "event_id": 1,
        "turn_count": 1,
        "kp_count": 0,
        "event_info": "{}",
        "knowledge_points": "[]",
        "turn": 1,
        "agent_type": "",
    }
    rows = [
        dict(common, session_id=i, role=role, content=role)
        for i in range(1, 11)
        for role in ("user", "assistant")
    ]
    query = {
        "persona_id": 1,
        "session_id": 10,
        "query_id": "q",
        "answers": '["answer"]',
        "source_key_points": "[]",
        "metadata": "{}",
    }
    (_, dialogues), (_, questions) = medical_files(rows, [query])
    assert [m["role"] for m in dialogues["sessions"][0]["messages"]] == [
        "user",
        "assistant",
    ]
    assert questions["queries"][0]["answers"] == ["answer"]
    with pytest.raises(ValueError, match="checkpoint"):
        list(medical_files(rows, [{**query, "session_id": 9}]))


def test_missing_medical_persona_or_file_fails_before_evaluation(tmp_path):
    config = {"persona_ids": [1], "inject_noise": False}
    with pytest.raises(FileNotFoundError, match="personas"):
        MedMemoryBenchDataset(tmp_path, config).load()
    (tmp_path / "persona_1").mkdir()
    with pytest.raises(FileNotFoundError, match="generated_dialogues"):
        MedMemoryBenchDataset(tmp_path, config).load()


def test_locomo_preflight_counts_annotation_gaps_without_dropping_queries(tmp_path):
    from src.preflight import dry_run_summary

    (tmp_path / "locomo10.json").write_text(
        json.dumps(
            [
                {
                    "sample_id": "synthetic",
                    "conversation": {
                        "speaker_a": "Alice",
                        "speaker_b": "Bob",
                        "session_1_date_time": "10:00 AM on 01 January, 2024",
                        "session_1": [{"dia_id": "D1:1", "speaker": "Alice", "text": "Hello"}],
                    },
                    "qa": [
                        {
                            "category": category,
                            "question": f"Question {i}",
                            "answer": "Hello",
                            "evidence": ids,
                        }
                        for i, (category, ids) in enumerate(
                            [(4, ["D1:1"]), (4, []), (4, ["D1:9"]), (2, ["D1:1"])]
                        )
                    ],
                }
            ]
        )
    )
    data = DatasetConfig.from_dict(
        {
            "dataset_name": "locomo",
            "data": {"root_dir": str(tmp_path)},
            "evaluation": {"execute_categories": [4]},
        }
    )
    result = dry_run_summary(ConfigLoader().load_method_config("memfolio_gpt4o_mini"), data)
    annotations = result["source_annotations"]
    assert result["queries"] == annotations["primary_queries"] == 3
    assert annotations["resolvable"] == 1
    assert sum(annotations["unavailable_reasons"].values()) == 2
