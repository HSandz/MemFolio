"""Validate MemFolio ablation semantics without depending on scratch YAMLs."""

import json

import yaml

from benchmarks.medmemorybench.checkpoint import compute_build_config_hash
from scripts.validate_memfolio_layout_configs import validate
from src.config import DatasetConfig, MethodConfig


def _method_config(retrieval_config):
    return MethodConfig.from_dict({
        "method_name": "memfolio",
        "method_type": "agentic_memory",
        "query_model": {"provider": "vertex", "name": "gemini-test", "temperature": 0.0},
        "memorize_model": {"provider": "openai", "name": "gemini-test", "temperature": 0.0},
        "embedding": {"provider": "local", "model": "BAAI/bge-small-en-v1.5"},
        "build_config": {"memfolio_semantic_version": "2.12", "enable_episodes": True},
        "retrieval_config": retrieval_config,
    })


def test_memfolio_ablation_semantics_keep_build_hash_stable():
    dataset = DatasetConfig.from_dict({"dataset_name": "fixture", "evaluation": {"prompt_protocol": "type_aware"}})
    control = _method_config({
        "planner_mode": "off", "fusion_mode": "rrf", "selector_mode": "state_mmr",
        "mmr_lambda": .70, "source_diversity_bonus": 0.0,
        "turn_lexical_retrieval_enabled": True, "turn_lexical_mode": "bm25",
        "turn_sparse_unit": "sentence_chunk", "turn_lexical_retrieval_weight": 1.0,
        "episode_relevance_mode": "summary_plus_best_turn", "episode_excerpt_mode": "global",
        "temporal_query_mode": "legacy", "evidence_budget_mode": "fixed",
        "local_reranker_mode": "off", "source_coherence_start_rank": 0,
    })
    variants = [
        _method_config({**control.retrieval_config, "mmr_lambda": value})
        for value in (.75, .80, .85)
    ] + [
        _method_config({**control.retrieval_config, "turn_lexical_retrieval_weight": value})
        for value in (.75, .50, .25)
    ] + [
        _method_config({
            **control.retrieval_config, "selector_mode": "source_coherent_mmr",
            "source_coherence_max_sources": 3, "source_coherence_start_rank": start_rank,
        })
        for start_rank in (0, 4)
    ] + [
        _method_config({
            **control.retrieval_config, "episode_excerpt_mode": "soft_support_global",
            "episode_support_turn_bonus": bonus,
        })
        for bonus in (.03, .06)
    ]
    assert len({compute_build_config_hash(config, dataset) for config in [control, *variants]}) == 1
    assert all(config.build_config == control.build_config for config in variants)
    assert control.retrieval_config["source_coherence_start_rank"] == 0
    assert variants[-1].retrieval_config["episode_excerpt_mode"] == "soft_support_global"


def test_layout_matrix_validator_allows_only_layout_and_soft_support_deltas(tmp_path):
    baseline = {
        "method_name": "memfolio",
        "method_type": "agentic_memory",
        "query_model": {"provider": "vertex", "name": "gemini-test", "temperature": 0.0},
        "memorize_model": {"provider": "openai", "name": "gemini-test", "temperature": 0.0},
        "embedding": {"provider": "local", "model": "BAAI/bge-small-en-v1.5"},
        "build_config": {"memfolio_semantic_version": "2.12", "enable_episodes": True},
        "retrieval_config": {
            "planner_mode": "off", "evidence_count": 2, "candidate_count": 2,
            "answer_context_layout": "memory_first", "episode_excerpt_mode": "global",
            "episode_support_turn_bonus": .05,
        },
    }
    archive = tmp_path / "run_config.json"
    archive.write_text(json.dumps({
        "method_config": {"raw_config": baseline},
        "dataset_config": {"raw_config": {"dataset_name": "fixture", "evaluation": {"prompt_protocol": "type_aware"}}},
    }))
    paths = []
    for index, (layout, excerpt_mode, bonus) in enumerate((
        ("memory_first", "global", .05),
        ("evidence_first", "global", .05),
        ("evidence_first", "soft_support_global", .03),
    ), 1):
        config = json.loads(json.dumps(baseline))
        config["retrieval_config"]["answer_context_layout"] = layout
        config["retrieval_config"]["episode_excerpt_mode"] = excerpt_mode
        config["retrieval_config"]["episode_support_turn_bonus"] = bonus
        path = tmp_path / f"memfolio_test{index}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        paths.append(path)
    result = validate(archive, paths)
    assert len(result["build_hash"]) == 16
    assert result["pairwise_deltas"] == [
        ["retrieval_config.answer_context_layout"],
        [
            "retrieval_config.episode_excerpt_mode",
            "retrieval_config.episode_support_turn_bonus",
        ],
    ]
