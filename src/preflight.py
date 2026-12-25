"""Provider-free CLI preflight using the actual benchmark loaders."""

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from benchmarks import create_dataset
from src.agent import AgentManager
from src.config import PROJECT_ROOT, get_api_config, resolve_judge_model_config


def dry_run_summary(method, dataset):
    overrides = method.raw_config.get("dataset_overrides", {})
    if overrides:
        dataset = replace(dataset, **overrides)
    AgentManager._matched_method_key(method.method_name)
    # This resolves defaults without loading embedding weights or provider clients.
    AgentManager.resolve_effective_init_params(method, dataset)
    from methods.memfolio.store import MemFolioStore

    version = method.snapshot_build_config().get(
        "memfolio_semantic_version", MemFolioStore.SEMANTIC_VERSION
    )
    if str(version) != MemFolioStore.SEMANTIC_VERSION:
        raise ValueError(
            f"Configured MemFolio semantic version {version!r} is incompatible with {MemFolioStore.SEMANTIC_VERSION!r}"
        )
    root = PROJECT_ROOT / dataset.data_root_dir
    config = {
        **dataset.raw_config.get("data", {}),
        **dataset.raw_config.get("evaluation", {}),
        "evaluation_mode": dataset.evaluation_mode,
        "persona_ids": dataset.persona_ids,
        "max_personas": dataset.max_personas,
        "max_sessions_per_persona": dataset.max_sessions_per_persona,
        "evaluation_interval": dataset.evaluation_interval,
        "inject_noise": dataset.inject_noise,
        "query_types": [qt.name for qt in dataset.query_types] or None,
    }
    if dataset.dataset_name == "medmemorybench":
        # Detect missing inputs and LFS pointers before parsing JSON.
        for persona in dataset.persona_ids or []:
            for pattern in (
                (
                    "persona_{id}/eval/generated_dialogues_with_noise.json"
                    if dataset.inject_noise
                    else "persona_{id}/eval/generated_dialogues.json"
                ),
                dataset.data_files.get("queries_pattern", "persona_{id}/eval/generated_queries.json"),
            ):
                _require_data(root / pattern.format(id=persona))
    elif dataset.dataset_name == "locomo":
        _require_data(root / config.get("data_file", "locomo10.json"))
    loaded = create_dataset(dataset.dataset_name, root, config)
    loaded.load()
    units = list(loaded.get_evaluation_units())
    if not units:
        raise ValueError(
            "Dataset loader returned no evaluation units; real-data verification is unavailable"
        )
    memory = method.memorize_model or method.model
    judge = resolve_judge_model_config(method, get_api_config())
    roles = {
        "memory": memory.name,
        "answer": method.model.name,
        "judge": judge.name,
        "embedding": method.embedding.model if method.embedding else None,
    }
    diagnostics = {}
    if dataset.dataset_name == "locomo":
        # Native-Unified effective roles are method-owned. Dataset reader/judge
        # sections are retained historical declarations, not execution overrides.
        roles["reader"] = method.model.name
        from benchmarks.locomo.native_unified.context_budget import resolve_context_budget
        from benchmarks.locomo.native_unified.registry import backend_capability

        capability = backend_capability(method)
        if capability["native_unified_support"] != "supported":
            raise ValueError(f"Unsupported LoCoMo retrieval boundary: {capability}")
        evidence_budget = resolve_context_budget(method)
        categories = config.get("execute_categories")
        if categories is not None:
            if not set(categories).issubset({1, 2, 3, 4, 5}):
                raise ValueError("LoCoMo execute_categories must be a subset of [1, 2, 3, 4, 5]")
            units = [
                replace(
                    unit,
                    queries_to_evaluate=[
                        q for q in unit.queries_to_evaluate if q.category in categories
                    ],
                )
                for unit in units
            ]
        diagnostics["source_annotations"] = _source_annotations(units)
    else:
        evidence_budget = config.get("evidence_budget_tokens")
    ids = [
        (str(u.context_id), str(u.unit_id), str(q.query_id))
        for u in units
        for q in u.queries_to_evaluate
    ]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate evaluation query identity")
    eligible_hash = hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()
    return {
        "verification": "real-data loader preflight; no model or embedding calls",
        "method": "MemFolio",
        "dataset": dataset.dataset_name,
        "units": len(units),
        "queries": sum(len(unit.queries_to_evaluate) for unit in units),
        "roles": roles,
        "queries_by_type": dict(Counter(q.query_type for u in units for q in u.queries_to_evaluate)),
        "eligible_ids_sha256": eligible_hash,
        **diagnostics,
        "context_budget_tokens": evidence_budget,
        "budgeting_tokenizer": (
            (method.raw_config.get("native_unified") or {}).get("budgeting_tokenizer", "auto")
            if dataset.dataset_name == "locomo"
            else "model encoding (GPT-4o mini fallback)"
        ),
        "max_context_tokens": method.retrieval_config.get("max_context_tokens", 120000),
        "raw_source_allocation_tokens": method.retrieval_config.get("raw_evidence_token_budget", 4000),
    }


def _require_data(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file is missing: {path}; run python scripts/prepare_data.py")
    with path.open("rb") as handle:
        if handle.read(100).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"Unhydrated Git LFS pointer: {path}; obtain the external dataset")


def _source_annotations(units):
    """Distinguish annotation availability from evidence delivered by a reader."""
    from benchmarks.locomo.native_unified.canonical import canonical_conversation
    from benchmarks.locomo.native_unified.support import gold_units

    primary = 0
    reasons = Counter()
    for unit in units:
        conversation = canonical_conversation(
            str(unit.context_id),
            unit.sessions_to_inject,
            unit.metadata["speaker_a"],
            unit.metadata["speaker_b"],
        )
        for query in unit.queries_to_evaluate:
            if query.category not in (1, 2, 3, 4):
                continue
            primary += 1
            try:
                gold_units(query.evidence, conversation.turns, unit.context_id)
            except ValueError as exc:
                reasons[str(exc)] += 1
    return {
        "primary_queries": primary,
        "resolvable": primary - sum(reasons.values()),
        "unavailable_reasons": dict(reasons),
    }
