"""Validate the local MemFolio layout/soft-support query matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

# Direct script execution puts ``scripts/`` first, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.medmemorybench.checkpoint import compute_build_config_hash
from src.config import DatasetConfig, MethodConfig


EXPECTED_PAIRWISE_DELTAS = (
    ["retrieval_config.answer_context_layout"],
    [
        "retrieval_config.episode_excerpt_mode",
        "retrieval_config.episode_support_turn_bonus",
    ],
)


def differences(left: Any, right: Any, path: str = "") -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        output = []
        for key in sorted(set(left) | set(right)):
            child = f"{path}.{key}" if path else str(key)
            if key not in left or key not in right:
                output.append(child)
            else:
                output.extend(differences(left[key], right[key], child))
        return output
    return [] if left == right else [path]


def validate(archived_run_config: Path, config_paths: list[Path]) -> dict[str, Any]:
    """Check a query-only matrix against a frozen memory source's build hash."""
    archived = json.loads(archived_run_config.read_text(encoding="utf-8"))
    dataset = DatasetConfig.from_dict(archived["dataset_config"]["raw_config"])
    configs = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in config_paths]
    if len(configs) != 3:
        raise ValueError("exactly three matrix configs are required")
    source_hash = compute_build_config_hash(
        MethodConfig.from_dict(archived["method_config"]["raw_config"]), dataset,
    )
    hashes = [compute_build_config_hash(MethodConfig.from_dict(config), dataset) for config in configs]
    if len(set(hashes)) != 1 or hashes[0] != source_hash:
        raise ValueError(f"build hashes differ: {hashes}")
    actual_deltas = [
        differences(configs[0], configs[1]),
        differences(configs[1], configs[2]),
    ]
    if actual_deltas != list(EXPECTED_PAIRWISE_DELTAS):
        raise ValueError(f"unexpected pairwise config deltas: {actual_deltas}")
    return {"build_hash": hashes[0], "source_build_hash": source_hash,
            "pairwise_deltas": actual_deltas}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archived_run_config", type=Path)
    parser.add_argument("configs", type=Path, nargs=3)
    args = parser.parse_args()
    result = validate(args.archived_run_config, args.configs)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
