#!/usr/bin/env python3
"""
MemFolio benchmark evaluation
"""

import argparse
from src.method_identity import normalize_method_name
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ConfigLoader,
    PROJECT_ROOT,
    dataset_config_from_snapshot,
    method_config_from_snapshot,
)
from src.evaluator import create_evaluator
from src.agent import list_available_methods
from src.query_variants import ABLATIONS, EVIDENCE_COUNTS, query_variant
from benchmarks.medmemorybench.rejudge import rejudge_medmemorybench
from benchmarks.medmemorybench.checkpoint import is_supported_memory_manifest
from utils.logger import format_limited_traceback, truncate_error_message


def format_evaluation_result_summary(summary: Dict[str, Any]) -> str:
    """Format the primary metric without treating F1 reports as accuracy."""
    if summary.get("dry_run"):
        return "Dry run completed; no benchmark score was produced."
    if "mean_f1" in summary:
        query_count = summary.get("f1_query_count")
        passing = summary.get("queries_f1_ge_0_5")
        coverage = (
            f" | F1 >= 0.5: {passing}/{query_count}"
            if query_count is not None and passing is not None
            else ""
        )
        return f"Results: mean_f1={summary['mean_f1']:.2%}{coverage}"
    if "paper_avg" in summary:
        value = summary["paper_avg"]
        score = f"{value:.2%}" if value is not None else "n/a (incomplete task types)"
        return f"Results: macro_accuracy={score}"
    return (
        f"Results: {summary.get('correct', 0)}/{summary.get('total', 0)} "
        f"({summary.get('overall_accuracy', 0):.2%})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MemFolio benchmark evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "-m",
        "--method",
        type=str,
        help=("Method config name or YAML config file (query stage may override the build config; "
              "with --rejudge, only its judge_model is used as an explicit judge override)"),
    )
    parser.add_argument("-d", "--dataset", type=str, help="Dataset name or YAML file")
    parser.add_argument("-o", "--output-dir", type=str, default="./outputs", help="Output directory")
    parser.add_argument("--dry-run", action="store_true", help="Dry run mode")
    parser.add_argument("-q", "--quiet", action="store_true", help="Quiet mode")
    parser.add_argument("--list-methods", action="store_true", help="List available methods")
    parser.add_argument("--list-datasets", action="store_true", help="List available datasets")
    parser.add_argument("--list-agents", action="store_true", help="List available agent types")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--refresh-judge", action="store_true",
                        help="Resume MedMemoryBench and refresh saved scores with the current judge")
    parser.add_argument(
        "--stage",
        choices=("all", "memory", "query"),
        default="all",
        help=(
            "Run the full evaluation, build supported memory snapshots only, or "
            "answer/score from existing snapshots"
        ),
    )
    parser.add_argument(
        "--memory-run",
        "--memory_run",
        dest="memory_run",
        type=str,
        metavar="TIMESTAMP",
        help=(
            "Run ID under --output-dir for --stage query or --append; append also accepts "
            "an in-progress memory run. When a run is specified, omitted -m/-d "
            "values are inferred from its run_config.json. Query runs "
            "are written under <memory-run>/query_runs/"
        ),
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help=(
            "Build incrementally from --memory-run through the requested --persona "
            "and --unit, writing a derived run under its query_runs directory"
        ),
    )
    parser.add_argument(
        "--persona",
        type=int,
        metavar="PERSONA_ID",
        help="Target persona for --append",
    )
    parser.add_argument(
        "--unit",
        type=int,
        metavar="UNIT_ID",
        help="Target evaluation-unit ID for --append",
    )
    parser.add_argument(
        "--rejudge",
        type=str,
        metavar="QUERY_ANSWER_JSON",
        help="Re-run LLM judge metrics from a saved query_answer.json file",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Force resume after config changes and skip sessions already recorded as "
            "injected; requires the memory backend to retain its state"
        ),
    )
    parser.add_argument(
        "--batch-api",
        action="store_true",
        help="Use the configured provider's Batch API for eligible offline stages",
    )
    parser.add_argument(
        "--batch-mode", choices=("combined", "sequential"), default="combined",
        help="Group Batch API jobs across the run or by persona/conversation",
    )
    parser.add_argument(
        "--batch-gcs-uri",
        type=str,
        help="Cloud Storage staging prefix (defaults to GOOGLE_BATCH_GCS_URI)",
    )
    parser.add_argument(
        "--batch-wait",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Wait for Batch API jobs to complete (default: true)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Maximum concurrent workers for memory construction tasks "
            "(default: 1)"
        ),
    )
    parser.add_argument(
        "--query-workers",
        type=int,
        default=5,
        metavar="N",
        help=(
            "Maximum concurrent workers for local query retrieval and prompt "
            "preparation (default: 5)"
        ),
    )
    parser.add_argument(
        "--retrieval",
        action="store_true",
        help=(
            "Run retrieval and retrieval-quality evaluation only; requires "
            "--stage query and skips final answer generation and answer scoring"
        ),
    )
    parser.add_argument(
        "--reindex-embedding",
        action="store_true",
        help=(
            "For --stage query, rebuild the snapshot's derived embedding index "
            "with the embedding model from the selected method config"
        ),
    )

    condition = parser.add_mutually_exclusive_group()
    condition.add_argument("--ablation", choices=ABLATIONS, help="LoCoMo component ablation")
    condition.add_argument("--evidence-count", type=int, choices=EVIDENCE_COUNTS,
                           help="Shared LoCoMo selection count")
    args = parser.parse_args()
    if args.ablation or args.evidence_count is not None:
        if args.stage != "query" or not args.memory_run:
            parser.error("Retrieval overrides require --stage query --memory-run TIMESTAMP")
        if args.method or args.dataset or args.rejudge or args.reindex_embedding:
            parser.error("Retrieval overrides use the frozen method, dataset, judge and embedding")
    if args.force and not args.resume:
        parser.error("--force requires --resume")
    if args.refresh_judge and not args.resume:
        parser.error("--refresh-judge requires --resume")
    if args.refresh_judge and (args.stage == "memory" or args.retrieval or args.rejudge):
        parser.error("--refresh-judge requires a scored MedMemoryBench evaluation")
    if args.stage == "query" and args.dry_run and not args.memory_run:
        parser.error("A query dry run requires --memory-run")
    if args.retrieval and args.stage != "query":
        parser.error("--retrieval requires --stage query")
    if args.reindex_embedding and args.stage != "query":
        parser.error("--reindex-embedding requires --stage query")
    if args.memory_run and args.stage != "query" and not args.append:
        parser.error("--memory-run requires --stage query")
    if args.append and not args.memory_run:
        parser.error("--append requires --memory-run")
    if args.append and args.stage == "query":
        parser.error("--append cannot be combined with --stage query")
    if args.append and args.dry_run:
        parser.error("--append cannot be combined with --dry-run")
    if args.append and (args.persona is None or args.unit is None):
        parser.error("--append requires both --persona and --unit")
    if args.append and (args.persona < 0 or args.unit < 0):
        parser.error("--persona and --unit must be non-negative")
    if not args.append and (args.persona is not None or args.unit is not None):
        parser.error("--persona and --unit require --append")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.query_workers < 1:
        parser.error("--query-workers must be at least 1")
    if args.rejudge and args.batch_mode == "sequential":
        parser.error("standalone --rejudge supports only --batch-mode combined")
    if args.batch_api and args.batch_mode == "sequential" and not args.batch_wait:
        parser.error("--batch-mode sequential requires --batch-wait")
    return args


def dataset_semantic_identity(dataset_config: Any) -> Dict[str, str]:
    """Return the frozen-memory invariants for a query-time dataset override."""
    raw_config = getattr(dataset_config, "raw_config", {}) or {}
    data = raw_config.get("data", {}) if isinstance(raw_config, dict) else {}
    if not isinstance(data, dict):
        data = {}
    root = Path(getattr(dataset_config, "data_root_dir", ""))
    resolved_root = (PROJECT_ROOT / root).resolve() if not root.is_absolute() else root.resolve()
    data_file = data.get("data_file", "")
    data_path = Path(str(data_file))
    resolved_file = (resolved_root / data_path).resolve() if not data_path.is_absolute() else data_path.resolve()
    return {
        "dataset_name": str(getattr(dataset_config, "dataset_name", "")).lower(),
        "language": str(getattr(dataset_config, "language", "")),
        "data_root": str(resolved_root),
        "data_file": str(resolved_file),
    }


def validate_query_dataset_override(source_dataset_config: Any, query_dataset_config: Any) -> Dict[str, str]:
    """Reject a query config that would read a different frozen-memory corpus."""
    source = dataset_semantic_identity(source_dataset_config)
    selected = dataset_semantic_identity(query_dataset_config)
    mismatches = [
        f"{field} (memory={source[field]!r}, query={selected[field]!r})"
        for field in source
        if source[field] != selected[field]
    ]
    if mismatches:
        raise ValueError(
            "query-time dataset config is incompatible with the frozen memory snapshot: "
            + "; ".join(mismatches)
        )
    return source


def infer_query_config_from_memory_run(
    output_dir: Path,
    memory_run: str,
    *,
    allow_incomplete: bool = False,
    allow_memfolio_query_building: bool = False,
) -> Dict[str, Any]:
    """Load identity and effective config snapshots from one memory run."""
    if memory_run == "legacy":
        raise ValueError(
            "Cannot infer configuration from the legacy memory layout; "
            "specify -m and -d explicitly"
        )
    if Path(memory_run).name != memory_run:
        raise ValueError("--memory-run must be a run timestamp directory name")

    output_root = Path(output_dir).resolve()
    if not output_root.exists():
        raise FileNotFoundError(f"Output directory not found: {output_root}")

    candidates = []
    rejected = []
    for manifest_path in output_root.rglob("manifest.json"):
        if manifest_path.parent.name != "memory":
            continue
        run_dir = manifest_path.parent.parent
        if run_dir.name != memory_run:
            continue
        run_config_path = run_dir / "run_config.json"
        if not run_config_path.exists():
            rejected.append(f"{run_dir}: missing run_config.json")
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            rejected.append(f"{run_dir}: invalid JSON ({truncate_error_message(exc)})")
            continue

        if not isinstance(manifest, dict) or not isinstance(run_config, dict):
            rejected.append(f"{run_dir}: manifest and run config must be JSON objects")
            continue
        if not is_supported_memory_manifest(manifest):
            rejected.append(f"{run_dir}: unsupported memory manifest")
            continue
        if (
            run_config.get("format") != "medmemorybench.run_config"
            or run_config.get("version") not in {1, 2}
        ):
            rejected.append(f"{run_dir}: unsupported run_config.json")
            continue
        method_config_name = run_config.get("method_config_name")
        dataset_config_name = run_config.get("dataset_config_name")
        if not isinstance(method_config_name, str) or not method_config_name:
            rejected.append(f"{run_dir}: method_config_name is unavailable")
            continue
        if not isinstance(dataset_config_name, str) or not dataset_config_name:
            rejected.append(f"{run_dir}: dataset_config_name is unavailable")
            continue

        stored_method = run_config.get("method_config", {})
        if not isinstance(stored_method, dict):
            rejected.append(f"{run_dir}: stored method configuration is invalid")
            continue
        stored_method_name = stored_method.get("method_name")
        stored_model = stored_method.get("model", {})
        if not isinstance(stored_model, dict):
            rejected.append(f"{run_dir}: stored model configuration is invalid")
            continue
        stored_model_name = stored_model.get("name")
        if stored_method_name and stored_method_name != manifest.get("method_name"):
            rejected.append(f"{run_dir}: method identity disagrees with its manifest")
            continue
        if stored_model_name and stored_model_name != manifest.get("model_name"):
            rejected.append(f"{run_dir}: model identity disagrees with its manifest")
            continue

        is_memfolio_query_manifest = (
            manifest.get("format") in {
                "locomo.memfolio_memory_manifest",
                "locomo.event_state_memory_manifest",
                "medmemorybench.memory_manifest",
            }
            and normalize_method_name(manifest.get("method_name")) == "memfolio"
        )
        allowed_statuses = {"complete", "building"} if (
            allow_incomplete
            or (allow_memfolio_query_building and is_memfolio_query_manifest)
        ) else {"complete"}
        if manifest.get("status") not in allowed_statuses:
            rejected.append(
                f"{run_dir}: memory status is {manifest.get('status')!r}, not 'complete'"
            )
            continue

        stored_dataset = run_config.get("dataset_config")
        if not isinstance(stored_dataset, dict):
            rejected.append(f"{run_dir}: stored dataset configuration is unavailable")
            continue
        if not isinstance(stored_method.get("raw_config"), dict):
            rejected.append(f"{run_dir}: stored method raw_config is unavailable")
            continue
        if not isinstance(stored_dataset.get("raw_config"), dict):
            rejected.append(f"{run_dir}: stored dataset raw_config is unavailable")
            continue

        candidates.append({
            "run_dir": run_dir,
            "manifest_path": manifest_path,
            "run_config_path": run_config_path,
            "method_config_name": method_config_name,
            "dataset_config_name": dataset_config_name,
            "method_config_snapshot": stored_method,
            "dataset_config_snapshot": stored_dataset,
            "config_hash": manifest.get("config_hash"),
            "base_output_dir": _infer_base_output_dir(run_dir, manifest),
            "memory_status": manifest.get("status"),
            "memory_manifest": manifest,
        })

    # Native-Unified snapshots deliberately do not masquerade as the legacy
    # ``memory/manifest.json`` schema. Discover their integrity manifest
    # explicitly so --stage query can restore native memory rather than
    # accidentally falling back to prepared reader evidence.
    for manifest_path in output_root.rglob("native_unified_memory_manifest.json"):
        run_dir = manifest_path.parent
        if run_dir.name != memory_run:
            continue
        run_config_path = run_dir / "run_config.json"
        if not run_config_path.is_file():
            rejected.append(f"{run_dir}: missing run_config.json")
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            rejected.append(f"{run_dir}: invalid Native-Unified JSON ({truncate_error_message(exc)})")
            continue
        stored_method = run_config.get("method_config") if isinstance(run_config, dict) else None
        stored_dataset = run_config.get("dataset_config") if isinstance(run_config, dict) else None
        method_config_name = run_config.get("method_config_name") if isinstance(run_config, dict) else None
        dataset_config_name = run_config.get("dataset_config_name") if isinstance(run_config, dict) else None
        snapshots = manifest.get("snapshots") if isinstance(manifest, dict) else None
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != 2
            or not manifest.get("build_identity")
            or not isinstance(snapshots, list) or not snapshots
            or not isinstance(run_config, dict)
            or run_config.get("format") != "medmemorybench.run_config"
            or run_config.get("version") not in {1, 2}
            or run_config.get("status") != "complete"
            or not isinstance(method_config_name, str) or not method_config_name
            or not isinstance(dataset_config_name, str) or not dataset_config_name
            or not isinstance(stored_method, dict)
            or not isinstance(stored_dataset, dict)
            or not isinstance(stored_method.get("raw_config"), dict)
            or not isinstance(stored_dataset.get("raw_config"), dict)
            or manifest.get("method") != stored_method.get("method_name")
        ):
            rejected.append(f"{run_dir}: invalid or incompatible Native-Unified memory manifest")
            continue
        stored_model = stored_method.get("model")
        if not isinstance(stored_model, dict) or not stored_model.get("name"):
            rejected.append(f"{run_dir}: Native-Unified source model configuration is unavailable")
            continue
        layout_manifest = {
            "method_name": stored_method["method_name"],
            "model_name": stored_model["name"],
        }
        candidates.append({
            "run_dir": run_dir,
            "manifest_path": manifest_path,
            "run_config_path": run_config_path,
            "method_config_name": method_config_name,
            "dataset_config_name": dataset_config_name,
            "method_config_snapshot": stored_method,
            "dataset_config_snapshot": stored_dataset,
            "config_hash": manifest["build_identity"],
            "base_output_dir": _infer_base_output_dir(run_dir, layout_manifest),
            "memory_status": run_config["status"],
            "memory_manifest": manifest,
        })

    if not candidates:
        detail = f" ({'; '.join(rejected)})" if rejected else ""
        raise FileNotFoundError(
            f"No compatible memory run named '{memory_run}' under {output_root}{detail}"
        )
    if len(candidates) != 1:
        paths = ", ".join(str(item["run_dir"]) for item in candidates)
        raise ValueError(
            f"Memory run '{memory_run}' is ambiguous under {output_root}: {paths}. "
            "Use a narrower -o/--output-dir."
        )
    return candidates[0]


def _infer_base_output_dir(run_dir: Path, manifest: Dict[str, Any]) -> Path:
    """Find the output root for both top-level and nested query runs."""
    method_name = str(manifest.get("method_name", "")).replace("/", "-").replace("\\", "-")
    model_name = str(manifest.get("model_name", "")).replace("/", "-").replace("\\", "-")
    experiment_name = f"{method_name}_{model_name}"
    for parent in run_dir.parents:
        if parent.name == experiment_name:
            return parent.parent
    # Preserve the historical layout fallback for old artifacts.
    return run_dir.parent.parent


def append_target_already_processed(
    memory_manifest: Dict[str, Any],
    persona_id: int,
    unit_id: int,
    *,
    memory_dir: Path | None = None,
) -> bool:
    """Return whether the exact target snapshot is present and intact."""
    # A source run that already extends beyond the requested target cannot be
    # treated as an exact append no-op. Let the evaluator enforce its explicit
    # earlier-target contract instead of silently accepting a non-prefix run.
    try:
        source_unit_ids = [
            int(record.get("unit_id"))
            for record in memory_manifest.get("snapshots", [])
            if isinstance(record, dict) and record.get("unit_id") is not None
        ]
    except (TypeError, ValueError):
        source_unit_ids = []
    if any(source_unit_id > unit_id for source_unit_id in source_unit_ids):
        return False
    for record in memory_manifest.get("snapshots", []):
        if not isinstance(record, dict):
            continue
        try:
            if (
                int(record.get("context_id")) == persona_id
                and int(record.get("unit_id")) == unit_id
            ):
                snapshot_name = record.get("path")
                if not isinstance(snapshot_name, str) or Path(snapshot_name).name != snapshot_name:
                    continue
                if memory_dir is not None:
                    snapshot_path = memory_dir / snapshot_name
                    try:
                        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    if (
                        not isinstance(payload, dict)
                        or payload.get("format") != "medmemorybench.memory_snapshot"
                        or payload.get("version") != 1
                        or payload.get("context_id") != persona_id
                        or payload.get("unit_id") != unit_id
                        or payload.get("build_id") != memory_manifest.get("build_id")
                    ):
                        continue
                    expected_integrity = payload.get("integrity_hash")
                    hash_payload = dict(payload)
                    hash_payload.pop("integrity_hash", None)
                    encoded = json.dumps(
                        hash_payload,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    if expected_integrity != hashlib.sha256(encoded).hexdigest():
                        continue
                    memory_state = payload.get("memory_state")
                    if not isinstance(memory_state, dict):
                        continue
                    try:
                        from benchmarks.snapshot_artifacts import load_memory_state_embedding_artifacts
                        from methods.memfolio.store import MemFolioStore

                        load_memory_state_embedding_artifacts(
                            memory_state, snapshot_path
                        )
                        if (
                            normalize_method_name(memory_state.get("method")) == "memfolio"
                            and memory_state.get("schema_version")
                            == MemFolioStore.SCHEMA_VERSION
                        ):
                            MemFolioStore.from_export(memory_state)
                    except ValueError:
                        continue
                return True
        except (TypeError, ValueError):
            continue
    return False


def list_methods(config_loader: ConfigLoader) -> None:
    print("\nAvailable methods:")
    print("=" * 60)

    configs = config_loader.list_method_configs()
    if not configs:
        print("  (none)")
    else:
        for name in sorted(configs):
            try:
                cfg = config_loader.load_method_config(name)
                print(f"  {name}")
                print(f"    type: {cfg.method_type}, model: {cfg.model.name}")
            except Exception as e:
                print(f"  {name} (load failed: {truncate_error_message(e)})")

    print("=" * 60)


def list_datasets(config_loader: ConfigLoader) -> None:
    print("\nAvailable datasets:")
    print("=" * 60)

    configs = config_loader.list_dataset_configs()
    if not configs:
        print("  (none)")
    else:
        for name in sorted(configs):
            try:
                cfg = config_loader.load_dataset_config(name)
                print(f"  {name} ({cfg.language})")
            except Exception as e:
                print(f"  {name} (load failed: {truncate_error_message(e)})")

    print("=" * 60)


def list_agents_info() -> None:
    print("\nAvailable agent types:")
    print("=" * 60)
    for method in list_available_methods():
        print(f"  - {method}")
    print("=" * 60)


def main() -> int:
    args = parse_args()
    config_loader = ConfigLoader()
    config_inference = None
    memory_source_run_dir = None

    if args.list_methods:
        list_methods(config_loader)
        return 0

    if args.list_datasets:
        list_datasets(config_loader)
        return 0

    if args.list_agents:
        list_agents_info()
        return 0

    if args.rejudge:
        try:
            output_path, output_data = rejudge_medmemorybench(
                query_answer_path=Path(args.rejudge),
                config_loader=config_loader,
                dataset_name=args.dataset,
                verbose=not args.quiet,
                batch_api=args.batch_api,
                batch_gcs_uri=args.batch_gcs_uri,
                batch_wait=args.batch_wait,
                resume=args.resume,
                judge_method_config=(config_loader.load_method_config(args.method) if args.method else None),
            )
        except (FileNotFoundError, ValueError) as e:
            print(f"Rejudge failed: {truncate_error_message(e)}")
            return 1
        except Exception as e:
            from utils.vertex_batch import VertexBatchPending
            if isinstance(e, VertexBatchPending):
                print(f"\nBatch rejudge submitted: {e.job_name}")
                print(f"Manifest: {e.manifest_path}")
                print(
                    "Resume after completion with the same --rejudge command plus "
                    "--resume --batch-api."
                )
                return 0
            print(f"Rejudge failed: {truncate_error_message(e)}")
            print(format_limited_traceback(e), end="", file=sys.stderr)
            return 1

        summary = output_data.get("summary", {})
        paper_avg = summary.get("paper_avg")
        score = f"{paper_avg:.2%}" if paper_avg is not None else "n/a (incomplete task types)"
        print(f"\nRejudge results: macro_accuracy={score}")
        print(f"Output: {output_path}")
        return 0

    snapshot_method_config = None
    snapshot_dataset_config = None
    if args.memory_run and (args.stage == "query" or args.append):
        try:
            inferred = infer_query_config_from_memory_run(
                Path(args.output_dir),
                args.memory_run,
                allow_incomplete=args.append,
                allow_memfolio_query_building=args.stage == "query",
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"Memory run inference failed: {truncate_error_message(exc)}")
            return 1
        supplied_query_method = bool(args.method)
        supplied_query_dataset = bool(args.dataset)
        args.method = args.method or inferred["method_config_name"]
        args.dataset = args.dataset or inferred["dataset_config_name"]
        try:
            if not supplied_query_method:
                snapshot_method_config = method_config_from_snapshot(
                    inferred["method_config_snapshot"]
                )
            source_dataset_config = dataset_config_from_snapshot(
                inferred["dataset_config_snapshot"]
            )
            if supplied_query_dataset:
                if args.append:
                    raise ValueError(
                        "--append does not support a query-time dataset-config override"
                    )
                snapshot_dataset_config = config_loader.load_dataset_config(args.dataset)
                source_dataset_identity = validate_query_dataset_override(
                    source_dataset_config, snapshot_dataset_config
                )
            else:
                snapshot_dataset_config = dataset_config_from_snapshot(
                    inferred["dataset_config_snapshot"]
                )
                source_dataset_identity = dataset_semantic_identity(source_dataset_config)
        except (TypeError, ValueError) as exc:
            print(f"Memory run configuration failed: {truncate_error_message(exc)}")
            return 1
        args.output_dir = str(inferred["base_output_dir"])
        memory_source_run_dir = inferred["run_dir"]
        config_inference = {
            "source_run_id": args.memory_run,
            "source_run_dir": str(inferred["run_dir"]),
            "source_run_config": str(inferred["run_config_path"]),
            "source_manifest": str(inferred["manifest_path"]),
            "source_config_hash": inferred["config_hash"],
            "source_memory_dataset_config_name": inferred["dataset_config_name"],
            "source_memory_dataset_identity": source_dataset_identity,
            "source_memory_dataset_config_snapshot": inferred["dataset_config_snapshot"],
            "query_time_dataset_config_name": args.dataset,
            "query_time_dataset_config_snapshot": asdict(snapshot_dataset_config),
        }
        ablation = getattr(args, "ablation", None)
        evidence_count = getattr(args, "evidence_count", None)
        if ablation or evidence_count is not None:
            try:
                snapshot_method_config, delta = query_variant(
                    snapshot_method_config, snapshot_dataset_config, ablation, evidence_count
                )
            except ValueError as exc:
                print(f"Invalid query condition: {exc}")
                return 1
            config_inference["retrieval_overrides"] = delta
        if args.append:
            config_inference.update({
                "operation": "append",
                "target_persona": args.persona,
                "target_unit": args.unit,
                "source_memory_status": inferred.get("memory_status"),
            })
        source_label = "append" if args.append else "query"
        method_label = "selected" if supplied_query_method else "inferred"
        print(
            f"Inferred {source_label} dataset from memory run {args.memory_run}; "
            f"{method_label} method={args.method}"
        )
        if args.append and args.stage == "memory" and append_target_already_processed(
            inferred["memory_manifest"],
            args.persona,
            args.unit,
            memory_dir=inferred["manifest_path"].parent,
        ):
            print(
                f"Append target persona={args.persona}, unit={args.unit} is already "
                f"present in memory run {args.memory_run}; nothing to do."
            )
            return 0

    if not args.method:
        print("Error: please specify method (-m/--method)")
        return 1

    if not args.dataset:
        print("Error: please specify dataset (-d/--dataset)")
        return 1

    if args.dry_run:
        try:
            from src.preflight import dry_run_summary
            summary = dry_run_summary(
                snapshot_method_config or config_loader.load_method_config(args.method),
                snapshot_dataset_config or config_loader.load_dataset_config(args.dataset),
            )
            if config_inference and "retrieval_overrides" in config_inference:
                summary["retrieval_overrides"] = config_inference["retrieval_overrides"]
            print(json.dumps(summary, indent=2))
            return 0
        except (OSError, ValueError) as exc:
            print(f"Dry run unverified: {truncate_error_message(exc)}")
            return 1

    try:
        evaluator = create_evaluator(
            method_config_name=args.method,
            dataset_name=args.dataset,
            config_loader=config_loader,
            output_dir=Path(args.output_dir),
            dry_run=args.dry_run,
            verbose=not args.quiet,
            resume=args.resume,
            force_resume=args.force,
            refresh_judge=args.refresh_judge,
            execution_stage=args.stage,
            retrieval_only=args.retrieval,
            reindex_embedding=args.reindex_embedding,
            memory_run=args.memory_run,
            append=args.append,
            append_persona=args.persona,
            append_unit=args.unit,
            method_config=snapshot_method_config,
            dataset_config=snapshot_dataset_config,
            config_inference=config_inference,
            memory_source_run_dir=memory_source_run_dir,
            batch_api=args.batch_api,
            batch_gcs_uri=args.batch_gcs_uri,
            batch_wait=args.batch_wait,
            batch_mode=args.batch_mode,
            workers=args.workers,
            query_workers=args.query_workers,
        )
    except FileNotFoundError as e:
        print(f"Error: {truncate_error_message(e)}")
        return 1
    except Exception as e:
        print(f"Init failed: {truncate_error_message(e)}")
        return 1

    print(f"\nMethod: {args.method}, Dataset: {args.dataset}, Dry Run: {args.dry_run}")
    print(f"Run directory: {evaluator.output_dir}\n")

    try:
        report = evaluator.run()
        summary = report.summary
        if args.stage == "memory":
            metadata = getattr(report, "metadata", {}) or {}
            memory_summary = metadata.get("memory_build_summary", {})
            print(
                "\nMemory stage complete: "
                f"{memory_summary.get('unit_count', 0)} unit(s) snapshotted; "
                "no query answers or scores were produced"
            )
        elif args.retrieval:
            coverage = report.metadata.get("evaluation_coverage", {})
            evaluated = coverage.get(
                "retrieval_evaluation_queries",
                coverage.get("expected_query_count", summary.get("executed", 0)),
            )
            expected = coverage.get(
                "expected_queries",
                coverage.get("expected_query_count", evaluated),
            )
            ratio = evaluated / expected if expected else 1.0
            print(
                f"\nRetrieval results: {evaluated}/{expected} "
                f"queries evaluated ({ratio:.2%})"
            )
        else:
            print(f"\n{format_evaluation_result_summary(summary)}")
        print(f"Output: {evaluator.output_dir}")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted")
        return 130
    except Exception as e:
        from utils.vertex_batch import VertexBatchPending
        if isinstance(e, VertexBatchPending):
            print(f"\nBatch job submitted: {e.job_name}")
            print(f"Manifest: {e.manifest_path}")
            print("Resume after completion with the same command plus --resume --batch-api.")
            return 0
        print(f"\nFailed: {truncate_error_message(e)}")
        print(format_limited_traceback(e), end="", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
