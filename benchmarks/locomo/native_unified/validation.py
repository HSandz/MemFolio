"""Programmatic invariant checks for completed Native-Unified artifacts."""

import json
import hashlib
from pathlib import Path
from typing import Any, Dict

from utils.credentials import check_no_credential_fields


def _validate_snapshot_manifest(run_dir: Path) -> Dict[str, Any]:
    """Verify every native memory snapshot named by a schema-v2 manifest."""
    run_dir = Path(run_dir).resolve()
    manifest_path = run_dir / "native_unified_memory_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Native-Unified memory manifest is missing or invalid") from exc
    check_no_credential_fields(manifest, "manifest")
    if manifest.get("schema_version") != 2 or not manifest.get("build_identity"):
        raise ValueError("Native-Unified memory manifest lacks schema-v2 identity")
    snapshots = manifest.get("snapshots")
    if not isinstance(snapshots, list) or not snapshots:
        raise ValueError("Native-Unified memory manifest lacks snapshots")
    identities_with_sidecars = []
    identities_legacy = []
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            raise ValueError("Native-Unified snapshot record is invalid")
        path = snapshot.get("path")
        if not isinstance(path, str) or Path(path).is_absolute():
            raise ValueError("Native-Unified snapshot path is invalid")
        if not isinstance(snapshot.get("snapshot_schema_version"), int):
            raise ValueError("Native-Unified snapshot schema version is missing")
        snapshot_path = (run_dir / path).resolve()
        if not snapshot_path.is_relative_to(run_dir):
            raise ValueError("Native-Unified snapshot path escapes the run directory")
        try:
            contents = snapshot_path.read_bytes()
        except OSError as exc:
            raise ValueError("Native-Unified snapshot is missing") from exc
        if len(contents) != int(snapshot.get("size_bytes", -1) or -1):
            raise ValueError("Native-Unified snapshot size mismatch")
        if hashlib.sha256(contents).hexdigest() != snapshot.get("sha256"):
            raise ValueError("Native-Unified snapshot hash mismatch")

        for sidecar in snapshot.get("sidecars", []):
            if not isinstance(sidecar, dict):
                raise ValueError("Native-Unified snapshot sidecar record is invalid")
            s_path = sidecar.get("path")
            if not isinstance(s_path, str) or Path(s_path).is_absolute():
                raise ValueError("Native-Unified snapshot sidecar path is invalid")
            sidecar_path = (run_dir / s_path).resolve()
            if not sidecar_path.is_relative_to(run_dir):
                raise ValueError("Native-Unified snapshot sidecar path escapes the run directory")
            try:
                s_contents = sidecar_path.read_bytes()
            except OSError as exc:
                raise ValueError("Native-Unified snapshot sidecar is missing") from exc
            if len(s_contents) != int(sidecar.get("size_bytes", -1) or -1):
                raise ValueError("Native-Unified snapshot sidecar size mismatch")
            if hashlib.sha256(s_contents).hexdigest() != sidecar.get("sha256"):
                raise ValueError("Native-Unified snapshot sidecar hash mismatch")

        identities_with_sidecars.append({
            "context_id": snapshot["context_id"],
            "sha256": snapshot["sha256"],
            "sidecars": snapshot.get("sidecars", []),
        })
        identities_legacy.append({
            "context_id": str(snapshot.get("context_id")),
            "sha256": snapshot["sha256"],
        })
    expected = hashlib.sha256(json.dumps(
        sorted(identities_with_sidecars, key=lambda item: str(item["context_id"])), sort_keys=True,
    ).encode("utf-8")).hexdigest()
    expected_legacy = hashlib.sha256(json.dumps(
        sorted(identities_legacy, key=lambda item: str(item["context_id"])), sort_keys=True,
    ).encode("utf-8")).hexdigest()
    has_sidecars = any(bool(snapshot.get("sidecars")) for snapshot in snapshots)
    allowed_hashes = {expected} if has_sidecars else {expected, expected_legacy}
    if manifest.get("memory_artifact_sha256") not in allowed_hashes:
        raise ValueError("Native-Unified memory artifact identity mismatch")
    return {
        "snapshot_count": len(snapshots),
        "build_identity": manifest["build_identity"],
        "memory_artifact_sha256": manifest.get("memory_artifact_sha256"),
    }


validate_snapshot_manifest = _validate_snapshot_manifest


def assess_native_unified_profile(method_config: Any, dataset_config: Any) -> Dict[str, Any]:
    """Compare effective parameters with an optional reference profile."""
    from src.agent import AgentManager
    build = getattr(method_config, "build_config", {}) or {}
    profile = build.get("native_unified_profile")
    _key, params = AgentManager.resolve_effective_init_params(method_config, dataset_config)
    references = {}
    reference = references.get(profile, {}) if profile else {}
    deviations = {}
    model_substitutions = {}
    for key, expected in reference.items():
        actual = params.get(key)
        if key.endswith("embedding_model"):
            matches = expected in str(actual or "")
        elif isinstance(expected, float) and actual is not None:
            matches = abs(float(actual) - expected) <= 1e-4
        else:
            matches = actual == expected
        if not matches:
            target = model_substitutions if key.endswith("embedding_model") else deviations
            target[key] = {"reference": expected, "actual": actual}
    return {
        "reference_profile": profile if reference else None,
        "reference_profile_available": bool(reference),
        "reference_profile_match": (not deviations and not model_substitutions) if reference else None,
        "method_flow_match": (not deviations) if reference else None,
        "deviations": deviations,
        "model_substitutions": model_substitutions,
    }


def validate_native_unified_run(run_dir: Path) -> Dict[str, Any]:
    """Raise on audit-critical artifact inconsistencies and return headlines."""
    run_dir = Path(run_dir)
    run_config = {}
    run_config_path = run_dir / "run_config.json"
    if run_config_path.is_file():
        try:
            loaded_run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Native-Unified run configuration is invalid") from exc
        if isinstance(loaded_run_config, dict):
            run_config = loaded_run_config
    dry_run = bool((run_config.get("execution") or {}).get("dry_run", False))
    retrieval_only = bool((run_config.get("execution") or {}).get("retrieval_only", False))
    warnings = []
    def warn(code: str, message: str, **details: Any) -> None:
        item = {"severity": "warning", "code": code, "message": message}
        if details:
            item["details"] = details
        warnings.append(item)
    result_paths = sorted(run_dir.glob("*_result.json"))
    if len(result_paths) != 1:
        raise ValueError("Expected exactly one Native-Unified result artifact")
    result = json.loads(result_paths[0].read_text(encoding="utf-8"))
    try:
        check_no_credential_fields(result, "result")
    except ValueError as exc:
        warn("credential_field_detected", "Credential-shaped result metadata was detected after serialization", error=str(exc))
    if run_config:
        try:
            check_no_credential_fields(run_config, "run_config")
        except ValueError as exc:
            warn("credential_field_detected", "Credential-shaped run configuration metadata was detected after serialization", error=str(exc))
    references = result.get("artifact_references", {})
    missing = [name for name, relative in references.items() if not (run_dir / relative).is_file()]
    if missing:
        raise ValueError(f"Artifact references do not resolve: {missing}")
    stage_usage = (result.get("run_metadata") or {}).get("stage_usage") or {}
    batch_stages = stage_usage.get("batch_stages", []) if isinstance(stage_usage, dict) else []
    efficiency = result.get("context_efficiency_summary") or {}
    batch_io = efficiency.get("batch_io") if isinstance(efficiency, dict) else None
    if batch_stages:
        if not dry_run and batch_io is None:
            warn("batch_io_missing", "Batch I/O telemetry is unavailable")
        elif not dry_run and batch_io.get("reconstructed_usage_stages_count") != len(batch_stages):
            warn("batch_usage_stage_count_mismatch", "Reconstructed batch-usage stage count differs from run metadata")
        for stage in batch_stages:
            if not isinstance(stage, dict):
                raise ValueError("Native-Unified batch stage is invalid")
            for field in ("stage", "provider", "model", "request_count"):
                if field not in stage:
                    warn("batch_telemetry_missing", f"Native-Unified batch stage lacks optional telemetry field {field}")
            if "collection_wall_time_seconds" not in stage:
                warn("batch_timing_missing", "Batch collection timing is unavailable")
            if "request_count" in stage and (not isinstance(stage["request_count"], int) or stage["request_count"] < 0):
                warn("batch_telemetry_invalid", "Native-Unified batch stage has invalid request_count")
            if "collection_wall_time_seconds" in stage and (not isinstance(stage["collection_wall_time_seconds"], (int, float)) or stage["collection_wall_time_seconds"] < 0):
                warn("batch_timing_invalid", "Batch collection timing is invalid or incomplete")
            for field in ("successful_count", "missing_count", "failed_count"):
                value = stage.get(field)
                if value is not None and (not isinstance(value, int) or value < 0):
                    warn("batch_telemetry_invalid", f"Native-Unified batch stage has invalid {field}")
    coverage = result.get("evaluation_coverage", {})
    primary_categories = set(coverage.get("primary_categories") or (result.get("run_metadata") or {}).get("primary_categories") or [1, 2, 3, 4])
    execute_categories = coverage.get("execute_categories", (result.get("run_metadata") or {}).get("execute_categories"))
    if coverage.get("executed_query_count") != coverage.get("expected_query_count"):
        raise ValueError("Executed Native-Unified query count does not match expected count")
    native_retrieval_path = run_dir / "native_unified_retrieval.json"
    retrieval_paths = [native_retrieval_path] if native_retrieval_path.is_file() else sorted(
        run_dir.glob("*_retrieval_records.json")
    )
    if not retrieval_paths:
        raise ValueError("Native-Unified retrieval records are absent")
    retrieval = json.loads(retrieval_paths[0].read_text(encoding="utf-8"))
    try:
        check_no_credential_fields(retrieval, "retrieval")
    except ValueError as exc:
        warn("credential_field_detected", "Credential-shaped retrieval metadata was detected after serialization", error=str(exc))
    retrieval_identity = (result.get("run_metadata") or {}).get("retrieval_identity")
    if retrieval_identity and retrieval.get("retrieval_identity") and retrieval.get("retrieval_identity") != retrieval_identity:
        raise ValueError("Native-Unified retrieval identity in retrieval artifact does not match run metadata")
    if retrieval.get("execute_categories") != execute_categories:
        warn("execution_scope_metadata_mismatch", "Retrieval artifact execution scope differs from run metadata")
    capability = (result.get("run_metadata") or {}).get("backend_capability")
    if isinstance(capability, dict):
        profile = capability.get("profile")
        if profile is not None and not isinstance(profile, str):
            raise ValueError("Native-Unified backend capability profile must be a string")
        profile_assessment = (result.get("run_metadata") or {}).get("profile_assessment") or {}
        if profile_assessment.get("deviations"):
            warn("reference_profile_deviation", "Effective parameters differ from the selected reference profile", deviations=profile_assessment["deviations"])
        if capability.get("snapshot_support"):
            mem_digest = (result.get("run_metadata") or {}).get("memory_state_digest")
            if not mem_digest or not isinstance(mem_digest, str):
                warn("memory_state_digest_unavailable", "Optional memory state digest is unavailable")
    budget = result.get("run_metadata", {}).get("context_budget_tokens")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("Native-Unified run has an invalid context budget")
    records = retrieval.get("records", {})
    # Native-Unified owns a compact keyed retrieval artifact, while generic
    # result serialization may use a schema-encoded list. Validate both.
    if isinstance(records, dict):
        records = list(records.values())
    elif isinstance(records, list):
        records = list(records)
    else:
        raise ValueError("Native-Unified retrieval records have an invalid schema")
    if len(records) != coverage.get("executed_query_count"):
        raise ValueError("Native-Unified retrieval record count does not match executed queries")
    context_coverage = 0
    method_name = str((result.get("run_metadata") or {}).get("method") or "").lower()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Native-Unified retrieval record is invalid")
        tokens = record.get("rendered_context_tokens")
        diagnostics = record.get("method_retrieval", {})
        if tokens is None and isinstance(diagnostics, dict):
            tokens = diagnostics.get("included_context_tokens")
        record_budget = record.get("context_budget_tokens", budget)
        if tokens is None or record_budget is None:
            raise ValueError("Native-Unified retrieval record lacks context-token accounting")
        if not isinstance(tokens, int) or not isinstance(record_budget, int):
            raise ValueError("Native-Unified context-token accounting must use integers")
        if tokens < 0 or record_budget < 0:
            raise ValueError("Native-Unified context-token accounting cannot be negative")
        context_coverage += 1
        if tokens > record_budget:
            raise ValueError("Reader-visible evidence exceeds configured context budget")
    reported_context_coverage = (result.get("score_summary") or {}).get(
        "rendered_context_token_coverage_count"
    )
    if reported_context_coverage is not None and int(reported_context_coverage) != context_coverage:
        warn("rendered_context_coverage_mismatch", "Reported rendered-context coverage differs from retrieval records", reported=reported_context_coverage, actual=context_coverage)
    usage = result.get("run_metadata", {}).get("llm_usage", {})
    logical = result.get("run_metadata", {}).get("logical_llm_usage", {})
    if isinstance(logical, dict) and logical.get("available") is False:
        warn("logical_usage_incomplete", "Provider usage was unavailable for one or more calls")
    total = (usage.get("total") or {}).get("total_tokens")
    phases = sum((usage.get(name) or {}).get("total_tokens", 0) for name in ("memorize_phase", "query_phase", "judge_phase"))
    if total is not None and total != phases:
        warn("usage_phase_total_mismatch", "LLM total differs from canonical phase totals")
    query_usage = usage.get("query_phase") or {}
    operations = (usage.get("operations") or {}).get("query") or {}
    if isinstance(query_usage, dict) and isinstance(operations, dict) and operations:
        operation_total = sum(
            int((value or {}).get("total_tokens", 0) or 0)
            for value in operations.values() if isinstance(value, dict)
        )
        if operation_total != int(query_usage.get("total_tokens", 0) or 0):
            warn("query_usage_operation_mismatch", "Query phase tokens differ from operation totals")
        native_total = sum(
            int(value.get("total_tokens", 0) or 0)
            for name, value in operations.items()
            if str(name).startswith("native_") and isinstance(value, dict)
        )
        reader_total = int((operations.get("common_reader") or {}).get("total_tokens", 0) or 0)
        if native_total + reader_total != operation_total:
            warn("query_usage_unclassified_operation", "Query phase contains unclassified operation usage")
    judge_usage = usage.get("judge_phase") or {}
    judge_operations = (usage.get("operations") or {}).get("judge") or {}
    if isinstance(judge_operations, dict) and judge_operations:
        judge_operation_total = sum(
            int((value or {}).get("total_tokens", 0) or 0)
            for value in judge_operations.values() if isinstance(value, dict)
        )
        if judge_operation_total != int(judge_usage.get("total_tokens", 0) or 0):
            warn("judge_usage_operation_mismatch", "Judge phase tokens differ from judge operation totals")
        if set(judge_operations) != {"common_judge"}:
            warn("judge_usage_unclassified_operation", "Judge phase contains an operation other than common_judge")

    query_paths = sorted(run_dir.glob("*_query_answer.json"))
    if query_paths:
        query_payload = json.loads(query_paths[0].read_text(encoding="utf-8"))
        try:
            check_no_credential_fields(query_payload, "query_answer")
        except ValueError as exc:
            warn("credential_field_detected", "Credential-shaped query metadata was detected after serialization", error=str(exc))
        queries = query_payload.get("queries") or []
        primary, judged = 0, 0
        configured_execute = set(execute_categories) if execute_categories is not None else None
        for query in queries:
            if not isinstance(query, dict):
                continue
            details = query.get("evaluation_details") or {}
            category = details.get("category") if isinstance(details, dict) else None
            if configured_execute is not None and category not in configured_execute:
                raise ValueError("Query-answer artifact contains a query outside execute_categories")
            verdict = details.get("common_judge") if isinstance(details, dict) else None
            configured_primary = set((result.get("run_metadata", {}).get("primary_categories") or [1, 2, 3, 4]))
            if category in configured_primary:
                primary += 1
                judged += int(isinstance(verdict, dict))
            if category == 5 and not bool((result.get("run_metadata", {}).get("judge") or {}).get("include_adversarial", False)) and verdict is not None:
                raise ValueError("Default category-5 policy must not attach a common judge verdict")
        score_summary = result.get("score_summary") or {}
        judge_count = score_summary.get("llm_judge_query_count_cat_1_4", score_summary.get("selected_primary_judge_query_count"))
        if judge_count is not None and int(judge_count) != judged:
            warn("judge_coverage_mismatch", "Reported common-judge count differs from query verdicts")
        # A dry run intentionally has synthetic reader outputs and skips the
        # provider judge. Every completed non-dry primary row must carry the
        # common verdict written by _judge_results().
        judge_cfg = (result.get("run_metadata", {}).get("judge") or {})
        if not dry_run and not retrieval_only and judged != primary and judge_cfg.get("required") is True:
            raise ValueError("Required common-judge verdicts are missing for primary queries")
        if not dry_run and not retrieval_only and judged != primary and judge_cfg.get("enabled", True) is not False:
            warn("judge_incomplete", "Common judge coverage is partial", judged=judged, primary=primary)

        native_records = retrieval.get("records") if isinstance(retrieval, dict) else None
        if isinstance(native_records, dict):
            by_query_id = {
                str(record.get("query_id")): record
                for record in native_records.values() if isinstance(record, dict)
            }
            for query in queries:
                if not isinstance(query, dict):
                    continue
                details = query.get("evaluation_details") or {}
                record = by_query_id.get(str(query.get("query_id")))
                if not isinstance(details, dict) or not isinstance(record, dict):
                    continue
                for key in ("rendered_evidence_sha256", "reader_request_identity"):
                    if details.get(key) != record.get(key):
                        raise ValueError(f"Reader cache identity mismatch for query {query.get('query_id')}")
                timing = query.get("timing") or {}
                if (
                    details.get("protocol") == "native_unified"
                    and isinstance(timing, dict)
                    and (timing.get("kind") or timing.get("query_time_kind")) == "end_to_end_local"
                ):
                    warn("query_timing_label_mismatch", "Native retrieval-only timing is labelled as end-to-end local")

    answer_path = run_dir / "native_unified_reader_answers.json"
    if answer_path.is_file() and isinstance(retrieval.get("records"), dict):
        answers = json.loads(answer_path.read_text(encoding="utf-8")).get("answers") or {}
        try:
            check_no_credential_fields(answers, "reader_answers")
        except ValueError as exc:
            warn("credential_field_detected", "Credential-shaped reader metadata was detected after serialization", error=str(exc))
        for request_id, record in retrieval["records"].items():
            answer = answers.get(request_id)
            if not isinstance(answer, dict):
                if not query_paths:
                    raise ValueError(f"Reader cache lacks retrieval request {request_id}")
                warn("reader_cache_incomplete", "Reader cache is missing a retrieval request; resume may re-call the reader", request_id=request_id)
                continue
            if answer.get("request_identity") != record.get("reader_request_identity"):
                raise ValueError(f"Reader cache request identity mismatch for {request_id}")
            if answer.get("rendered_evidence_sha256") != record.get("rendered_evidence_sha256"):
                raise ValueError(f"Reader cache evidence identity mismatch for {request_id}")

    execution = run_config.get("execution") or {}
    if execution.get("stage") == "query":
        source = execution.get("memory_source_run_dir")
        if not isinstance(source, str) or not source:
            raise ValueError("Native-Unified query stage lacks its source memory run")
        snapshot_check = _validate_snapshot_manifest(Path(source))
        current_identity = (result.get("run_metadata") or {}).get("build_identity")
        if current_identity != snapshot_check["build_identity"]:
            raise ValueError("Native-Unified query stage uses an incompatible memory build")
        source_manifest_path = Path(source) / "native_unified_memory_manifest.json"
        if source_manifest_path.is_file():
            source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
            if (
                source_manifest.get("implementation_identity")
                and (result.get("run_metadata") or {}).get("implementation_identity")
                and source_manifest["implementation_identity"] != result["run_metadata"]["implementation_identity"]
            ):
                raise ValueError("Native-Unified query stage implementation identity mismatch with memory source")

    for stage in ((result.get("run_metadata", {}).get("stage_usage") or {}).get("batch_stages") or []):
        if not isinstance(stage, dict):
            continue
        if stage.get("per_request_latency_unavailable_for_batch") is False and not stage.get("per_request_latency_seconds"):
            warn("batch_latency_missing", "Batch stage has no per-request latency measurements")
    if not dry_run and execution.get("stage") != "memory" and retrieval_only:
        if not query_paths:
            raise ValueError("Retrieval-only Native-Unified run lacks query diagnostics")
        if any(
            (query.get("evaluation_details") or {}).get("evaluation_status") != "retrieval_only"
            or query.get("model_output", "") != ""
            or query.get("score") is not None
            for query in queries if isinstance(query, dict)
        ):
            raise ValueError("Retrieval-only Native-Unified query rows must remain unscored and unanswered")
    elif not dry_run and execution.get("stage") != "memory":
        if (result.get("run_metadata") or {}).get("backend_capability", {}).get("native_unified_support") != "supported":
            raise ValueError("Unverified native backend cannot produce a comparable score")
        if not query_paths or not answer_path.is_file() or not (run_dir / "native_unified_judge_cache.json").is_file():
            raise ValueError("Completed run lacks reader, query, or judge artifacts")
        if len(queries) != coverage.get("expected_query_count"):
            raise ValueError("Completed run lacks expected query answers")
        if not isinstance(answers, dict) or len(answers) != len(records):
            raise ValueError("Completed run lacks expected reader answers")
        for record in records:
            if record.get("effective_evidence_budget_tokens") != budget or record.get("backend_budget_override") is not False:
                raise ValueError("Retrieval record has an invalid final evidence budget")
            if "retrieval_unit" not in record or "top_k" not in record or "final_evidence_truncated" not in record:
                raise ValueError("Retrieval record lacks effective retrieval settings")
            for evidence in record.get("evidence") or []:
                if not evidence.get("source_turn_ids"):
                    raise ValueError("Retrieved evidence lacks source-turn provenance")
        for query in queries:
            if not isinstance(query, dict) or not str(query.get("model_output") or "").strip():
                raise ValueError("Completed run lacks a reader answer")
        stage_usage = (result.get("run_metadata") or {}).get("stage_usage") or {}
        reader_usage = (stage_usage.get("answer_generation") or {}).get("usage") or {}
        judge_usage = (stage_usage.get("judge") or {}).get("usage") or {}
        if not reader_usage.get("call_count") or not judge_usage.get("call_count"):
            raise ValueError("Completed run lacks reader or judge stage usage")
        if judged != primary:
            raise ValueError("Completed run lacks common judge verdicts")
    return {
        "status": "passed_with_warnings" if warnings else "passed",
        "executed_query_count": coverage.get("executed_query_count"),
        "context_budget_tokens": budget,
        "rendered_context_token_coverage_count": context_coverage,
        "llm_total_tokens": total,
        "warnings": warnings,
    }


def validate_native_unified_memory_stage(run_dir: Path) -> Dict[str, Any]:
    """Validate a memory-only stage without requiring query artifacts."""
    run_dir = Path(run_dir)
    snapshot_check = _validate_snapshot_manifest(run_dir)
    build_paths = list(run_dir.glob("*_memory_build.json"))
    if len(build_paths) != 1:
        raise ValueError("Native-Unified memory-build artifact is absent")
    try:
        build = json.loads(build_paths[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Native-Unified memory-build artifact is invalid") from exc
    warnings = []
    try:
        check_no_credential_fields(build, "memory_build")
    except ValueError as exc:
        warnings.append({"severity": "warning", "code": "credential_field_detected", "message": str(exc)})
    if (build.get("build_summary") or {}).get("reporting_kind") != "native_unified":
        raise ValueError("Memory-build artifact does not use the Native-Unified schema")
    units = build.get("units")
    if not isinstance(units, list) or len(units) != snapshot_check["snapshot_count"]:
        raise ValueError("Native-Unified memory-build units do not match snapshots")
    required = {"reporting_kind", "unit_id", "context_id", "snapshot_path", "restored_from_snapshot"}
    for unit in units:
        if not isinstance(unit, dict) or unit.get("reporting_kind") != "native_unified":
            raise ValueError("Native-Unified memory-build unit has an invalid reporting kind")
        if not required.issubset(unit):
            raise ValueError("Native-Unified memory-build unit lacks audit fields")
        for field in ("session_count", "canonical_source_turn_count", "native_memory_item_count", "build_wall_time_seconds", "backend_build_metadata", "memorize_usage_delta"):
            if field not in unit:
                warnings.append({"severity": "warning", "code": "memory_diagnostic_missing", "message": f"Optional memory diagnostic is unavailable: {field}"})
        for field in ("session_count", "canonical_source_turn_count"):
            value = unit.get(field)
            if value is not None and (not isinstance(value, int) or value < 0):
                warnings.append({"severity": "warning", "code": "memory_diagnostic_invalid", "message": f"Optional memory diagnostic is invalid: {field}"})
        wall = unit.get("build_wall_time_seconds")
        if wall is not None and (not isinstance(wall, (int, float)) or wall < 0):
            warnings.append({"severity": "warning", "code": "memory_diagnostic_invalid", "message": "Optional memory build wall time is invalid"})
    return {**snapshot_check, "warnings": warnings}
