#!/usr/bin/env python3
"""Offline final-source reanalysis and paired MemFolio reports; no model calls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.locomo.dataset import LoCoMoDataset
from benchmarks.locomo.native_unified.canonical import canonical_conversation
from benchmarks.locomo.native_unified.retrieval import evidence_recall
from benchmarks.locomo.native_unified.support import delivered_support, final_rendering_error, gold_units, support_summary, unavailable
from src.result import resolve_retrieval_records

COUNT_TOKEN_FIELDS = (
    "native_retrieved_item_count", "packed_item_count", "selected_candidate_count",
    "selected_claim_count", "selected_episode_count", "selected_turn_count",
    "effective_selected_turn_count", "effective_retrieved_record_count",
    "included_claim_count", "included_episode_count", "raw_evidence_kept_turn_count",
    "raw_evidence_anchor_token_usage", "raw_evidence_neighbor_token_usage",
    "raw_evidence_estimated_tokens_used", "structured_scaffold_token_count",
    "raw_evidence_text_tokens", "rendered_context_tokens", "selected_context_tokens",
    "included_context_tokens", "context_budget_tokens", "raw_evidence_token_budget",
    "context_truncated", "final_evidence_truncated", "final_context_truncated_source_block_count",
    "final_evidence_turns_removed_by_context_budget_count", "final_evidence_blocks_removed_by_context_budget_count",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def keyed(rows):
    result = {}
    for row in rows:
        key = (str(row.get("context_id")), str(row["query_id"]))
        if key in result:
            raise ValueError(f"duplicate query identity: {key}")
        result[key] = row
    return result


def load_run(path):
    root = path if path.is_dir() else path.parent
    config = read(root / "run_config.json") if (root / "run_config.json").exists() else {}
    queries = {}
    query_paths = list(root.glob("*query_answer.json")) if path.is_dir() else [path]
    if len(query_paths) > 1:
        raise ValueError("multiple answer artifacts: specify the query_answer file")
    if query_paths:
        raw = query_paths[0].read_text(encoding="utf-8")
        try:
            payload = json.loads(raw)
            rows = payload if isinstance(payload, list) else payload.get("queries", payload.get("results", []))
        except json.JSONDecodeError:
            rows = []
            for line in raw.splitlines():
                if line.strip():
                    envelope = json.loads(line)
                    row = dict(envelope.get("result", envelope))
                    row.setdefault("context_id", envelope.get("context_id"))
                    rows.append(row)
        queries = keyed(rows)
    native_path = root / "native_unified_retrieval.json"
    if native_path.exists():
        records = keyed(read(native_path).get("records", {}).values())
    else:
        paths = list(root.glob("*retrieval_records.json"))
        if len(paths) > 1:
            raise ValueError("multiple legacy retrieval artifacts")
        records = keyed(resolve_retrieval_records(read(paths[0]))) if paths else {}
    return config, queries, records


def sources(path):
    if path is None:
        return {}, {}
    dataset = LoCoMoDataset(path.parent, {"data_file": path.name, "include_images": True})
    dataset.load()
    turns, queries = {}, {}
    for unit in dataset.get_evaluation_units():
        context = str(unit.context_id)
        turns[context] = canonical_conversation(context, unit.sessions_to_inject,
                       unit.metadata["speaker_a"], unit.metadata["speaker_b"]).turns
        for query in unit.queries_to_evaluate:
            queries[(context, str(query.query_id))] = query
    return turns, queries


def mean_available(values):
    values = [float(v) for v in values if isinstance(v, (int, float))]
    return {"mean": sum(values) / len(values) if values else None, "availability_count": len(values)}


def stage_support(identities, units):
    if not isinstance(identities, list) or units is None:
        return {"available": False}
    if any(not isinstance(i, dict) or "turn_id" not in i or "source_session_id" not in i for i in identities):
        return {"available": False}
    keys = {(str(i["source_session_id"]), str(i["turn_id"])) for i in identities}
    matched = sum((key[1], key[2]) in keys for key in units)
    return {"available": True, "provenance_gold_turn_recall": matched / len(units),
            "distinct_source_turn_count": len(keys)}


def token_composition(evidence, recorded, expected):
    result = {"recorded_tokenizer": recorded, "available": False}
    if not recorded or not recorded.get("name"):
        result["reason"] = "run tokenizer metadata unavailable"
        return result
    if expected and expected != recorded["name"]:
        result["reason"] = "requested tokenizer differs from historical tokenizer"
        return result
    import tiktoken
    version = recorded.get("version", recorded.get("tiktoken_version"))
    if version != getattr(tiktoken, "__version__", "unknown"):
        result["reason"] = "historical tokenizer version mismatch or unavailable"
        return result
    # tiktoken downloads an uncached vocabulary. This CLI must stay offline.
    from tiktoken.registry import ENCODINGS
    if recorded["name"] not in ENCODINGS:
        hashes = {"cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
                  "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"}
        url = f"https://openaipublic.blob.core.windows.net/encodings/{recorded['name']}.tiktoken"
        cache_dir = os.environ.get("TIKTOKEN_CACHE_DIR", os.environ.get("DATA_GYM_CACHE_DIR", str(Path(tempfile.gettempdir()) / "data-gym-cache")))
        cache = Path(cache_dir) / hashlib.sha1(url.encode()).hexdigest()
        if (not cache_dir or recorded["name"] not in hashes or not cache.is_file()
                or hashlib.sha256(cache.read_bytes()).hexdigest() != hashes[recorded["name"]]):
            result["reason"] = "historical tokenizer vocabulary unavailable offline"
            return result
    try:
        encoding = tiktoken.get_encoding(recorded["name"])
    except ValueError:
        result["reason"] = "historical tokenizer not supported offline"
        return result
    if evidence is None:
        result["reason"] = "final evidence unavailable"
        return result
    compact = raw = unknown = 0
    for block in evidence:
        tokens = len(encoding.encode(block["text"]))
        meta = block.get("metadata") or {}
        if meta.get("source_turn_entries"):
            raw += tokens
        elif meta.get("provenance_basis") in {"claim_evidence_refs", "episode_archive"}:
            compact += tokens
        else:
            unknown += tokens
    result.update(available=True, compact_block_tokens=compact, raw_source_block_tokens=raw,
                  unclassified_block_tokens=unknown,
                  note="block tokens include native headers; outer renderer overhead is separate")
    return result


def analyze(path, dataset_path=None, expected_tokenizer=None):
    config, answers, records = load_run(path)
    if dataset_path is None:
        data = config.get("dataset_config", {}).get("data", {})
        candidate = Path(data.get("root_dir", "")) / data.get("data_file", "")
        dataset_path = candidate if candidate.is_file() else None
    turns, annotations = sources(dataset_path)
    run_tokenizer = config.get("native_unified", {}).get("budgeting_tokenizer", {})
    rows = []
    for key in sorted(set(answers) | set(records)):
        answer, record = answers.get(key, {}), records.get(key, {})
        details = answer.get("evaluation_details", answer.get("details", {}))
        diagnostic = record.get("native_metadata", {}).get("method_retrieval", record.get("method_retrieval", details.get("method_retrieval", {})))
        evidence = record.get("evidence", diagnostic.get("final_source_evidence"))
        query = annotations.get(key)
        gold = query.evidence if query else record.get("gold_evidence_annotations")
        # Old attached-ID gold annotations allow provenance reanalysis, but
        # delivered support still requires authoritative source dialogue.
        previous = details.get("locomo_retrieval_quality", record.get("retrieval_quality", {})) or {}
        if gold is None:
            gold = previous.get("gold_turn_ids")
        gold_ids = [g.get("turn_id", g.get("source_turn_id")) if isinstance(g, dict) else g for g in gold or []]
        quality = evidence_recall(gold_ids, [i for b in evidence or [] for i in b.get("source_turn_ids", [])]) if evidence is not None else dict(previous)
        support = delivered_support(gold, evidence, turns.get(key[0]), key[0])
        if evidence is not None and "evidence" in record:
            renderer = record.get("renderer_version", config.get("native_unified", {}).get("renderer_version"))
            error = final_rendering_error(evidence, record.get("rendered_evidence_sha256"), renderer)
            if error:
                support = unavailable(error)
        quality.update(support)
        try:
            units = gold_units(gold, turns.get(key[0]), key[0])
        except (ValueError, TypeError, KeyError):
            units = None
        stages = {}
        for name, candidates in diagnostic.get("retrieval_stage_candidates", {}).items():
            identities = [i for c in candidates for i in c["source_identities"]] if all("source_identities" in c for c in candidates) else None
            stages[name] = stage_support(identities, units)
        for name, identities in diagnostic.get("support_stage_source_identities", {}).items():
            stages[name] = stage_support(identities, units)
        anchors = diagnostic.get("raw_evidence_resolved_anchors")
        stages["anchor_projection"] = stage_support(anchors, units)
        for name in ("candidate_retrieval", "final_memory_object_selection", "source_projection", "expansion", "pre_internal_packing"):
            stages.setdefault(name, {"available": False})
        for name in ("post_candidate_count", "temporally_reranked_union", "merged_semantic_union", "pre_candidate_truncation_fused"):
            if name in stages:
                stages["candidate_retrieval"] = {**stages[name], "recorded_stage": name}
                break
        stages["final_packing"] = {"available": support["delivered_support_available"],
                                    "delivered_gold_turn_recall": support["delivered_gold_turn_recall"]}
        losses = {}
        order = ["candidate_retrieval", "final_memory_object_selection", "anchor_projection",
                 "source_projection", "expansion", "pre_internal_packing", "final_packing"]
        for first, last in zip(order, order[1:]):
            a, b = stages[first], stages[last]
            av = a.get("provenance_gold_turn_recall", a.get("delivered_gold_turn_recall"))
            bv = b.get("provenance_gold_turn_recall", b.get("delivered_gold_turn_recall"))
            losses[first + "_to_" + last] = av - bv if a.get("available") and b.get("available") else None
        stats = {k: v for k, v in {**diagnostic, **record}.items()
                 if k in COUNT_TOKEN_FIELDS
                 and isinstance(v, (int, float, bool))}
        score = details.get("official_f1")
        if score is None and details.get("metric") == "locomo_f1":
            score = details.get("f1_score", answer.get("score"))
        judge = details.get("common_judge", {})
        recorded = record.get("budgeting_tokenizer", run_tokenizer)
        flags = []
        if recorded.get("fallback_to_cl100k_base") or run_tokenizer.get("fallback_to_cl100k_base"):
            flags.append("historical budgeting used cl100k_base fallback; budgets preserved")
        internal = diagnostic.get("context_tokenizer", {}).get("name")
        if internal and recorded.get("name") and internal != recorded["name"]:
            flags.append("internal context tokenizer differs from outer budgeting tokenizer")
        rows.append({"context_id": key[0], "query_id": key[1], "category": details.get("category", record.get("category", getattr(query, "category", None))),
                     "answer_f1": score if details.get("evaluation_status", answer.get("evaluation_status")) != "retrieval_only" else None,
                     "judge_score": judge.get("score"), "support": quality, "stages": stages,
                     "support_loss": losses, "counts_tokens_truncation": stats,
                     "retained_block_counts": dict(Counter(b.get("native_type", "unknown") for b in evidence)) if evidence is not None else None,
                     "tokenizer_flags": flags,
                     "token_composition": token_composition(evidence, recorded, expected_tokenizer)})
    primary = [r for r in rows if r["category"] in (1, 2, 3, 4)]
    summary = support_summary(r["support"] for r in primary)
    summary.update(query_count=len(rows), primary_query_count=len(primary),
                   provenance_gold_turn_recall=mean_available(r["support"].get("evidence_recall_at_context_budget") for r in primary),
                   answer_f1=mean_available(r["answer_f1"] for r in primary),
                   unavailable_reasons=dict(Counter(r["support"].get("delivered_support_unavailable_reason") for r in primary if not r["support"].get("delivered_support_available"))),
                   token_composition_unavailable_reasons=dict(Counter(r["token_composition"].get("reason") for r in rows if not r["token_composition"]["available"])))
    summary["tokenizer_flags"] = dict(Counter(f for r in rows for f in r["tokenizer_flags"]))
    stage_names = sorted({s for r in rows for s in r["stages"]})
    summary["stages"] = {name: {"availability_count": sum(r["stages"].get(name, {}).get("available", False) for r in primary),
                        **mean_available(r["stages"].get(name, {}).get("provenance_gold_turn_recall", r["stages"].get(name, {}).get("delivered_gold_turn_recall")) for r in primary)} for name in stage_names}
    summary["stage_definition"] = "pre-delivery stages measure potential annotated-turn provenance; final packing verifies original source text"
    summary["support_loss"] = {name: mean_available(r["support_loss"].get(name) for r in primary)
                               for name in sorted({n for r in rows for n in r["support_loss"]})}
    summary["support_loss_definition"] = "earlier coverage minus later coverage; negative values are gains; expansion excludes residual source blocks"
    summary["counts_tokens_truncation"] = {name: mean_available(r["counts_tokens_truncation"].get(name) for r in rows)
                     for name in sorted({name for r in rows for name in r["counts_tokens_truncation"]})}
    summary["token_composition"] = {name: mean_available(r["token_composition"].get(name) for r in rows)
                                   for name in ("compact_block_tokens", "raw_source_block_tokens", "unclassified_block_tokens")}
    summary["retained_block_counts"] = {
        name: mean_available(r["retained_block_counts"].get(name, 0) if r["retained_block_counts"] is not None else None for r in rows)
        for name in sorted({name for r in rows for name in r["retained_block_counts"] or {}})
    }
    return {"path": str(path), "dataset": str(dataset_path) if dataset_path else None,
            "recorded_tokenizer": run_tokenizer, "summary": summary, "queries": rows}


def paired(before, after, samples=2000, seed=0):
    a, b = keyed(before["queries"]), keyed(after["queries"])
    differences = []
    scoped_pairs = {key for key in a.keys() & b.keys() if key[0] != "None"}
    for key in sorted(scoped_pairs):
        x, y = a[key], b[key]
        if x["category"] != y["category"]:
            raise ValueError(f"paired category mismatch: {key}")
        row = {"context_id": key[0], "query_id": key[1], "category": x["category"]}
        for field in ("answer_f1", "judge_score", "delivered_gold_turn_recall", "complete_delivered_support"):
            xx = x.get(field, x["support"].get(field)); yy = y.get(field, y["support"].get(field))
            row[field + "_difference"] = yy - xx if isinstance(xx, (int, float)) and isinstance(yy, (int, float)) else None
        differences.append(row)
    fields = [f + "_difference" for f in ("answer_f1", "judge_score", "delivered_gold_turn_recall", "complete_delivered_support")]
    def grouped(key):
        groups = defaultdict(list)
        for row in differences:
            groups[str(row[key])].append(row)
        return {g: {f: mean_available(r[f] for r in rows) for f in fields} for g, rows in groups.items()}
    intervals = {}
    rng = random.Random(seed)
    for field in ("answer_f1_difference", "judge_score_difference"):
        groups = defaultdict(list)
        for row in differences:
            if row["category"] in (1, 2, 3, 4) and row[field] is not None:
                groups[row["context_id"]].append(row[field])
        values = [sum(v) / len(v) for v in groups.values()]
        draws = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples)) if len(values) >= 2 else []
        intervals[field] = {"available": bool(draws), "conversation_count": len(values),
                            "estimate": sum(values) / len(values) if values else None,
                            "ci_95": [draws[int(.025 * (samples - 1))], draws[int(.975 * (samples - 1))]] if draws else None}
    return {"matched_query_count": len(differences), "baseline_only_count": len(a.keys() - b.keys()),
            "candidate_only_count": len(b.keys() - a.keys()), "by_category": grouped("category"),
            "unscoped_pair_count": len((a.keys() & b.keys()) - scoped_pairs),
            "by_conversation": grouped("context_id"), "bootstrap": intervals, "bootstrap_samples": samples, "seed": seed,
            "bootstrap_definition": "paired primary-category conversation means, equal conversation weights, percentile cluster bootstrap",
            "queries": differences}


def markdown(report):
    lines = ["# MemFolio offline support analysis", "", "Verified support uses all primary questions in the run. Complete support uses only verifiable annotations.", "",
             "| Run | Primary queries | Verified support | Delivered recall | Complete support | Available | Provenance recall | Answer F1 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for run in report["runs"]:
        s = run["summary"]
        lines.append(f"| {run['path']} | {s['primary_query_count']} | {s['verified_source_support']} | {s['delivered_gold_turn_recall']} | {s['complete_delivered_support']} | {s['delivered_gold_turn_recall_availability_count']} | {s['provenance_gold_turn_recall']['mean']} | {s['answer_f1']['mean']} |")
        lines += ["", f"Unavailable support: `{json.dumps(s['unavailable_reasons'], sort_keys=True)}`",
                  f"Tokenizer flags: `{json.dumps(s['tokenizer_flags'], sort_keys=True)}`",
                  f"Unavailable token composition: `{json.dumps(s['token_composition_unavailable_reasons'], sort_keys=True)}`",
                  "", "Stage coverage, support loss and availability:", "", "```json", json.dumps({"stages": s['stages'], "loss": s['support_loss']}, indent=2), "```",
                  "", "Counts, tokens and truncation:", "", "```json", json.dumps({**s['counts_tokens_truncation'], **s['token_composition'], "retained_blocks": s['retained_block_counts']}, indent=2), "```"]
    if "paired" in report:
        lines += ["", "Paired candidate minus baseline differences:", "", "```json",
                  json.dumps({k: v for k, v in report['paired'].items() if k != 'queries'}, indent=2), "```"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--dataset", type=Path, help="original LoCoMo JSON; defaults to run-recorded path")
    parser.add_argument("--expect-tokenizer", help="flag historical tokenizer mismatch; never repack")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    report = {"runs": [analyze(args.baseline, args.dataset, args.expect_tokenizer)]}
    if args.candidate:
        report["runs"].append(analyze(args.candidate, args.dataset, args.expect_tokenizer))
        report["paired"] = paired(*report["runs"], args.bootstrap_samples, args.seed)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(markdown(report), encoding="utf-8")
    if not args.json and not args.markdown:
        print(json.dumps({"runs": [{k: v for k, v in r.items() if k != "queries"} for r in report["runs"]],
                          **({"paired": {k: v for k, v in report["paired"].items() if k != "queries"}} if "paired" in report else {})}, indent=2))


if __name__ == "__main__":
    main()
