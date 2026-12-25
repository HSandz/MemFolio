"""Build the final MemFolio answer context."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple

from utils.llm_client import format_messages

from ..prompts import build_effective_answer_system_prompt
from ..schemas import EvidenceRef
from .rendering import (
    fit_context,
    render_episode_evidence,
    render_selected_claim_evidence,
    select_claim_evidence,
    select_global_episode_evidence,
    select_joint_episode_evidence,
    select_soft_support_global_episode_evidence,
    selected_claim_evidence_turn_keys,
)

def _compile_query_context(agent, question, system_message, store, selected, retrieval_extra, query_vectors, neutral_answer_contract, effective_prompt_contract_sha256, answer_grounding_instruction):
    query_vector = query_vectors[0]
    selected_memory_items = [item for item in selected if item["type"] != "turn"]
    selected_turn_items = [item for item in selected if item["type"] == "turn"]
    selection_order = sorted(
        selected,
        key=lambda item: (int(item.get("selection_rank", item.get("selected_rank", 10 ** 9))), str(item["id"])),
    )
    selection_memory_items = [item for item in selection_order if item["type"] != "turn"]
    selection_turn_items = [item for item in selection_order if item["type"] == "turn"]
    selected_claims = [store.claims[item["id"]] for item in selection_memory_items if item["type"] == "state_claim"]
    selected_claim_evidence = dict(retrieval_extra.pop("selected_claim_evidence", {}))
    claimed_turns = set()
    # Immutable-turn vectors are persisted with the store.  Key them by the
    # renderer's source identity so evidence selection avoids re-embedding.
    turn_vector_cache = agent._persisted_turn_vector_cache(store)
    if agent.inject_source_evidence:
        for claim in selected_claims:
            selections = selected_claim_evidence.get(claim.claim_id)
            if selections is None:
                selections = select_claim_evidence(
                    claim,
                    store.episodes,
                    query_vector,
                    agent._embedder,
                    agent.max_source_excerpts_per_claim,
                    turn_vector_cache=turn_vector_cache,
                    query_vectors=query_vectors,
                )
                selected_claim_evidence[claim.claim_id] = selections
            claimed_turns.update(selected_claim_evidence_turn_keys(selections))
    selected_episodes = [
        (int(item.get("selection_rank", item.get("selected_rank", index + 1))), store.episodes[item["id"]])
        for index, item in enumerate(selection_memory_items)
        if item["type"] == "episode"
    ]
    indexed_turns = []
    direct_turn_anchors = []
    indexed_turn_keys = set()
    for item in selected_turn_items:
        episode, turn = store.turn_for_key(item["id"])
        if episode is None or turn is None:
            continue
        key = (episode.episode_id, turn.turn_id)
        if key in claimed_turns or key in indexed_turn_keys:
            continue
        indexed_turn_keys.add(key)
        indexed_turns.append((item, episode, turn))
    for item in selection_turn_items:
        episode, turn = store.turn_for_key(item["id"])
        if episode is not None and turn is not None:
            direct_turn_anchors.append((episode, turn))
    excluded_episode_turns = claimed_turns | indexed_turn_keys
    joint_support_candidate_count = joint_support_reserved_count = 0
    joint_global_fill_count = joint_support_deduplicated_count = 0
    selected_episode_support_turn_ids: List[str] = []
    soft_support_details: Dict[str, Any] = {}
    excerpt_mode = agent._retrieval_config.get("episode_excerpt_mode", "global")
    if excerpt_mode == "joint":
        # Collect first, then globally rank support turns.  Reservation is
        # based on query-turn relevance, never selected-episode order.
        support_candidates = []
        selected_by_id = {item["id"]: item for item in selected_memory_items if item["type"] == "episode"}
        for rank, episode in selected_episodes:
            item = selected_by_id[episode.episode_id]
            support_key = item.get("episode_support_turn_id")
            support_episode, support_turn = store.turn_for_key(support_key) if support_key else (None, None)
            if support_episode is not None and support_episode.episode_id == episode.episode_id and support_turn is not None:
                support_candidates.append((rank, episode, support_turn, float(item.get("episode_support_turn_score", 0.0))))
        episode_evidence_by_id, joint_details = select_joint_episode_evidence(
            selected_episodes, support_candidates, query_vector, agent._embedder,
            agent.max_episode_source_excerpts_total, excluded_episode_turns,
            query_vectors=query_vectors, turn_vector_cache=turn_vector_cache,
        )
        joint_support_candidate_count = joint_details["support_candidate_count"]
        joint_support_deduplicated_count = joint_details["support_deduplicated_count"]
        support_keys = joint_details["support_turn_keys"]
        joint_support_reserved_count = joint_details["support_reserved_count"]
        selected_episode_support_turn_ids = [f"{episode_id}:{turn_id}" for episode_id, turn_id in support_keys][:32]
        joint_global_fill_count = joint_details["global_fill_count"]
        episode_evidence_candidate_turn_count = joint_details["global_candidate_count"]
        episode_evidence_deduplicated_against_claim_count = joint_details["global_deduplicated_count"]
    elif excerpt_mode == "soft_support_global":
        support_turn_keys = set()
        selected_by_id = {item["id"]: item for item in selected_memory_items if item["type"] == "episode"}
        for _rank, episode in selected_episodes:
            support_key = selected_by_id[episode.episode_id].get("episode_support_turn_id")
            support_episode, support_turn = store.turn_for_key(support_key) if support_key else (None, None)
            if support_episode is not None and support_episode.episode_id == episode.episode_id and support_turn is not None:
                support_turn_keys.add((episode.episode_id, support_turn.turn_id))
        episode_evidence_by_id, soft_support_details = select_soft_support_global_episode_evidence(
            selected_episodes,
            query_vector,
            agent._embedder,
            agent.max_episode_source_excerpts_total,
            support_turn_keys,
            float(agent._retrieval_config.get("episode_support_turn_bonus", .05)),
            excluded_episode_turns,
            query_vectors=query_vectors,
            turn_vector_cache=turn_vector_cache,
        )
        episode_evidence_candidate_turn_count = soft_support_details["eligible_candidate_count"]
        episode_evidence_deduplicated_against_claim_count = soft_support_details["deduplicated_count"]
        selected_episode_support_turn_ids = [
            f"{item['episode_id']}:{item['turn_id']}"
            for item in soft_support_details.get("selected", []) if item["is_support_turn"]
        ][:32]
    else:
        episode_evidence_by_id, episode_evidence_candidate_turn_count, episode_evidence_deduplicated_against_claim_count = select_global_episode_evidence(
            selected_episodes, query_vector, agent._embedder, agent.max_episode_source_excerpts_total,
            excluded_episode_turns, query_vectors=query_vectors, turn_vector_cache=turn_vector_cache,
        )
    records = [
        agent._record(store, item, episode_evidence_by_id.get(item["id"]))
        for item in selected_memory_items
    ]
    records.extend(agent._turn_record(store, item) for item, _episode, _turn in indexed_turns)
    structured_blocks = [
        {
            "text": record["memory"],
            "kind": "state" if record["type"] == "state_claim" else "episode",
            "representation": "claim" if record["type"] == "state_claim" else "episode",
            "record_id": record["id"],
        }
        for record in records if record["type"] != "immutable_turn"
    ]
    claim_evidence_blocks = []
    if agent.inject_source_evidence:
        rendered_turns = set()
        for record in records:
            if record["type"] != "state_claim":
                continue
            rendered = render_selected_claim_evidence(selected_claim_evidence.get(record["id"], []), rendered_turns)
            record["selected_provenance_evidence"] = [item.metadata() for item in rendered]
            for item in rendered:
                episode = item.selection.episode
                excerpt = "\n".join(
                    f"  {turn.speaker} ({turn.timestamp or episode.recorded_at or 'unknown'}): {turn.text}"
                    + (f" [Shared image: {turn.image_caption}]" if turn.image_caption else "")
                    for turn in item.turns
                )
                claim_evidence_blocks.append({"text": f"[Supporting Evidence {episode.code or 'episode'} / session {episode.source_session_id}]\n{excerpt}", "kind": "source", "representation": "claim_evidence", "record_id": None, "provenance_record_id": record["id"], "provenance_evidence": item.metadata(), "source_session_id": str(episode.source_session_id), "source_turn_entries": [(episode.episode_id, turn.turn_id, f"  {turn.speaker} ({turn.timestamp or episode.recorded_at or 'unknown'}): {turn.text}" + (f" [Shared image: {turn.image_caption}]" if turn.image_caption else "")) for turn in item.turns]})
    episode_evidence_blocks = [
        {"text": render_episode_evidence(store.episodes[record["id"]], episode_evidence_by_id[record["id"]]), "kind": "source", "representation": "episode_excerpt", "record_id": record["id"], "source_session_id": str(store.episodes[record["id"]].source_session_id), "source_turn_entries": [(record["id"], turn.turn_id, f"  {turn.speaker} ({turn.timestamp or store.episodes[record['id']].recorded_at or 'unknown'}): {turn.text}" + (f" [Shared image: {turn.image_caption}]" if turn.image_caption else "")) for turn in episode_evidence_by_id[record["id"]]]}
        for record in records if record["type"] == "episode" and episode_evidence_by_id.get(record["id"])
    ]
    direct_turn_blocks = []
    for item, episode, turn in indexed_turns:
        text = (
            f"[Retrieved Immutable Evidence {episode.code or 'episode'} / session {episode.source_session_id}]\n"
            f"  {turn.speaker} ({turn.timestamp or episode.recorded_at or 'unknown'}): {turn.text}"
            + (f" [Shared image: {turn.image_caption}]" if turn.image_caption else "")
        )
        direct_turn_blocks.append({"text": text, "kind": "source", "representation": "direct_turn", "record_id": item["id"], "source_session_id": str(episode.source_session_id), "source_turn_entries": [(episode.episode_id, turn.turn_id, f"  {turn.speaker} ({turn.timestamp or episode.recorded_at or 'unknown'}): {turn.text}" + (f" [Shared image: {turn.image_caption}]" if turn.image_caption else ""))]})
    # Reconstruction is a presentation choice. Keep all selection and
    # provenance-aware deduplication above intact, including direct turns.
    reconstruction_enabled = agent._retrieval_config.get("provenance_reconstruction_enabled", True)
    raw_expansion_enabled = reconstruction_enabled and agent._retrieval_config.get("raw_evidence_expansion_enabled", False)
    if not reconstruction_enabled:
        claim_evidence_blocks = []
        episode_evidence_blocks = []
    expansion_blocks: List[Dict[str, Any]] = []
    expansion_diagnostics: Dict[str, Any] = {"raw_evidence_expansion_enabled": False}
    if raw_expansion_enabled:
        expansion_blocks, expansion_diagnostics = agent._expanded_raw_evidence_blocks(
            store, selected_claims, indexed_turns, episode_evidence_by_id, direct_turn_anchors,
            selected, question,
        )
    original_source_blocks = claim_evidence_blocks + episode_evidence_blocks + direct_turn_blocks
    original_source_turn_keys = {
        (episode_id, turn_id)
        for block in original_source_blocks
        for episode_id, turn_id, _line in block.get("source_turn_entries", [])
    }
    expanded_source_turn_keys = {
        (episode_id, turn_id)
        for block in expansion_blocks
        for episode_id, turn_id, _line in block.get("source_turn_entries", [])
    }

    def residual_source_block(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        entries = [
            entry for entry in block.get("source_turn_entries", [])
            if (entry[0], entry[1]) not in expanded_source_turn_keys
        ]
        if not entries:
            return None
        residual = dict(block)
        residual["source_turn_entries"] = entries
        residual["residual_source"] = True
        header = block["text"].split("\n", 1)[0]
        residual["text"] = header + "\n" + "\n".join(entry[2] for entry in entries)
        return residual

    residual_source_blocks = [
        residual for block in original_source_blocks
        if reconstruction_enabled and (residual := residual_source_block(block)) is not None
    ]
    # Claim provenance is broader than the normal excerpt subset. If a
    # selected anchor was never in an original source block and the raw
    # cap rejects it, give it one deterministic residual presentation.
    # This is not a duplicate-removal path: these keys had no prior copy.
    selected_item_by_id = {item["id"]: item for item in selected}
    claim_anchor_owners: Dict[Tuple[str, Any], List[Tuple[int, str, EvidenceRef]]] = defaultdict(list)
    for claim in selected_claims:
        rank = int(selected_item_by_id.get(claim.claim_id, {}).get(
            "selection_rank", selected_item_by_id.get(claim.claim_id, {}).get("selected_rank", 10 ** 9),
        ))
        for ref in claim.evidence:
            for turn_id in ref.source_turn_ids:
                claim_anchor_owners[(ref.episode_id, turn_id)].append((rank, claim.claim_id, ref))
    direct_anchor_records: Dict[Tuple[str, Any], str] = {}
    for item in selected_turn_items:
        episode, turn = store.turn_for_key(item["id"])
        if episode is not None and turn is not None:
            direct_anchor_records[(episode.episode_id, turn.turn_id)] = item["id"]
    supplemental_anchor_blocks: List[Dict[str, Any]] = []
    for anchor in sorted(
        expansion_diagnostics.get("raw_evidence_resolved_anchors", []),
        key=lambda row: (int(row["selection_rank"]), str(row["episode_id"]), str(row["turn_id"])),
    ):
        key = (anchor["episode_id"], anchor["turn_id"])
        if key in original_source_turn_keys or key in expanded_source_turn_keys:
            continue
        episode = store.episodes.get(anchor["episode_id"])
        if episode is None:
            continue
        turn = next((item for item in episode.turn_evidence if item.turn_id == anchor["turn_id"]), None)
        if turn is None:
            continue
        line = f"  {turn.speaker} ({turn.timestamp or episode.recorded_at or 'unknown'}): {turn.text}"
        if turn.image_caption:
            line += f" [Shared image: {turn.image_caption}]"
        anchor_types = set(anchor.get("anchor_types", []))
        if "claim_provenance" in anchor_types and claim_anchor_owners.get(key):
            _rank, claim_id, ref = min(
                claim_anchor_owners[key], key=lambda owner: (owner[0], owner[1], str(owner[2].episode_id))
            )
            supplemental_anchor_blocks.append({
                "text": f"[Supporting Evidence {episode.code or 'episode'} / session {episode.source_session_id}]\n{line}",
                "kind": "source", "representation": "claim_evidence", "record_id": None,
                "provenance_record_id": claim_id,
                "provenance_evidence": {"evidence": {
                    "source_uid": ref.source_session_id, "source_session_id": ref.source_session_id,
                    "episode_id": ref.episode_id, "source_turn_ids": [turn.turn_id],
                    "support_type": ref.support_type,
                }},
                "source_session_id": str(episode.source_session_id), "source_turn_entries": [(key[0], key[1], line)],
                "residual_source": True,
            })
        elif "direct_turn" in anchor_types and key in direct_anchor_records:
            supplemental_anchor_blocks.append({
                "text": f"[Retrieved Immutable Evidence {episode.code or 'episode'} / session {episode.source_session_id}]\n{line}",
                "kind": "source", "representation": "direct_turn",
                "record_id": direct_anchor_records[key], "source_session_id": str(episode.source_session_id),
                "source_turn_entries": [(key[0], key[1], line)], "residual_source": True,
            })
        elif "episode_support" in anchor_types:
            supplemental_anchor_blocks.append({
                "text": f"[Episode Evidence {episode.code or 'episode'} / session {episode.source_session_id}]\n{line}",
                "kind": "source", "representation": "episode_excerpt", "record_id": episode.episode_id,
                "source_session_id": str(episode.source_session_id), "source_turn_entries": [(key[0], key[1], line)],
                "residual_source": True,
            })
    residual_source_blocks.extend(supplemental_anchor_blocks)
    residual_source_turn_keys = {
        (episode_id, turn_id)
        for block in residual_source_blocks
        for episode_id, turn_id, _line in block.get("source_turn_entries", [])
    }
    answer_context_layout = agent._retrieval_config["answer_context_layout"]
    if raw_expansion_enabled:
        # Expansion replaces only exact source lines it actually rendered.
        # Raw-cap-rejected anchors stay available through residual blocks.
        if answer_context_layout == "evidence_first":
            blocks = expansion_blocks + residual_source_blocks + structured_blocks
        elif answer_context_layout == "memory_first":
            blocks = structured_blocks + expansion_blocks + residual_source_blocks
        else:
            blocks = []
            remaining = list(structured_blocks)
            sessions = []
            for block in expansion_blocks + residual_source_blocks:
                session = str(block.get("source_session_id") or block["text"].split(" / session ", 1)[-1].split("]", 1)[0])
                if session not in sessions:
                    sessions.append(session)
            for session in sessions:
                blocks.extend(block for block in expansion_blocks if str(block.get("source_session_id") or block["text"].split(" / session ", 1)[-1].split("]", 1)[0]) == session)
                blocks.extend(block for block in residual_source_blocks if str(block.get("source_session_id")) == session)
                matched = []
                for block in remaining:
                    record = next((row for row in records if row["id"] == block.get("record_id")), None)
                    if record and str(record.get("source_session_id")) == session:
                        matched.append(block)
                blocks.extend(matched)
                remaining = [block for block in remaining if block not in matched]
            blocks.extend(remaining)
    elif answer_context_layout == "memory_first":
        # Preserve the historical block sequence exactly for the default.
        blocks = structured_blocks + claim_evidence_blocks + episode_evidence_blocks + direct_turn_blocks
    elif answer_context_layout == "interleaved_provenance":
        blocks = []
        for record in records:
            if record["type"] == "immutable_turn":
                continue
            blocks.extend(block for block in structured_blocks if block["record_id"] == record["id"])
            if record["type"] == "state_claim":
                blocks.extend(block for block in claim_evidence_blocks if block["provenance_record_id"] == record["id"])
            else:
                blocks.extend(block for block in episode_evidence_blocks if block["record_id"] == record["id"])
        blocks.extend(direct_turn_blocks)
    else:
        blocks = claim_evidence_blocks + episode_evidence_blocks + direct_turn_blocks + structured_blocks
    for ordinal, block in enumerate(blocks, 1):
        block["ordinal"] = ordinal
    if neutral_answer_contract:
        instruction = "Retrieved conversational evidence:"
    else:
        instruction = "The retrieved memory contains conversational evidence. Ground personalized facts in it; use general domain knowledge only for reasoning, and say when personalized evidence is insufficient."
    answer_system = build_effective_answer_system_prompt(
        system_message, neutral_answer_contract=neutral_answer_contract,
        answer_grounding_instruction=answer_grounding_instruction,
    )
    included_blocks, included_tokens, included_block_details = fit_context(
        blocks, answer_system, instruction, question, agent.max_context_tokens,
        agent.max_tokens, agent.count_tokens, agent.truncate_to_tokens,
        return_block_details=True, evidence_budget_tokens=agent.evidence_budget_tokens,
    )
    structured_tokens_before = sum(
        agent.count_tokens(block["text"]) for block in structured_blocks
    )
    scaffold_diagnostics = {
        "structured_scaffold_mode": agent._retrieval_config["structured_scaffold_mode"],
        "structured_scaffold_full_episode_count": 0,
        "structured_scaffold_pointer_episode_count": 0,
        "structured_scaffold_full_direct_turn_count": 0,
        "structured_scaffold_pointer_direct_turn_count": 0,
        "structured_scaffold_tokens_before_deduplication": structured_tokens_before,
        "structured_scaffold_tokens_after_deduplication": structured_tokens_before,
        "structured_scaffold_tokens_saved": 0,
        "structured_scaffold_pointer_ids": [],
        "structured_scaffold_invariant_fallback_count": 0,
    }
    if agent._retrieval_config["structured_scaffold_mode"] == "provenance_dedup":
        # Suppression is authorized only by complete raw lines that survived
        # the final fitting pass, never by requested or pre-fit anchors.
        visible_raw_keys = {
            (episode_id, turn_id)
            for detail in included_block_details
            if detail["block"].get("kind") == "source" and not detail["truncated"]
            for episode_id, turn_id, _line in detail["block"].get("source_turn_entries", [])
        }
        pointer_ids = []
        replacement_blocks = []
        for block in structured_blocks:
            record = next((item for item in records if item["id"] == block["record_id"]), None)
            if record is None or record["type"] != "episode":
                replacement_blocks.append(block)
                continue
            episode = store.episodes.get(record["id"])
            support = episode_evidence_by_id.get(record["id"], [])
            support_keys = {(record["id"], turn.turn_id) for turn in support}
            if episode is None or not support_keys or not support_keys.issubset(visible_raw_keys):
                scaffold_diagnostics["structured_scaffold_full_episode_count"] += 1
                replacement_blocks.append(block)
                continue
            handle = episode.code or episode.episode_id
            turn_ids = ",".join(str(turn.turn_id) for turn in support)
            pointer = (
                f"[Episode pointer {handle} / session {episode.source_session_id}"
                f" @ {episode.recorded_at or 'unknown'}; support turns={turn_ids}]"
            )
            replacement_blocks.append({**block, "text": pointer})
            scaffold_diagnostics["structured_scaffold_pointer_episode_count"] += 1
            pointer_ids.append(record["id"])
        if pointer_ids:
            replacement_by_id = {block["record_id"]: block for block in replacement_blocks}
            blocks = [replacement_by_id.get(block.get("record_id"), block) for block in blocks]
            for ordinal, block in enumerate(blocks, 1):
                block["ordinal"] = ordinal
            included_blocks, included_tokens, included_block_details = fit_context(
                blocks, answer_system, instruction, question, agent.max_context_tokens,
                agent.max_tokens, agent.count_tokens, agent.truncate_to_tokens,
                return_block_details=True, evidence_budget_tokens=agent.evidence_budget_tokens,
            )
        structured_tokens_after = sum(
            agent.count_tokens(block["text"]) for block in replacement_blocks
        )
        scaffold_diagnostics.update({
            "structured_scaffold_tokens_after_deduplication": structured_tokens_after,
            "structured_scaffold_tokens_saved": structured_tokens_before - structured_tokens_after,
            "structured_scaffold_pointer_ids": pointer_ids[:64],
        })
    included_ids = [
        detail["block"]["record_id"] for detail in included_block_details
        if detail["block"].get("record_id")
    ]
    included_ids = list(dict.fromkeys(included_ids))
    for record in records:
        record["included_in_context"] = record["id"] in included_ids
    included_provenance_by_claim = {}
    for detail in included_block_details:
        block = detail["block"]
        if not block.get("provenance_evidence"):
            continue
        included_provenance_by_claim.setdefault(block["provenance_record_id"], []).append(block["provenance_evidence"])
    for record in records:
        if record["type"] != "state_claim":
            continue
        record["included_provenance_evidence"] = included_provenance_by_claim.get(record["id"], [])
    context = "\n\n".join(included_blocks)
    interpretation = retrieval_extra.get("retrieval_interpretation")
    interpretation_block = f"\n\n[Retrieval interpretation]\n{interpretation}" if interpretation else ""
    user_content = (f"{instruction}\n\n{context}{interpretation_block}\n\n{question}"
                    if context else f"{instruction}{interpretation_block}\n\n{question}")
    candidate_stages = {
        key: agent._candidate_trace(rows, store, len(rows))
        for key in ("channel_semantic_candidates", "merged_semantic_union", "temporally_reranked_union")
        if isinstance((rows := retrieval_extra.get(key)), list)
    }
    # Legacy paths genuinely expose these truncation stages. Compiler
    # paths instead retain their semantic-union stage names above.
    for key, source_key in (
        ("pre_candidate_truncation_fused", "pre_candidate_truncation_candidates"),
        ("post_candidate_count", "post_candidate_truncation_candidates"),
    ):
        if isinstance((rows := retrieval_extra.get(source_key)), list):
            candidate_stages[key] = agent._candidate_trace(rows, store, len(rows))
    candidate_stages["final_memory_object_selection"] = agent._candidate_trace(selected, store, len(selected))
    full_diagnostics = agent._retrieval_config["retrieval_diagnostics_level"] == "full"
    if full_diagnostics:
        stage_items = {
            "final_memory_object_selection": selected,
            **{key: retrieval_extra[key] for key in (
                "channel_semantic_candidates", "merged_semantic_union", "temporally_reranked_union",
            ) if isinstance(retrieval_extra.get(key), list)},
        }
        for name, source in (
            ("pre_candidate_truncation_fused", "pre_candidate_truncation_candidates"),
            ("post_candidate_count", "post_candidate_truncation_candidates"),
        ):
            if isinstance(retrieval_extra.get(source), list):
                stage_items[name] = retrieval_extra[source]
        for name, items in stage_items.items():
            for row, item in zip(candidate_stages[name], items):
                row["source_identities"] = agent._candidate_source_identities(item, store)
    base_extra = {
        key: value for key, value in retrieval_extra.items()
        if key not in {
            "pre_candidate_truncation_candidates",
            "post_candidate_truncation_candidates",
            "channel_semantic_candidates",
            "merged_semantic_union",
            "temporally_reranked_union",
        }
    }
    selected_context_tokens = (
        agent.count_tokens("\n\n".join(block["text"] for block in blocks))
        if agent.evidence_budget_tokens is not None
        else sum(agent.count_tokens(block["text"]) for block in blocks)
    )
    source_turn_count = len({
        (episode_id, turn_id)
        for record in records if record.get("included_in_context")
        for episode_id, turn_id in (
            [(record.get("episode_id"), record.get("source_turn_id"))]
            if record["type"] == "immutable_turn" else []
        )
    })
    source_turn_count += len({
        (record["id"], turn_id)
        for record in records if record["type"] == "episode" and record.get("included_in_context")
        for turn_id in record.get("episode_evidence_turn_ids", [])
    })
    source_turn_count += len({
        (item["evidence"].get("episode_id"), turn_id)
        for item in (item for record in records for item in record.get("included_provenance_evidence", []))
        for turn_id in item.get("evidence", {}).get("source_turn_ids", [])
    })
    candidate_stage_for_sessions = candidate_stages.get("temporally_reranked_union", candidate_stages.get("post_candidate_count", []))
    candidate_episode_sessions = {
        source_id for item in candidate_stage_for_sessions
        if item.get("type") == "episode" for source_id in item.get("source_session_ids", [])
    }
    selected_episode_sessions = {
        str(record["source_session_id"]) for record in records
        if record["type"] == "episode" and record.get("source_session_id") is not None
    }
    records_by_id = {record["id"]: record for record in records}
    final_claim_ids = set()
    final_episode_ids = set()
    final_direct_turn_keys = set()
    final_claim_evidence_turn_keys = set()
    final_episode_excerpt_turn_keys = set()
    final_visible_raw_expansion_turn_keys = set()
    final_visible_residual_source_turn_keys = set()
    visible_source_blocks = {id(detail["block"]) for detail in included_block_details if detail["block"].get("kind") == "source"}
    pre_context_source_turn_keys = {
        (episode_id, turn_id)
        for block in blocks
        for episode_id, turn_id, _line in block.get("source_turn_entries", [])
    }

    def visible_turn_keys(detail):
        entries = detail["block"].get("source_turn_entries", [])
        if not detail["truncated"]:
            return {(episode_id, turn_id) for episode_id, turn_id, _line in entries}
        # A truncated block can end mid-turn. Count only complete lines
        # whose exact content remains in the answer context.
        return {
            (episode_id, turn_id)
            for episode_id, turn_id, line in entries
            if line in detail["text"]
        }

    for detail in included_block_details:
        block = detail["block"]
        record = records_by_id.get(block.get("record_id"))
        if record and record["type"] == "state_claim" and block.get("kind") == "state":
            final_claim_ids.add(record["id"])
        elif record and record["type"] == "episode" and block.get("kind") == "episode":
            final_episode_ids.add(record["id"])
        if block.get("provenance_evidence"):
            final_claim_evidence_turn_keys.update(visible_turn_keys(detail))
        elif block.get("representation") == "raw_evidence_expansion":
            final_visible_raw_expansion_turn_keys.update(visible_turn_keys(detail))
        elif record and record["type"] == "episode" and block.get("kind") == "source":
            final_episode_excerpt_turn_keys.update(visible_turn_keys(detail))
        elif record and record["type"] == "immutable_turn":
            final_direct_turn_keys.update(visible_turn_keys(detail))
        if block.get("residual_source"):
            final_visible_residual_source_turn_keys.update(visible_turn_keys(detail))
    final_immutable_turn_keys = (
        final_direct_turn_keys | final_claim_evidence_turn_keys | final_episode_excerpt_turn_keys
        | final_visible_raw_expansion_turn_keys
    )
    resolved_anchor_keys = {
        (key[0], key[1])
        for key in expansion_diagnostics.get("raw_evidence_resolved_anchor_keys", [])
        if isinstance(key, list) and len(key) == 2
    }
    raw_cap_anchor_fallback_keys = (
        resolved_anchor_keys - final_visible_raw_expansion_turn_keys
    ) & final_visible_residual_source_turn_keys
    answer_visible_anchor_missing_keys = resolved_anchor_keys - final_immutable_turn_keys
    if not any(detail["truncated"] for detail in included_block_details) and len(included_block_details) == len(blocks):
        assert not answer_visible_anchor_missing_keys, (
            "resolvable raw anchors disappeared without final-context truncation: "
            f"{sorted(answer_visible_anchor_missing_keys, key=lambda key: (str(key[0]), str(key[1])))}"
        )
    # This ledger is the authoritative answer-visible source evidence.
    # It is built from fitted blocks, so a line cut by context truncation
    # is never reported as visible. A turn can retain multiple routes.
    route_sets: Dict[Tuple[str, Any], set[str]] = {}
    for route, keys in (
        ("claim_provenance", final_claim_evidence_turn_keys),
        ("episode_excerpt", final_episode_excerpt_turn_keys),
        ("direct_turn", final_direct_turn_keys),
        ("raw_evidence_expansion", final_visible_raw_expansion_turn_keys),
    ):
        for key in keys:
            route_sets.setdefault(key, set()).add(route)
    # An expanded block subsumes its claim/direct/episode source block.
    # Reattach those origins only for complete lines that made the prompt.
    for detail in included_block_details:
        block = detail["block"]
        if block.get("representation") != "raw_evidence_expansion":
            continue
        for key in visible_turn_keys(detail):
            for route in block.get("source_turn_routes", {}).get(key, ("raw_evidence_expansion",)):
                route_sets.setdefault(key, set()).add(route)
    final_visible_turn_ledger = [
        {
            "episode_id": episode_id,
            "source_session_id": store.episodes[episode_id].source_session_id,
            "turn_id": turn_id,
            "routes": sorted(routes),
            "complete_rendered_line": True,
        }
        for (episode_id, turn_id), routes in sorted(
            route_sets.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))
        )
        if episode_id in store.episodes
    ]
    ledger_route_counts = dict(sorted(Counter(
        route for entry in final_visible_turn_ledger for route in entry["routes"]
    ).items()))
    # A selected record is context-visible when its selected underlying
    # turn survives final fitting through a raw-expansion block.
    for record in records:
        if record["included_in_context"]:
            continue
        if record["type"] == "immutable_turn":
            key = (record.get("episode_id"), record.get("source_turn_id"))
            record["included_in_context"] = key in final_visible_raw_expansion_turn_keys
        elif record["type"] == "state_claim":
            claim = store.claims.get(record["id"])
            record["included_in_context"] = bool(claim and any(
                (ref.episode_id, turn_id) in final_visible_raw_expansion_turn_keys
                for ref in claim.evidence for turn_id in ref.source_turn_ids
            ))
        elif record["type"] == "episode":
            record["included_in_context"] = any(
                (record["id"], turn_id) in final_visible_raw_expansion_turn_keys
                for turn_id in record.get("episode_evidence_turn_ids", [])
            )
    final_source_sessions = {
        str(store.episodes[episode_id].source_session_id)
        for episode_id, _turn_id in final_immutable_turn_keys
        if episode_id in store.episodes and store.episodes[episode_id].source_session_id is not None
    }
    for claim_id in final_claim_ids:
        final_source_sessions.update(
            str(ref.source_session_id) for ref in store.claims[claim_id].evidence
            if ref.source_session_id is not None
        )
    final_source_sessions.update(
        str(store.episodes[episode_id].source_session_id)
        for episode_id in final_episode_ids
        if episode_id in store.episodes and store.episodes[episode_id].source_session_id is not None
    )
    final_representation_counts = {
        "claim": len(final_claim_ids),
        "episode": len(final_episode_ids),
        "direct_turn": len(final_direct_turn_keys),
        "claim_evidence_turn": len(final_claim_evidence_turn_keys),
        "episode_excerpt_turn": len(final_episode_excerpt_turn_keys),
        "raw_evidence_expansion_turn": len(final_visible_raw_expansion_turn_keys),
    }
    visible_record_ids = [record["id"] for record in records if record.get("included_in_context")]
    score_rows = next((candidate_stages[name] for name in (
        "post_candidate_count", "temporally_reranked_union", "merged_semantic_union",
        "channel_semantic_candidates", "final_memory_object_selection",
    ) if isinstance(candidate_stages.get(name), list)), [])
    score_probe = [
        {"id": row.get("id"), "type": row.get("type"),
         "final_score": row.get("final_score", row.get("score", 0.0)),
         # Dense cosine values are pooled before representation-specific
         # calibration, unlike final_score which may be independently
         # normalized by channel.
         "common_score": row.get("dense_raw_score"),
         "score_family": "pooled_dense_raw_cosine" if row.get("dense_raw_score") is not None else None}
        for row in score_rows
    ][:2]
    extra = {
        **base_extra,
        **expansion_diagnostics,
        **scaffold_diagnostics,
        "retrieval_record_schema_version": 8,
        "raw_evidence_token_budget": agent._retrieval_config["raw_evidence_token_budget"],
        "retrieval_stage_candidates": candidate_stages,
        "retrieval_score_shape_probe": score_probe,
        "claim_candidate_count": retrieval_extra.get("claim_candidates", 0),
        "episode_candidate_count": retrieval_extra.get("episode_candidates", 0),
        "turn_candidate_count": retrieval_extra.get("turn_candidates", 0),
        "selected_ids": [record["id"] for record in records],
        "included_ids": visible_record_ids,
        "selected_context_tokens": selected_context_tokens,
        "included_context_tokens": included_tokens,
        "context_truncated": len(included_blocks) < len(blocks)
        or any(item["truncated"] for item in included_block_details),
        "selected_candidate_count": retrieval_extra.get("selected_candidate_count", len(selected)),
        "selected_claim_count": sum(record["type"] == "state_claim" for record in records),
        "selected_episode_count": sum(record["type"] == "episode" for record in records),
        "selected_memory_object_count": sum(record["type"] != "immutable_turn" for record in records),
        "selected_turn_count": sum(record["type"] == "immutable_turn" for record in records),
        "selected_raw_turn_count": sum(record["type"] == "immutable_turn" for record in records),
        "deduplicated_turn_count": retrieval_extra.get("deduplicated_turn_count", 0),
        "deduplicated_selected_turn_count": retrieval_extra.get("deduplicated_selected_turn_count", 0),
        "backfilled_candidate_count": retrieval_extra.get("backfilled_candidate_count", 0),
        "backfilled_after_turn_dedup_count": retrieval_extra.get("backfilled_after_turn_dedup_count", 0),
        "effective_selected_turn_count": retrieval_extra.get(
            "effective_selected_turn_count",
            sum(record["type"] == "immutable_turn" for record in records),
        ),
        "effective_retrieved_record_count": len(records),
        "selected_turn_ids_before_dedup": retrieval_extra.get("selected_turn_ids_before_dedup", []),
        "selected_turn_ids_after_dedup": retrieval_extra.get("selected_turn_ids_after_dedup", []),
        "selected_episode_evidence_excerpt_count": sum(
            len(record.get("episode_evidence_turn_ids", []))
            for record in records
            if record["type"] == "episode"
        ),
        "episode_evidence_candidate_turn_count": episode_evidence_candidate_turn_count,
        "raw_episode_turn_candidate_count": episode_evidence_candidate_turn_count + len(indexed_turns),
        "episode_evidence_deduplicated_against_claim_count": episode_evidence_deduplicated_against_claim_count,
        "selected_episode_count_with_evidence": sum(
            bool(record.get("episode_evidence_turn_ids"))
            for record in records
            if record["type"] == "episode"
        ),
        "configured_global_raw_excerpt_budget": agent.max_episode_source_excerpts_total,
        "selected_episode_support_candidate_count": joint_support_candidate_count,
        "selected_episode_support_turn_count": len(selected_episode_support_turn_ids),
        "joint_support_reserved_count": joint_support_reserved_count,
        "joint_global_fill_count": joint_global_fill_count,
        "joint_support_deduplicated_count": joint_support_deduplicated_count,
        "selected_episode_support_turn_ids": selected_episode_support_turn_ids,
        "source_evidence_turns_contributed_by_claims": sum(
            len(item.get("evidence", {}).get("source_turn_ids", []))
            for item in (
                item for record in records for item in record.get("included_provenance_evidence", [])
            )
        ),
        "answer_visible_distinct_source_turn_count": len(final_visible_turn_ledger),
        "total_answer_visible_distinct_source_turns": len(final_visible_turn_ledger),
        "final_visible_turn_ledger": final_visible_turn_ledger,
        "candidate_episode_source_session_count": len(candidate_episode_sessions),
        "selected_episode_source_session_count": len(selected_episode_sessions),
        "included_claim_count": sum(
            record["type"] == "state_claim" and record.get("included_in_context") for record in records
        ),
        "included_episode_count": sum(
            record["type"] == "episode" and record.get("included_in_context") for record in records
        ),
        "included_provenance_evidence": [
            item for record in records for item in record.get("included_provenance_evidence", [])
        ],
    }
    extra["final_visible_turn_ledger_route_counts"] = ledger_route_counts
    extra["provenance_reconstruction_enabled"] = reconstruction_enabled
    if answer_grounding_instruction is None:
        extra.pop("answer_grounding_instruction", None)
    extra["structured_scaffold_raw_turn_ledger_sha256"] = hashlib.sha256(
        json.dumps(final_visible_turn_ledger, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    extra["answer_context_sha256"] = hashlib.sha256(context.encode("utf-8")).hexdigest()
    included_structured_tokens = sum(
        agent.count_tokens(detail["text"])
        for detail in included_block_details
        if detail["block"].get("representation") in {"claim", "episode"}
    )
    included_raw_tokens = sum(
        agent.count_tokens(detail["text"])
        for detail in included_block_details
        if detail["block"].get("representation") == "raw_evidence_expansion"
    )
    included_raw_legacy_tokens = sum(
        int(detail["block"].get("legacy_token_count", agent.count_tokens(detail["text"])))
        for detail in included_block_details
        if detail["block"].get("representation") == "raw_evidence_expansion"
    )
    included_residual_source_tokens = sum(
        agent.count_tokens(detail["text"])
        for detail in included_block_details
        if detail["block"].get("residual_source")
    )
    presentation_source_tokens_before_expansion = sum(
        agent.count_tokens(block["text"]) for block in original_source_blocks
    )
    pre_fit_raw_evidence_tokens = sum(
        agent.count_tokens(block["text"]) for block in expansion_blocks
    )
    pre_fit_residual_source_tokens = sum(
        agent.count_tokens(block["text"]) for block in residual_source_blocks
    )
    final_fitting_truncated = (
        len(included_block_details) != len(blocks)
        or any(detail["truncated"] for detail in included_block_details)
    )
    removed_duplicate_source_keys = original_source_turn_keys & expanded_source_turn_keys
    extra.update({
        "structured_scaffold_token_count": included_structured_tokens,
        "raw_evidence_token_count": included_raw_tokens,
        "raw_evidence_legacy_token_count": included_raw_legacy_tokens,
        "total_included_context_token_count": included_tokens,
        "presentation_source_turn_count_before_expansion": len(original_source_turn_keys),
        "duplicate_source_turns_omitted_count": len(removed_duplicate_source_keys),
        "residual_source_turn_count": len(final_visible_residual_source_turn_keys),
        "presentation_source_tokens_before_expansion": presentation_source_tokens_before_expansion,
        "residual_source_tokens_after_expansion": included_residual_source_tokens,
        "net_source_representation_token_delta": (
            included_raw_tokens + included_residual_source_tokens
            - presentation_source_tokens_before_expansion
        ),
        # The historical scalar is retained for readers, but becomes
        # incomparable when final fitting clips or omits a source block.
        "source_representation_accounting": {
            "version": 1,
            "unit": "tokens",
            "original_source_presentation_tokens": presentation_source_tokens_before_expansion,
            "pre_fit_expanded_raw_evidence_tokens": pre_fit_raw_evidence_tokens,
            "pre_fit_residual_source_tokens": pre_fit_residual_source_tokens,
            "pre_fit_source_representation_token_delta": (
                pre_fit_raw_evidence_tokens + pre_fit_residual_source_tokens
                - presentation_source_tokens_before_expansion
            ),
            "included_raw_evidence_tokens": included_raw_tokens,
            "included_residual_source_tokens": included_residual_source_tokens,
            "included_source_representation_token_delta": (
                included_raw_tokens + included_residual_source_tokens
                - presentation_source_tokens_before_expansion
            ),
            "comparable_to_original_source_presentation": not final_fitting_truncated,
            "comparable_source_representation_token_delta": (
                included_raw_tokens + included_residual_source_tokens
                - presentation_source_tokens_before_expansion
                if not final_fitting_truncated else None
            ),
            "final_fitting_truncated": final_fitting_truncated,
        },
        # Compatibility fields now count only exact source presentation
        # copies that raw expansion replaced, never neighbor-only lines.
        "duplicate_excerpts_omitted_count": len(removed_duplicate_source_keys),
        "estimated_duplicate_excerpt_tokens_removed": sum(
            agent.count_tokens(line)
            for block in original_source_blocks
            for episode_id, turn_id, line in block.get("source_turn_entries", [])
            if (episode_id, turn_id) in removed_duplicate_source_keys
        ),
        "raw_evidence_anchor_fallback_turn_count": len(raw_cap_anchor_fallback_keys),
        "answer_visible_anchor_missing_count": len(answer_visible_anchor_missing_keys),
        "residual_claim_evidence_turn_count": sum(
            1 for key in final_visible_residual_source_turn_keys
            if any(key in {(episode_id, turn_id) for episode_id, turn_id, _line in block.get("source_turn_entries", [])}
                   for block in residual_source_blocks if block.get("representation") == "claim_evidence")
        ),
        "residual_episode_excerpt_turn_count": sum(
            1 for key in final_visible_residual_source_turn_keys
            if any(key in {(episode_id, turn_id) for episode_id, turn_id, _line in block.get("source_turn_entries", [])}
                   for block in residual_source_blocks if block.get("representation") == "episode_excerpt")
        ),
        "residual_direct_turn_count": sum(
            1 for key in final_visible_residual_source_turn_keys
            if any(key in {(episode_id, turn_id) for episode_id, turn_id, _line in block.get("source_turn_entries", [])}
                   for block in residual_source_blocks if block.get("representation") == "direct_turn")
        ),
        "raw_evidence_anchors_kept_by_cap": sum(expansion_diagnostics.get("raw_evidence_kept_anchors_by_type", {}).values()),
        "raw_evidence_anchors_dropped_by_cap": sum(expansion_diagnostics.get("raw_evidence_dropped_anchors_by_type", {}).values()),
        "raw_evidence_neighbors_kept_by_cap": sum(
            expansion_diagnostics.get("raw_evidence_neighbor_turns_retained_by_distance", {}).values()
        ),
        "raw_evidence_neighbors_dropped_by_cap": sum(
            value for key, value in expansion_diagnostics.get("raw_evidence_cap_rejections", {}).items()
            if str(key).startswith("neighbor_")
        ),
        "episode_excerpt_mode": excerpt_mode,
        "episode_support_turn_bonus": float(agent._retrieval_config.get("episode_support_turn_bonus", .05)),
        "answer_context_layout": answer_context_layout,
        "answer_context_block_order": [
            {
                "ordinal": detail["block"]["ordinal"],
                "representation": detail["block"].get("representation"),
                "record_id": detail["block"].get("record_id"),
                "provenance_record_id": detail["block"].get("provenance_record_id"),
                "truncated": detail["truncated"],
            }
            for detail in included_block_details
        ],
        "soft_support_eligible_episode_turn_candidate_count": soft_support_details.get("eligible_candidate_count", 0),
        "soft_support_deduplicated_episode_turn_count": soft_support_details.get("deduplicated_count", 0),
        "soft_support_candidate_count": soft_support_details.get("support_candidate_count", 0),
        "soft_support_selected_turn_count": sum(item["is_support_turn"] for item in soft_support_details.get("selected", [])),
        "soft_support_selected_episode_turns": soft_support_details.get("selected", [])[:32],
        "final_visible_claim_ids": sorted(final_claim_ids)[:64],
        "final_visible_episode_ids": sorted(final_episode_ids)[:64],
        "final_visible_direct_turn_keys": [f"{episode_id}:{turn_id}" for episode_id, turn_id in sorted(final_direct_turn_keys, key=lambda item: (str(item[0]), str(item[1])))[:64]],
        "final_visible_claim_evidence_turn_keys": [f"{episode_id}:{turn_id}" for episode_id, turn_id in sorted(final_claim_evidence_turn_keys, key=lambda item: (str(item[0]), str(item[1])))[:64]],
        "final_visible_episode_excerpt_turn_keys": [f"{episode_id}:{turn_id}" for episode_id, turn_id in sorted(final_episode_excerpt_turn_keys, key=lambda item: (str(item[0]), str(item[1])))[:64]],
        "final_visible_raw_expansion_turn_keys": [f"{episode_id}:{turn_id}" for episode_id, turn_id in sorted(final_visible_raw_expansion_turn_keys, key=lambda item: (str(item[0]), str(item[1])))[:128]],
        "final_visible_immutable_turn_keys": [f"{episode_id}:{turn_id}" for episode_id, turn_id in sorted(final_immutable_turn_keys, key=lambda item: (str(item[0]), str(item[1])))[:128]],
        "final_visible_representation_counts": final_representation_counts,
        "final_visible_source_session_ids": sorted(final_source_sessions)[:64],
        "final_visible_source_session_count": len(final_source_sessions),
        "final_evidence_turns_removed_by_dedup_count": int(retrieval_extra.get("deduplicated_turn_count", 0)) + episode_evidence_deduplicated_against_claim_count,
        "final_evidence_turns_removed_by_context_budget_count": len(pre_context_source_turn_keys - final_immutable_turn_keys),
        "final_evidence_blocks_removed_by_context_budget_count": sum(
            block.get("kind") == "source" and id(block) not in visible_source_blocks for block in blocks
        ),
        "final_context_truncated_source_block_count": sum(
            detail["truncated"] and detail["block"].get("kind") == "source" for detail in included_block_details
        ),
        "effective_answer_contract_mode": "benchmark_or_neutral" if neutral_answer_contract else "memfolio_default",
        "answer_grounding_instruction": answer_grounding_instruction,
        "system_prompt_sha256": hashlib.sha256(answer_system.encode("utf-8")).hexdigest(),
        "effective_prompt_contract_sha256": effective_prompt_contract_sha256 or hashlib.sha256(
            json.dumps({"version": 1, "system_instruction": answer_system, "template": "unmanaged"}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    })
    selected_claims = [store.claims[record["id"]] for record in records
                       if record["type"] == "state_claim" and record["id"] in store.claims]
    extra["selected_claim_status_counts"] = dict(sorted(Counter(claim.status for claim in selected_claims).items()))
    extra["selected_claim_persistence_counts"] = dict(sorted(Counter(claim.persistence for claim in selected_claims).items()))
    selected_by_id = {item["id"]: item for item in selected}
    extra["selected_temporal_claim_count"] = sum(
        bool(selected_by_id[claim.claim_id].get("temporal_score", 0.0)) for claim in selected_claims
    )
    extra["selected_temporal_episode_count"] = sum(
        bool(selected_by_id[record["id"]].get("temporal_score", 0.0))
        for record in records if record["type"] == "episode" and record["id"] in selected_by_id
    )
    if sum(extra["selected_claim_status_counts"].values()) != extra["selected_claim_count"]:
        raise AssertionError("selected claim status diagnostics must describe final evidence")
    if sum(extra["selected_claim_persistence_counts"].values()) != extra["selected_claim_count"]:
        raise AssertionError("selected claim persistence diagnostics must describe final evidence")
    if extra["selected_temporal_claim_count"] > extra["selected_claim_count"] or extra["selected_temporal_episode_count"] > extra["selected_episode_count"]:
        raise AssertionError("selected temporal diagnostics must describe final evidence")
    native_evidence = agent._native_evidence_from_blocks(included_block_details, records)
    for block in native_evidence:
        block["metadata"]["context_id"] = store.context_id
    tokenizer = agent._tokenizer
    extra["context_tokenizer"] = {
        "name": getattr(tokenizer, "encoding_name", None)
        or getattr(tokenizer, "name", None)
        or getattr(tokenizer, "model_path", type(tokenizer).__name__)
    }
    if agent.evidence_budget_tokens is not None:
        extra["evidence_budget_tokens"] = agent.evidence_budget_tokens
    if full_diagnostics:
        # Keep exact fitted blocks for legacy offline verification. Native-
        # Unified already owns these texts in its packed retrieval artifact.
        extra["support_stage_source_identities"] = {
            name: [{"source_session_id": str(block.get("source_session_id")), "turn_id": str(turn_id)}
                   for block in stage_blocks
                   for _episode_id, turn_id, _line in block.get("source_turn_entries", [])]
            for name, stage_blocks in (
                ("source_projection", original_source_blocks),
                ("expansion", expansion_blocks), ("pre_internal_packing", blocks),
            )
        }
        extra["final_source_evidence"] = native_evidence
    agent._compact_retrieval_diagnostics(extra)
    return {"messages": format_messages(user_content, answer_system), "context": context, "retrieved_count": len(records), "retrieved_memories": records, "native_evidence": native_evidence, "extra": extra}
