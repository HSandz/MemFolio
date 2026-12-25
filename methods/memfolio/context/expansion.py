"""Raw evidence expansion for MemFolio answer contexts."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..schemas import TurnEvidence


@dataclass(frozen=True)
class RawSupportRecord:
    """One immutable neighbor and the selected anchor that supports it."""

    candidate_key: Tuple[str, Any]
    anchor_key: Tuple[str, Any]
    source_session_id: str
    true_distance: int
    selection_rank: int
    anchor_position: int
    anchor_type: str
    propagated_support: float

def _expanded_raw_evidence_blocks(agent, store, selected_claims, indexed_turns, episode_evidence_by_id, direct_turn_anchors, selected_items, literal_question):
    """Expand selected anchors without ever searching another session for them."""
    configured_types = tuple(sorted(set(agent._retrieval_config["raw_evidence_anchor_types"])))
    anchors: Dict[str, List[Tuple[str, Any, int]]] = {name: [] for name in configured_types}
    unresolved: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    immutable_selection_ranks = {
        (str(item.get("type")), item.get("id")): int(item.get("selection_rank", item.get("selected_rank", rank)))
        for rank, item in enumerate(selected_items, 1)
        if isinstance(item, dict) and item.get("id") is not None
    }

    def add_anchor(anchor_type: str, episode_id: str, turn_id: Any, rank: int) -> None:
        episode = store.episodes.get(episode_id)
        key = (anchor_type, str(episode_id), str(turn_id))
        if episode is None:
            unresolved[key] = {"type": anchor_type, "episode_id": episode_id, "turn_id": turn_id, "reason": "episode_not_found"}
        elif not any(turn.turn_id == turn_id for turn in episode.turn_evidence):
            unresolved[key] = {"type": anchor_type, "episode_id": episode_id, "turn_id": turn_id, "reason": "turn_not_found_in_episode"}
        else:
            anchors[anchor_type].append((episode_id, turn_id, rank))

    if "claim_provenance" in anchors:
        for fallback_rank, claim in enumerate(selected_claims, 1):
            rank = immutable_selection_ranks.get(("state_claim", claim.claim_id), fallback_rank)
            for ref in claim.evidence:
                for turn_id in ref.source_turn_ids:
                    add_anchor("claim_provenance", ref.episode_id, turn_id, rank)
    if "direct_turn" in anchors:
        source_turns = direct_turn_anchors or [(episode, turn) for _item, episode, turn in indexed_turns]
        for fallback_rank, (episode, turn) in enumerate(source_turns, 1):
            rank = immutable_selection_ranks.get(
                ("turn", store.turn_key(episode.episode_id, next(
                    index for index, candidate in enumerate(episode.turn_evidence) if candidate.turn_id == turn.turn_id
                ))), fallback_rank,
            )
            add_anchor("direct_turn", episode.episode_id, turn.turn_id, rank)
    if "episode_support" in anchors:
        for fallback_rank, (episode_id, turns) in enumerate(sorted(episode_evidence_by_id.items()), 1):
            rank = immutable_selection_ranks.get(("episode", episode_id), fallback_rank)
            for turn in turns:
                add_anchor("episode_support", episode_id, turn.turn_id, rank)

    episodes = sorted(store.episodes.values(), key=lambda episode: (
        episode.source_session_index is None, episode.source_session_index or 0,
        str(episode.source_session_id), episode.episode_id,
    ))
    by_session: Dict[str, List[Tuple[str, TurnEvidence]]] = {}
    session_order: List[str] = []
    positions: Dict[Tuple[str, Any], Tuple[str, int]] = {}
    canonical_turn_keys: Dict[Tuple[str, Any], str] = {}
    for episode in episodes:
        session = str(episode.source_session_id)
        if session not in by_session:
            by_session[session] = []
            session_order.append(session)
        for turn_index, turn in enumerate(episode.turn_evidence):
            positions[(episode.episode_id, turn.turn_id)] = (session, len(by_session[session]))
            # The stable store key, rather than presentation/source order,
            # is the identity used for relevance and tie resolution.
            canonical_turn_keys[(episode.episode_id, turn.turn_id)] = store.turn_key(
                episode.episode_id, turn_index
            )
            by_session[session].append((episode.episode_id, turn))

    # Selection rank is comparable across object pools; optional scores are
    # normalized only within their own pool so a reranker scale cannot
    # overwhelm a claim, episode, or direct-turn result from another pool.
    item_info: Dict[Tuple[str, Any], Tuple[int, float]] = {}
    pool_scores: Dict[str, List[float]] = {}
    for fallback_rank, item in enumerate(selected_items, 1):
        if not isinstance(item, dict) or item.get("id") is None:
            continue
        rank = int(item.get("selection_rank", item.get("selected_rank", fallback_rank)))
        item_type = str(item.get("type", ""))
        raw_score = next((item.get(field) for field in (
            "final_score", "score", "reranker_calibrated_score",
        ) if isinstance(item.get(field), (int, float))), None)
        if raw_score is not None:
            pool_scores.setdefault(item_type, []).append(float(raw_score))
        item_info[(item_type, item["id"])] = (rank, 0.0 if raw_score is None else float(raw_score))
    pool_bounds = {
        item_type: (min(scores), max(scores))
        for item_type, scores in pool_scores.items()
    }

    def selected_relevance(item_type: str, object_id: Any) -> Optional[Tuple[int, float]]:
        info = item_info.get((item_type, object_id))
        if info is None:
            return None
        rank, raw_score = info
        lower, upper = pool_bounds.get(item_type, (raw_score, raw_score))
        normalized_score = .5 if upper == lower else (raw_score - lower) / (upper - lower)
        # Rank remains the dominant, pool-independent signal.
        return rank, .8 / rank + .2 * normalized_score

    propagated: Dict[Tuple[str, Any], List[Tuple[float, int, str]]] = {}

    def propagate(key: Tuple[str, Any], item_type: str, object_id: Any, source: str) -> None:
        relevance = selected_relevance(item_type, object_id)
        if relevance is not None and key in positions:
            rank, utility = relevance
            propagated.setdefault(key, []).append((utility, rank, source))

    for claim in selected_claims:
        for ref in claim.evidence:
            for turn_id in ref.source_turn_ids:
                propagate((ref.episode_id, turn_id), "state_claim", claim.claim_id, "claim")
    for episode_id, turns in episode_evidence_by_id.items():
        for turn in turns:
            propagate((episode_id, turn.turn_id), "episode", episode_id, "episode")
    for item, episode, turn in indexed_turns:
        propagate((episode.episode_id, turn.turn_id), "turn", item.get("id"), "direct_turn")
    # A direct turn can have been deduplicated from presentation but is
    # still a selected object and therefore still propagates relevance.
    for item in selected_items:
        if isinstance(item, dict) and item.get("type") == "turn":
            episode, turn = store.turn_for_key(item.get("id"))
            if episode is not None and turn is not None:
                propagate((episode.episode_id, turn.turn_id), "turn", item.get("id"), "direct_turn")

    source_tie_order = {"claim": 0, "episode": 1, "direct_turn": 2, "fallback": 3}

    def best_propagation(key: Tuple[str, Any]) -> Optional[Tuple[float, int, str]]:
        rows = propagated.get(key, [])
        return max(rows, key=lambda row: (row[0], -row[1], -source_tie_order[row[2]])) if rows else None

    relevance_available = bool(propagated)

    # Deduplicate repeated evidence before it consumes either cap.  The
    # type/rank metadata remains so fair allocation can rotate its origins.
    anchors_by_key: Dict[Tuple[str, Any], List[Tuple[str, int]]] = {}
    for anchor_type, rows in anchors.items():
        for episode_id, turn_id, rank in rows:
            anchors_by_key.setdefault((episode_id, turn_id), []).append((anchor_type, rank))
    resolved = []
    for key, origins in anchors_by_key.items():
        session, position = positions[key]
        anchor_type, rank = min(origins, key=lambda item: (item[1], item[0]))
        resolved.append((key, session, position, anchor_type, rank, origins))
    resolved.sort(key=lambda item: (item[4], item[3], item[1], item[2], str(item[0])))

    def line_for(key: Tuple[str, Any]) -> tuple[str, int]:
        session, index = positions[key]
        episode_id, turn = by_session[session][index]
        line = f"  {turn.speaker} ({turn.timestamp or store.episodes[episode_id].recorded_at or 'unknown'}): {turn.text}"
        if turn.image_caption:
            line += f" [Shared image: {turn.image_caption}]"
        return line, agent.count_tokens(line)

    global_budget = agent._retrieval_config["raw_evidence_token_budget"]
    per_session_budget = agent._retrieval_config["raw_evidence_per_session_token_budget"]
    mode = agent._retrieval_config["raw_evidence_budget_allocation_mode"]
    kept_keys: set[Tuple[str, Any]] = set()
    global_used = 0
    session_used: Dict[str, int] = Counter()
    session_started: set[str] = set()
    rejected_global = rejected_session = 0
    dropped_by_reason = Counter()
    retained_by_distance = Counter()
    tokens_by_distance = Counter()
    kept_relevance_sources = Counter()
    # Redundancy is query-independent. Query relevance was already used
    # to select the anchor set, so raw projection never tokenizes or
    # otherwise scores the literal user question.
    normalized_turn_tokens: Dict[Tuple[str, Any], set[str]] = {}
    token_costs: Dict[Tuple[str, Any], int] = {}
    max_redundancy: Dict[Tuple[str, Any], float] = {}

    def token_set(key: Tuple[str, Any]) -> set[str]:
        if key not in normalized_turn_tokens:
            session, index = positions[key]
            text = by_session[session][index][1].text
            normalized_turn_tokens[key] = set(re.findall(r"\w+", text.casefold(), flags=re.UNICODE))
        return normalized_turn_tokens[key]

    def prepare_candidate(key: Tuple[str, Any]) -> None:
        if key in token_costs:
            return
        _line, token_costs[key] = line_for(key)
        max_redundancy[key] = 0.0

    def update_redundancy(kept: Tuple[str, Any], candidates: Sequence[Tuple[str, Any]]) -> None:
        kept_terms = token_set(kept)
        for candidate in candidates:
            if candidate in kept_keys or candidate == kept:
                continue
            candidate_terms = token_set(candidate)
            union = candidate_terms | kept_terms
            if union:
                max_redundancy[candidate] = max(
                    max_redundancy.get(candidate, 0.0),
                    len(candidate_terms & kept_terms) / len(union),
                )

    def keep(key: Tuple[str, Any], *, distance: int, reason_prefix: str) -> bool:
        nonlocal global_used, rejected_global, rejected_session
        if key in kept_keys:
            return True
        if distance:
            radius = int(agent._retrieval_config["raw_evidence_window_radius"])
            assert 1 <= distance <= radius, (
                f"raw neighbor distance {distance} is outside configured radius {radius}"
            )
        session, _position = positions[key]
        header_tokens = agent.count_tokens(f"[Expanded Immutable Evidence / session {session}]") if session not in session_started else 0
        _line, tokens = line_for(key)
        if session_used[session] + header_tokens + tokens > per_session_budget:
            rejected_session += 1
            dropped_by_reason[f"{reason_prefix}_per_session_cap"] += 1
            return False
        if global_used + header_tokens + tokens > global_budget:
            rejected_global += 1
            dropped_by_reason[f"{reason_prefix}_global_cap"] += 1
            return False
        if header_tokens:
            session_started.add(session)
            session_used[session] += header_tokens
            global_used += header_tokens
        kept_keys.add(key)
        session_used[session] += tokens
        global_used += tokens
        retained_by_distance[distance] += 1
        tokens_by_distance[distance] += header_tokens + tokens
        source = best_propagation(key)
        kept_relevance_sources[(source[2] if source else "fallback")] += 1
        return True

    if mode == "legacy_source_order":
        requested = set(anchors_by_key)
        candidates = set(requested)
        candidate_distances: Dict[Tuple[str, Any], int] = {
            key: 0 for key in requested
        }
        radius = int(agent._retrieval_config["raw_evidence_window_radius"])
        for key, session, position, _type, _rank, _origins in resolved:
            for index in range(max(0, position - radius), min(len(by_session[session]), position + radius + 1)):
                candidate = (by_session[session][index][0], by_session[session][index][1].turn_id)
                candidates.add(candidate)
                distance = abs(position - index)
                candidate_distances[candidate] = min(candidate_distances.get(candidate, distance), distance)
        for session in session_order:
            for episode_id, turn in by_session[session]:
                key = (episode_id, turn.turn_id)
                if key in candidates:
                    keep(key, distance=candidate_distances[key], reason_prefix="legacy")
    else:
        # Anchor turns always precede neighbors.  When selected-object
        # relevance exists, rank-derived tiers are still round-robin by
        # type and session, while candidates inside each tier are ordered
        # by normalized relevance.  With no usable signal this follows
        # the historical source/rank ordering exactly.
        anchor_attempt_order: List[Tuple[str, str, int, Tuple[str, Any]]] = []
        by_rank: Dict[int, List[Tuple[Tuple[str, Any], str, int, str, int, List[Tuple[str, int]]]]] = {}
        for item in resolved:
            # Anchor protection is intentionally the original stable rank
            # tier, independent of propagated soft relevance.
            by_rank.setdefault(item[4], []).append(item)
        for rank in sorted(by_rank):
            tier = by_rank[rank]
            by_type: Dict[str, Dict[str, List[Tuple[Tuple[str, Any], str, int, str, int, List[Tuple[str, int]]]]]] = {}
            for item in tier:
                # A multi-route anchor participates in its first stable
                # route; the ledger still retains every route later.
                origin_type = min(item[5], key=lambda origin: (origin[1], origin[0]))[0]
                by_type.setdefault(origin_type, {}).setdefault(item[1], []).append(item)
            for sessions in by_type.values():
                for rows in sessions.values():
                    rows.sort(key=lambda item: (item[2], str(item[0])))
            type_order = sorted(by_type)
            while any(rows for sessions in by_type.values() for rows in sessions.values()):
                for anchor_type in type_order:
                    sessions = by_type[anchor_type]
                    for session in session_order:
                        rows = sessions.get(session, [])
                        if rows:
                            item = rows.pop(0)
                            anchor_attempt_order.append((anchor_type, session, rank, item[0]))
        for _type, _session, _rank, key in anchor_attempt_order:
            keep(key, distance=0, reason_prefix="anchor")
        radius = int(agent._retrieval_config["raw_evidence_window_radius"])
        candidate_supports: Dict[Tuple[str, Any], List[RawSupportRecord]] = defaultdict(list)
        for anchor_key, session, anchor_position, anchor_type, selection_rank, _origins in resolved:
            anchor_support = best_propagation(anchor_key)
            propagated_support = (
                max(0.0, float(anchor_support[0])) if anchor_support is not None
                else 1.0 / max(1, selection_rank)
            )
            for distance in range(1, radius + 1):
                for candidate_position in (anchor_position - distance, anchor_position + distance):
                    if not 0 <= candidate_position < len(by_session[session]):
                        continue
                    candidate = (
                        by_session[session][candidate_position][0],
                        by_session[session][candidate_position][1].turn_id,
                    )
                    candidate_supports[candidate].append(RawSupportRecord(
                        candidate_key=candidate,
                        anchor_key=anchor_key,
                        source_session_id=session,
                        true_distance=abs(candidate_position - anchor_position),
                        selection_rank=selection_rank,
                        anchor_position=anchor_position,
                        anchor_type=anchor_type,
                        propagated_support=propagated_support,
                    ))

        # Every support is retained above. Pick one deterministic best
        # record once, before allocation; sort keys never revisit anchors.
        best_support: Dict[Tuple[str, Any], RawSupportRecord] = {}
        for candidate, supports in candidate_supports.items():
            best_support[candidate] = min(
                supports,
                key=lambda support: (
                    support.true_distance,
                    -support.propagated_support,
                    support.selection_rank,
                    support.anchor_position,
                    support.anchor_type,
                    canonical_turn_keys[support.anchor_key],
                ),
            )
        neighbor_rows: Dict[int, Dict[str, Dict[Tuple[str, Any], RawSupportRecord]]] = defaultdict(lambda: defaultdict(dict))
        for candidate, support in best_support.items():
            neighbor_rows[support.true_distance][support.source_session_id][candidate] = support
        all_neighbors = sorted(best_support, key=lambda key: (positions[key][0], positions[key][1], canonical_turn_keys[key]))
        for key in all_neighbors:
            prepare_candidate(key)
        # Each retained turn performs one bounded update against all
        # remaining candidates, avoiding sort-key rescans of kept turns.
        for kept in tuple(kept_keys):
            update_redundancy(kept, all_neighbors)
        for distance in range(1, radius + 1):
            shell_rows = neighbor_rows[distance]
            while any(shell_rows.get(session) for session in session_order):
                for session in session_order:
                    rows = shell_rows.get(session, {})
                    if not rows:
                        continue

                    def neighbor_key(candidate: Tuple[str, Any]) -> tuple[float, int, str, int, str]:
                        support = rows[candidate]
                        anchor_support = max(0.0, support.propagated_support)
                        distance_decay = 1.0 / (support.true_distance + 1.0)
                        novelty = max(0.0, 1.0 - max_redundancy[candidate])
                        benefit = anchor_support * distance_decay * novelty
                        marginal_cost = max(1, token_costs[candidate] + (
                            agent.count_tokens(f"[Expanded Immutable Evidence / session {session}]")
                            if session not in session_started else 0
                        ))
                        density = benefit / marginal_cost
                        return (-density, support.selection_rank, canonical_turn_keys[candidate], support.anchor_position, support.anchor_type)

                    candidate = min(rows, key=neighbor_key)
                    support = rows.pop(candidate)
                    if keep(candidate, distance=support.true_distance, reason_prefix="neighbor"):
                        update_redundancy(candidate, all_neighbors)

    # Keep provenance on the replacement blocks.  Expansion is a rendering
    # substitution, not a new origin for an anchor that was already chosen.
    anchor_routes = {
        key: {
            "episode_excerpt" if anchor_type == "episode_support" else anchor_type
            for anchor_type, _rank in origins
        }
        for key, _session, _position, _type, _rank, origins in resolved
    }
    blocks = []
    rendered_block_counts = Counter()
    for session in session_order:
        entries = []
        for episode_id, turn in by_session[session]:
            key = (episode_id, turn.turn_id)
            if key in kept_keys:
                line, _tokens = line_for(key)
                entries.append((episode_id, turn.turn_id, line))
        if entries:
            legacy_header = f"[Expanded Immutable Evidence / session {session}]"
            legacy_text = legacy_header + "\n" + "\n".join(
                line for _episode_id, _turn_id, line in entries
            )
            entry_turns = [
                store.episodes[episode_id].turn_evidence[
                    next(index for index, candidate in enumerate(
                        store.episodes[episode_id].turn_evidence
                    ) if candidate.turn_id == turn_id)
                ]
                for episode_id, turn_id, _line in entries
            ]
            exact_timestamps = [turn.timestamp for turn in entry_turns]
            shared_timestamp = (
                bool(exact_timestamps)
                and all(isinstance(timestamp, str) and timestamp for timestamp in exact_timestamps)
                and len(set(exact_timestamps)) == 1
            )
            if agent._retrieval_config["raw_evidence_render_mode"] == "provenance_dense":
                if shared_timestamp:
                    header = f"[Expanded Immutable Evidence / session {session} @ {exact_timestamps[0]}]"
                    rendered_block_counts["shared_timestamp_blocks"] += 1
                else:
                    header = legacy_header
                    rendered_block_counts["mixed_timestamp_blocks"] += 1
                dense_lines = []
                for (episode_id, turn_id, _line), turn in zip(entries, entry_turns):
                    speaker = f"{turn.speaker}/{turn.role}" if turn.role else turn.speaker
                    timestamp = turn.timestamp or store.episodes[episode_id].recorded_at or "unknown"
                    line = f"  {turn_id} | {speaker}"
                    if not shared_timestamp:
                        line += f" ({timestamp})"
                        rendered_block_counts["fallback_lines"] += 1
                    line += f": {turn.text}"
                    if turn.image_caption:
                        line += f" [Shared image: {turn.image_caption}]"
                    dense_lines.append(line)
                rendered_text = header + "\n" + "\n".join(dense_lines)
            else:
                rendered_text = legacy_text
            blocks.append({"text": rendered_text, "legacy_token_count": agent.count_tokens(legacy_text), "kind": "source", "representation": "raw_evidence_expansion", "record_id": None, "source_session_id": session, "source_turn_entries": entries,
                           "rendered_source_turn_entries": [
                               (episode_id, turn_id, line)
                               for (episode_id, turn_id, _legacy_line), line in zip(
                                   entries, dense_lines if agent._retrieval_config["raw_evidence_render_mode"] == "provenance_dense"
                                   else [entry[2] for entry in entries],
                               )
                           ],
                           "source_turn_routes": {
                               key: sorted({"raw_evidence_expansion"} | anchor_routes.get(key, set()))
                               for key in ((episode_id, turn_id) for episode_id, turn_id, _line in entries)
                           }})
    requested_by_type = {name: len({(episode_id, turn_id) for episode_id, turn_id, _rank in rows}) for name, rows in anchors.items()}
    candidate_keys = set(anchors_by_key)
    radius = int(agent._retrieval_config["raw_evidence_window_radius"])
    for _key, session, position, _type, _rank, _origins in resolved:
        for index in range(max(0, position - radius), min(len(by_session[session]), position + radius + 1)):
            candidate_keys.add((by_session[session][index][0], by_session[session][index][1].turn_id))
    kept_by_type = {
        name: sum(any(origin_type == name for origin_type, _rank in origins) for key, _session, _position, _type, _rank, origins in resolved if key in kept_keys)
        for name in configured_types
    }
    diagnostics = {
        "raw_evidence_expansion_enabled": True,
        "raw_evidence_budget_allocation_mode": mode,
        "raw_evidence_anchor_count_by_type": requested_by_type,
        "raw_evidence_requested_anchors_by_type": requested_by_type,
        "raw_evidence_resolved_anchors_by_type": {name: sum(1 for _key, _session, _position, _type, _rank, origins in resolved if any(origin_type == name for origin_type, _ in origins)) for name in configured_types},
        "raw_evidence_kept_anchors_by_type": kept_by_type,
        "raw_evidence_dropped_anchors_by_type": {name: requested_by_type[name] - kept_by_type[name] for name in configured_types},
        "raw_evidence_unique_turns_before_expansion": len(anchors_by_key),
        "raw_evidence_unique_turns_after_expansion": len(kept_keys),
        "raw_evidence_candidate_turn_count": len(candidate_keys),
        "raw_evidence_kept_turn_count": len(kept_keys),
        "raw_evidence_kept_relevance_source_counts": {
            source: kept_relevance_sources[source]
            for source in ("claim", "episode", "direct_turn", "fallback")
        },
        "raw_evidence_no_relevance_fallback_used": not relevance_available,
        "raw_evidence_neighbor_turns_retained_by_distance": {str(key): value for key, value in sorted(retained_by_distance.items()) if key},
        "raw_evidence_anchor_token_usage": tokens_by_distance[0],
        "raw_evidence_neighbor_token_usage": sum(
            value for distance, value in tokens_by_distance.items() if distance
        ),
        "raw_evidence_estimated_tokens_used": global_used,
        "raw_evidence_turns_rejected_global_cap": rejected_global,
        "raw_evidence_turns_rejected_per_session_cap": rejected_session,
        "raw_evidence_cap_rejections": dict(sorted(dropped_by_reason.items())),
        "raw_evidence_represented_session_count": len(blocks),
        "raw_evidence_unresolved_anchors": [unresolved[key] for key in sorted(unresolved)][:64],
        "raw_evidence_unresolved_anchor_count": len(unresolved),
        "raw_evidence_unresolved_anchors_by_type": {
            name: sum(1 for value in unresolved.values() if value["type"] == name)
            for name in configured_types
        },
        "raw_evidence_rendered_turn_count": len(kept_keys),
        "raw_evidence_render_mode": agent._retrieval_config["raw_evidence_render_mode"],
        "raw_evidence_shared_timestamp_block_count": rendered_block_counts["shared_timestamp_blocks"],
        "raw_evidence_mixed_timestamp_block_count": rendered_block_counts["mixed_timestamp_blocks"],
        "raw_evidence_fallback_line_count": rendered_block_counts["fallback_lines"],
        "raw_evidence_invariant_failure_count": 0,
        "raw_evidence_resolved_anchor_keys": [
            [key[0], key[1]] for key, _session, _position, _type, _rank, _origins in resolved
        ],
        "raw_evidence_resolved_anchors": [
            {
                "episode_id": key[0],
                "turn_id": key[1],
                "source_session_id": session,
                "selection_rank": rank,
                "anchor_types": sorted({anchor_type for anchor_type, _origin_rank in origins}),
            }
            for key, session, _position, _type, rank, origins in resolved
        ],
        "raw_evidence_allocation_telemetry": {
            "mode": mode,
            "anchor_attempt_order": [
                {"anchor_type": anchor_type, "source_session_id": session,
                 "rank_tier": rank, "episode_id": key[0], "turn_id": key[1]}
                for anchor_type, session, rank, key in anchor_attempt_order
            ] if mode != "legacy_source_order" else [],
            "anchor_attempt_count": len(anchor_attempt_order) if mode != "legacy_source_order" else len(resolved),
            "relevance_ordered_rounds": False,
        },
    }
    diagnostics["raw_evidence_context_sha256"] = hashlib.sha256(
        "\n\n".join(block["text"] for block in blocks).encode("utf-8")
    ).hexdigest()
    if agent._retrieval_config["retrieval_diagnostics_level"] == "full":
        diagnostics["raw_evidence_rendered_turn_keys"] = [f"{episode_id}:{turn_id}" for episode_id, turn_id in sorted(kept_keys, key=lambda item: (str(item[0]), str(item[1])))]
    else:
        encoded = "\n".join(f"{episode_id}:{turn_id}" for episode_id, turn_id in sorted(kept_keys, key=lambda item: (str(item[0]), str(item[1]))))
        diagnostics["raw_evidence_rendered_turn_keys_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return blocks, diagnostics
