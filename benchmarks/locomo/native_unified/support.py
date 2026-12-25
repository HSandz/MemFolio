"""Offline annotated-source coverage. No semantic matching or provider clients."""
from collections import defaultdict
import hashlib
import re

SUPPORT_METRIC_VERSION = "delivered_annotated_source_v1"
SEMANTIC_BASES = {"claim_evidence_refs", "episode_archive"}


def final_rendering_error(evidence, expected_hash, renderer_version=None):
    """Verify historical text using its reader-visible hash, without repacking."""
    from .renderer import RENDERER_VERSION, render_evidence
    from .types import RetrievedEvidence
    if evidence is None or not expected_hash:
        return "final rendering hash or evidence unavailable"
    if renderer_version is not None and renderer_version != RENDERER_VERSION:
        return "final rendering version mismatch"
    try:
        rendered = render_evidence([b if isinstance(b, RetrievedEvidence) else RetrievedEvidence(**b) for b in evidence])
    except (TypeError, KeyError):
        return "final evidence rendering unverifiable"
    if hashlib.sha256(rendered.encode("utf-8")).hexdigest() != expected_hash:
        return "final rendering hash mismatch"
    return None


def _dict(value):
    return value if isinstance(value, dict) else vars(value)


def unavailable(reason):
    return {"support_metric_version": SUPPORT_METRIC_VERSION, "delivered_support_available": False,
            "delivered_support_unavailable_reason": reason, "delivered_gold_turn_recall": None,
            "complete_delivered_support": None, "delivered_gold_turn_recall_availability_count": 0,
            "complete_delivered_support_availability_count": 0}


def gold_units(annotations, turns, context_id):
    """Resolve turns and optional exact text or half-open character spans."""
    if not annotations:
        raise ValueError("no gold evidence annotations")
    if turns is None or context_id is None:
        raise ValueError("original dialogue or conversation scope unavailable")
    index = defaultdict(list)
    for value in turns:
        turn = _dict(value)
        if str(turn.get("sample_id", turn.get("context_id", context_id))) == str(context_id):
            index[str(turn["turn_id"])].append(turn)
    units = {}
    for annotation in annotations:
        item = annotation if isinstance(annotation, dict) else {"turn_id": annotation}
        if str(item.get("context_id", item.get("sample_id", context_id))) != str(context_id):
            raise ValueError("gold annotation has a different conversation scope")
        turn_id = item.get("turn_id", item.get("source_turn_id"))
        candidates = index.get(str(turn_id), [])
        session = item.get("session_id", item.get("source_session_id"))
        if session is not None:
            candidates = [t for t in candidates if str(t.get("session_id")) == str(session)]
        # Duplicate identical source rows do not create extra evidence units.
        candidates = list({(str(t.get("session_id")), t.get("text")): t for t in candidates}.values())
        if len(candidates) != 1:
            raise ValueError("gold turn is missing or ambiguous in original dialogue")
        turn = candidates[0]
        text = turn.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("gold turn text unavailable")
        spans = item.get("required_spans", item.get("spans"))
        required = []
        if spans is None:
            required = [(0, len(text))]
        else:
            if not isinstance(spans, list) or not spans:
                raise ValueError("invalid required spans")
            for span in spans:
                if isinstance(span, str):
                    start = text.find(span)
                    if not span or start < 0 or text.find(span, start + 1) >= 0:
                        raise ValueError("required text span missing or ambiguous")
                    end = start + len(span)
                elif isinstance(span, dict):
                    start, end = span.get("start"), span.get("end")
                    if (type(start) is not int or type(end) is not int or
                            not 0 <= start < end <= len(text)):
                        raise ValueError("invalid required character span")
                    if "text" in span and span["text"] != text[start:end]:
                        raise ValueError("annotated span disagrees with original dialogue")
                else:
                    raise ValueError("unsupported required span annotation")
                required.append((start, end))
        key = (str(context_id), str(turn.get("session_id")), str(turn_id))
        unit = units.setdefault(key, {"text": text, "speaker": turn.get("speaker"), "required": set(), "span_annotated": True})
        unit["required"].update(required)
        unit["span_annotated"] &= spans is not None
    return units


def delivered_support(annotations, evidence, turns, context_id):
    """Check explicit source entries against original dialogue AND final block text.

    IDs, summaries and visibility ledgers never establish delivery. Offsets are
    in the original block; checking its retained prefix handles nested packing.
    Historical entries use ordered, explicitly labelled lines or their retained
    prefixes. No context-wide prose matching is used.
    """
    try:
        units = gold_units(annotations, turns, context_id)
        if evidence is None:
            raise ValueError("final packed evidence unavailable")
        visible = defaultdict(list)
        for value in evidence:
            block = _dict(value)
            text, meta = block.get("text"), block.get("metadata") or {}
            if not isinstance(text, str):
                raise ValueError("final block text unavailable")
            if str(meta.get("context_id", context_id)) != str(context_id):
                raise ValueError("source block has a different conversation scope")
            entries = meta.get("source_turn_entries")
            if entries is None:
                raise ValueError("explicit source entries unavailable")
            if not isinstance(entries, list):
                raise ValueError("invalid source entries")
            if not entries and meta.get("provenance_basis") not in SEMANTIC_BASES and not meta.get("source_entries_complete"):
                raise ValueError("source-free block is unverifiable")
            offsets = meta.get("source_entry_offsets")
            cursor = 0
            for ordinal, entry in enumerate(entries):
                if not isinstance(entry, (list, tuple)) or len(entry) != 3 or not isinstance(entry[2], str):
                    raise ValueError("invalid source entry")
                _, turn_id, line = entry
                start = offsets[ordinal] if isinstance(offsets, list) and ordinal < len(offsets) else None
                if start is None:
                    candidates = [line]
                    prefix = re.match(r"  (.+?) \((.*?)\): ", line)
                    if block.get("native_type") == "raw_evidence_expansion" and prefix:
                        body = line[prefix.end():]
                        candidates += [f"  {turn_id} | {prefix[1]}: " + body,
                                       f"  {turn_id} | {prefix[1]} ({prefix[2]}): " + body]
                    start = -1
                    for candidate in candidates:
                        position = text.find(candidate, cursor)
                        # A labelled line prefix establishes its position even
                        # if the final pack ends in the middle of the body.
                        if position < 0:
                            marker = candidate.split(": ", 1)[0] + ": "
                            if marker != candidate + ": ":
                                position = text.find(marker, cursor)
                        if position >= 0:
                            line, start = candidate, position
                            break
                    if start < 0:
                        if not meta.get("truncated"):
                            raise ValueError("source entry rendering unverifiable")
                        continue
                    # Advance across ALL source entries, including non-gold
                    # turns, so repeated text cannot impersonate a later turn.
                    cursor = start + len(line)
                sessions = block.get("source_session_ids") or []
                keys = [key for key in units if key[2] == str(turn_id) and
                        (not sessions or key[1] in {str(s) for s in sessions})]
                if len(keys) > 1:
                    raise ValueError("source entry session is ambiguous")
                if not keys:
                    continue
                key = keys[0]
                original = units[key]["text"]
                # Original text must be in the source BODY. A short turn such
                # as "Alice" must not match a speaker/date label alone.
                marker = line.find(": ")
                body_start = 0 if line == original else marker + 2 if marker >= 0 else -1
                if body_start < 0 or line[body_start:body_start + len(original)] != original:
                    raise ValueError("source entry disagrees with original dialogue")
                if type(start) is not int or start < 0:
                    raise ValueError("invalid source entry offset")
                retained = max(0, min(len(line), len(text) - start))
                actual = text[start:start + retained]
                if actual != line[:retained]:
                    # Token-prefix decoding can end with a replacement
                    # character inside a Unicode codepoint. Preserve earlier
                    # complete units and require exact retained source bytes.
                    shared = next((i for i, (a, b) in enumerate(zip(actual, line)) if a != b), retained)
                    if not meta.get("truncated") or (shared < body_start <= retained):
                        raise ValueError("source offset disagrees with final block")
                    retained = shared
                body_end = min(len(original), retained - body_start)
                if body_end > 0:
                    visible[key].append((0, body_end))
        matched, matched_units, total_units = [], 0, 0
        for key, unit in units.items():
            hits = [any(a <= start and end <= b for a, b in visible[key])
                    for start, end in unit["required"]]
            total_units += len(hits)
            matched_units += sum(hits)
            if all(hits):
                matched.append(list(key))
        return {"support_metric_version": SUPPORT_METRIC_VERSION, "delivered_support_available": True,
                "delivered_gold_turn_recall_availability_count": 1,
                "complete_delivered_support_availability_count": 1,
                "delivered_gold_turn_recall": len(matched) / len(units),
                "complete_delivered_support": matched_units == total_units,
                "gold_source_turn_count": len(units), "gold_evidence_unit_count": total_units,
                "delivered_evidence_unit_count": matched_units, "delivered_source_identities": matched}
    except (ValueError, TypeError, KeyError) as exc:
        return unavailable(str(exc))


def support_summary(qualities):
    qualities = list(qualities)
    available = [q for q in qualities if q.get("delivered_support_available")]
    result = {"support_metric_version": SUPPORT_METRIC_VERSION,
              "support_metric_label": "annotated original source coverage in final reader evidence",
              "provenance_metric_label": "attached source IDs (diagnostic; not delivered text)"}
    # The available-only diagnostic can overstate coverage on a partial set.
    # Report confirmed delivery against every primary question as a lower bound.
    verified = sum(bool(q["complete_delivered_support"]) for q in available)
    result.update(
        verified_source_support=verified / len(qualities) if available else None,
        verified_source_support_count=verified,
        source_support_query_count=len(qualities),
    )
    for field in ("delivered_gold_turn_recall", "complete_delivered_support"):
        result[field] = sum(q[field] for q in available) / len(available) if available else None
        result[field + "_availability_count"] = len(available)
        result[field + "_unavailable_count"] = len(qualities) - len(available)
    return result
