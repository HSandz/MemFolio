"""Offline reconstruction ablation at the post-selection reader boundary."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmarks.locomo.native_unified.backends import MemFolioRetrievalBackend
from benchmarks.locomo.native_unified.budget import pack_evidence
from benchmarks.locomo.native_unified.renderer import render_evidence
from benchmarks.medmemorybench.checkpoint import compute_build_config_hash, compute_memory_query_compatibility_hash
from methods.memfolio.schemas import Claim, Episode, EvidenceRef, TurnEvidence
from methods.memfolio.store import MemFolioStore
from methods.memfolio_agent import MemFolioAgent
from src.config import DatasetConfig, MethodConfig, method_config_from_snapshot


class Embedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def agent(**kwargs):
    def no_api(*_args, **_kwargs):
        pytest.fail("Reader preparation must not call a model")

    client = SimpleNamespace(chat=no_api)
    return MemFolioAgent(
        llm_client=client, memory_llm_client=client, embedding_client=Embedder(),
        evidence_count=3, candidate_count=10, max_source_excerpts_per_claim=1,
        max_episode_source_excerpts_total=1, **kwargs,
    )


def store_and_order():
    store = MemFolioStore("ctx")
    for session, ids in (("one", "abc"), ("two", "de")):
        episode = Episode(
            f"E-{session}", "ctx", session, 0 if session == "one" else 1,
            None, "2025-01-01", ["User"], "primary_user", "archived transcript",
            f"Compact summary {session}",
            [TurnEvidence(key, "User", "user", f"SOURCE-{key}", image_caption=f"IMAGE-{key}") for key in ids],
        )
        store.add_episode(episode, [1.0, 0.0], [[1.0, 0.0] for _ in ids])
    store.add_claim(Claim(
        "C", "User", "primary_user", "fact", "compact value",
        evidence=[EvidenceRef("E-one", "one", ["a"]), EvidenceRef("E-two", "two", ["d"])],
    ), [1.0, 0.0])
    keys = {meta["source_turn_id"]: key for key, meta in store.turn_metadata.items()}
    order = [
        {"id": "C", "type": "state_claim", "score": 1.0},
        {"id": keys["a"], "type": "turn", "score": .95},
        {"id": "E-one", "type": "episode", "score": .9},
        {"id": keys["e"], "type": "turn", "score": .8},
    ]
    return store, order


def prepare(instance, store, order):
    selected, extra = instance._effective_evidence_selection(store, deepcopy(order), [[1.0, 0.0]])
    return instance._compile_query_context("What happened?", None, store, selected, extra, [[1.0, 0.0]])


@pytest.mark.parametrize("layout", ["memory_first", "evidence_first", "interleaved_provenance"])
@pytest.mark.parametrize("raw_budget", [None, 0, 10000])
def test_omitted_and_true_preserve_complete_output(layout, raw_budget):
    store, order = store_and_order()
    settings = {"answer_context_layout": layout, "raw_evidence_expansion_enabled": raw_budget is not None}
    if raw_budget is not None:
        settings["raw_evidence_token_budget"] = raw_budget
    omitted = agent(**settings)
    explicit = agent(provenance_reconstruction_enabled=True, **settings)
    assert prepare(omitted, store, order) == prepare(explicit, store, order)
    # A pre-switch settings dictionary also has the same default behavior.
    omitted._retrieval_config.pop("provenance_reconstruction_enabled")
    assert prepare(omitted, store, order) == prepare(explicit, store, order)


@pytest.mark.parametrize("layout", ["memory_first", "evidence_first", "interleaved_provenance"])
@pytest.mark.parametrize("excerpt_mode", ["global", "joint", "soft_support_global"])
@pytest.mark.parametrize("scaffold", ["compact", "provenance_dedup"])
@pytest.mark.parametrize("raw_budget", [None, 0, 10000])
def test_false_preserves_selection_and_direct_turn_but_suppresses_every_support_path(
    monkeypatch, layout, excerpt_mode, scaffold, raw_budget,
):
    store, order = store_and_order()
    settings = dict(
        answer_context_layout=layout, episode_excerpt_mode=excerpt_mode,
        structured_scaffold_mode=scaffold, raw_evidence_expansion_enabled=raw_budget is not None,
        raw_evidence_token_budget=10000 if raw_budget is None else raw_budget,
    )
    # Compact records are the control for selection and normal source blocks;
    # the disabled arm also covers the optional pointer scaffold.
    enabled = agent(**{**settings, "structured_scaffold_mode": "compact"})
    disabled = agent(provenance_reconstruction_enabled=False, **settings)
    baseline = prepare(enabled, store, order)

    def forbidden_expansion(*_args, **_kwargs):
        pytest.fail("Disabled reconstruction must skip raw-window expansion")

    monkeypatch.setattr(disabled, "_expanded_raw_evidence_blocks", forbidden_expansion)
    result = prepare(disabled, store, order)
    assert result["extra"]["selected_ids"] == baseline["extra"]["selected_ids"]
    assert result["extra"]["deduplicated_turn_count"] == baseline["extra"]["deduplicated_turn_count"] == 1
    assert result["extra"]["selected_turn_ids_after_dedup"] == baseline["extra"]["selected_turn_ids_after_dedup"]
    # All records retain scores, immutable ranks, and selected provenance IDs.
    for before, after in zip(baseline["retrieved_memories"], result["retrieved_memories"]):
        assert {k: v for k, v in before.items() if k not in {"included_in_context", "included_provenance_evidence"}} == {
            k: v for k, v in after.items() if k not in {"included_in_context", "included_provenance_evidence"}
        }
    normal_direct = prepare(agent(raw_evidence_expansion_enabled=False), store, order)
    assert [r for r in result["native_evidence"] if r["native_type"] == "direct_turn"][0]["text"] == [
        r for r in normal_direct["native_evidence"] if r["native_type"] == "direct_turn"
    ][0]["text"]
    assert {r["native_type"] for r in result["native_evidence"]} == {"claim", "episode", "direct_turn"}
    assert not result["extra"]["provenance_reconstruction_enabled"]
    assert not result["extra"]["raw_evidence_expansion_enabled"]
    assert disabled._retrieval_config["raw_evidence_expansion_enabled"] == (raw_budget is not None)
    for field in ("residual_source_turn_count", "residual_claim_evidence_turn_count", "residual_episode_excerpt_turn_count", "raw_evidence_token_count"):
        assert result["extra"][field] == 0
    assert result["extra"]["included_provenance_evidence"] == []
    assert result["extra"]["final_visible_turn_ledger_route_counts"] == {"direct_turn": 1}

    backend = MemFolioRetrievalBackend(disabled, {})
    backend.bind_conversation(SimpleNamespace(sample_id="ctx", turns=()))
    evidence = backend._records_from_prepared(result, "offline").evidence
    packed, _ = pack_evidence(evidence, 10000, disabled.count_tokens, disabled.truncate_to_tokens, render_evidence)
    payloads = [result["context"], result["messages"][-1]["content"], render_evidence(packed)]
    for payload in payloads:
        assert "SOURCE-e" in payload and "IMAGE-e" in payload
        assert "compact value" in payload and "Compact summary one" in payload
        for key in "abcd":
            assert f"SOURCE-{key}" not in payload and f"IMAGE-{key}" not in payload
    if raw_budget == 0:
        # The enabled control exercises both normal residual excerpts and the
        # supplemental second provenance ref omitted by the excerpt limit.
        assert "SOURCE-d" in baseline["context"]
        assert baseline["extra"]["residual_claim_evidence_turn_count"] == 2
    elif raw_budget == 10000:
        assert baseline["extra"]["raw_evidence_token_count"] > 0
        assert "SOURCE-c" in baseline["context"]


@pytest.mark.parametrize("legacy", [False, True])
def test_config_default_query_snapshot_and_build_identity(legacy):
    base = {"method_name": "memfolio", "agent_params" if legacy else "retrieval_config": {}}
    configs = [MethodConfig.from_dict(base)]
    for mode in (True, False):
        raw = deepcopy(base)
        raw["agent_params" if legacy else "retrieval_config"]["provenance_reconstruction_enabled"] = mode
        configs.append(MethodConfig.from_dict(raw))
    assert [c.query_config()["provenance_reconstruction_enabled"] for c in configs] == [True, True, False]
    assert configs[0].snapshot_build_config() == configs[1].snapshot_build_config() == configs[2].snapshot_build_config()
    dataset = DatasetConfig.from_dict({"dataset_name": "fixture"})
    for fingerprint in (compute_build_config_hash, compute_memory_query_compatibility_hash):
        hashes = {fingerprint(config, dataset) for config in configs}
        assert len(hashes) == 1 and "" not in hashes
    for config in configs:
        restored = method_config_from_snapshot(dict(
            raw_config=config.raw_config, build_config=config.build_config,
            retrieval_config=config.retrieval_config, agent_params=config.agent_params,
        ))
        assert restored.query_config() == config.query_config()
        assert restored.snapshot_build_config() == config.snapshot_build_config()
        instance = agent(provenance_reconstruction_enabled=restored.agent_params["provenance_reconstruction_enabled"])
        assert instance._retrieval_options.values["provenance_reconstruction_enabled"] == config.query_config()["provenance_reconstruction_enabled"]
    old = method_config_from_snapshot({"raw_config": base, "retrieval_config": {}, "agent_params": {}})
    assert old.query_config()["provenance_reconstruction_enabled"] is True


@pytest.mark.parametrize("value", [None, 0, 1, "false", [], {}])
def test_non_boolean_values_are_rejected(value):
    with pytest.raises(ValueError, match="provenance_reconstruction_enabled must be boolean"):
        agent(provenance_reconstruction_enabled=value)
    with pytest.raises(ValueError, match="provenance_reconstruction_enabled must be boolean"):
        MethodConfig.from_dict({"method_name": "memfolio", "retrieval_config": {"provenance_reconstruction_enabled": value}})
    with pytest.raises(ValueError, match="provenance_reconstruction_enabled must be boolean"):
        method_config_from_snapshot({"raw_config": {"method_name": "memfolio"}, "retrieval_config": {"provenance_reconstruction_enabled": value}})


def test_switch_is_rejected_in_build_config():
    with pytest.raises(ValueError, match="retrieval settings in build_config: provenance_reconstruction_enabled"):
        MethodConfig.from_dict({"method_name": "memfolio", "build_config": {"provenance_reconstruction_enabled": False}})


def test_same_built_snapshot_serves_both_modes_without_rebuild(monkeypatch):
    built = agent(enable_state_compilation=False)
    built.set_context_id("ctx")
    built._memory_llm_client = SimpleNamespace(chat=lambda *_args, **_kwargs: SimpleNamespace(content=(
        '{"episode_summary":"Compact summary", "claims":[{"subject":"User",'
        '"predicate":"fact","value":"compact value","source_turn_ids":["a"]}]}'
    )))
    build_result = built.memorize("wrapper", memory_items=[
        {"source_session_id": "one", "source_turn_id": key, "speaker": "User", "content": f"SOURCE-{key}"}
        for key in "abe"
    ])
    assert build_result.success
    snapshot = built.export_memory_state()
    snapshot["embedding_artifacts"] = built.export_memory_binary_artifacts()
    original = deepcopy(snapshot)
    outputs = []
    for mode in (True, False):
        restored = agent(provenance_reconstruction_enabled=mode)

        def no_reembedding(*_args, **_kwargs):
            pytest.fail("Snapshot reuse must not regenerate persisted embeddings")

        monkeypatch.setattr(restored._embedder, "embed_documents", no_reembedding)
        restored.import_memory_state(snapshot)
        before = restored.export_memory_state()
        outputs.append(restored.prepare_batch_query("What happened?"))
        assert restored.export_memory_state() == before
        assert before == built.export_memory_state()
    assert snapshot.keys() == original.keys()
    assert snapshot["episodes"] == original["episodes"]
    assert outputs[0]["extra"]["selected_ids"] == outputs[1]["extra"]["selected_ids"]
    assert outputs[0]["messages"] != outputs[1]["messages"]


def test_full_support_diagnostics_preserve_reader_text_and_selection():
    store, order = store_and_order()
    compact = prepare(agent(retrieval_diagnostics_level='compact', raw_evidence_expansion_enabled=True,
                            raw_evidence_render_mode='provenance_dense'), store, order)
    full = prepare(agent(retrieval_diagnostics_level='full', raw_evidence_expansion_enabled=True,
                         raw_evidence_render_mode='provenance_dense'), store, order)
    assert compact['messages'] == full['messages']
    assert compact['context'] == full['context']
    assert compact['native_evidence'] == full['native_evidence']
    assert compact['extra']['selected_ids'] == full['extra']['selected_ids']
    assert 'support_stage_source_identities' not in compact['extra']
    assert full['extra']['support_stage_source_identities']['pre_internal_packing']
    selected = full['extra']['retrieval_stage_candidates']['final_memory_object_selection']
    assert all('source_identities' in row for row in selected)
    for block in full['native_evidence']:
        for entry, offset in zip(block['metadata']['source_turn_entries'], block['metadata']['source_entry_offsets']):
            assert offset is not None
            assert block['text'][offset:offset + len(entry[2])] == entry[2]
