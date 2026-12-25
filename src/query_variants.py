"""Query-only LoCoMo retrieval overrides for frozen memory snapshots."""

from dataclasses import replace

ABLATIONS = {
    "no-claims": {"retrieve_claims": False},
    "no-episodes": {"retrieve_episodes": False},
    "no-structured": {"retrieve_claims": False, "retrieve_episodes": False},
    "no-turns": {"retrieve_turns": False},
    "no-expansion": {"raw_evidence_expansion_enabled": False},
    "no-reconstruction": {"provenance_reconstruction_enabled": False},
    "topk": {"selector_mode": "topk"},
}
EVIDENCE_COUNTS = range(2, 25, 2)


def query_variant(method, dataset, ablation=None, evidence_count=None):
    """Keep the frozen memory, reader, judge and tokenizer fixed across conditions."""
    if dataset.dataset_name != "locomo" or method.method_name != "memfolio":
        raise ValueError("Retrieval overrides require a MemFolio LoCoMo memory run")
    if ablation in ABLATIONS and evidence_count is None:
        delta = ABLATIONS[ablation]
    elif ablation is None and evidence_count in EVIDENCE_COUNTS:
        # A single pool lets all three channels compete for E slots.
        delta = {"evidence_count": evidence_count, "turn_evidence_count": 0}
    else:
        raise ValueError(
            "Choose one supported ablation or even evidence count from 2 to 24"
        )
    retrieval = {**method.retrieval_config, **delta}
    return replace(
        method,
        retrieval_config=retrieval,
        agent_params={**method.agent_params, **delta},
        raw_config={**method.raw_config, "retrieval_config": retrieval.copy()},
    ), delta.copy()
