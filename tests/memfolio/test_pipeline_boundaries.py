from types import SimpleNamespace
from methods.memfolio_agent import MemFolioAgent
from methods.memfolio.config import MemFolioBuildConfig, MemFolioRetrievalConfig

class E:
    def embed_documents(self, texts): return [[1.0, 0.0] for _ in texts]
    def embed_query(self, text): return [1.0, 0.0]

def agent(**kwargs):
    c = SimpleNamespace(chat=lambda *_a, **_k: SimpleNamespace(content='ok'))
    return MemFolioAgent(llm_client=c, memory_llm_client=c, embedding_client=E(), **kwargs)

def test_typed_views_preserve_legacy_config_values():
    value = agent(raw_evidence_expansion_enabled=True)
    assert isinstance(value._build_options, MemFolioBuildConfig)
    assert isinstance(value._retrieval_options, MemFolioRetrievalConfig)
    assert dict(value._build_options.values) == value._build_config
    assert dict(value._retrieval_options.values) == value._retrieval_config

def test_extracted_pipeline_modules_are_used(monkeypatch):
    value = agent()
    called = []
    from methods.memfolio.context import expansion
    original = expansion._expanded_raw_evidence_blocks
    monkeypatch.setattr(expansion, '_expanded_raw_evidence_blocks', lambda *args: (called.append(True) or ([], {})))
    value._expanded_raw_evidence_blocks(None, [], [], {}, (), (), '')
    assert called
    monkeypatch.setattr(expansion, '_expanded_raw_evidence_blocks', original)

def test_historical_public_imports_remain_compatible():
    from methods.memfolio.context import fit_context, render_claim, render_episode
    from methods.memfolio.retrieval import MemFolioRetriever

    assert callable(fit_context)
    assert callable(render_claim)
    assert callable(render_episode)
    assert MemFolioRetriever is not None

def test_extracted_context_modules_do_not_import_agent():
    from pathlib import Path

    root = Path(__file__).parents[2] / "methods" / "memfolio" / "context"
    for name in ("builder.py", "expansion.py"):
        source = (root / name).read_text(encoding="utf-8")
        assert "memfolio_agent" not in source
