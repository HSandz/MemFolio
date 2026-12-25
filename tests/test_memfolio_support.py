"""Delivered annotated-source coverage and offline replay; no API clients."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from benchmarks.locomo.native_unified.backends import MemFolioRetrievalBackend
from benchmarks.locomo.native_unified.budget import pack_evidence
from benchmarks.locomo.native_unified.evaluator import NativeUnifiedLoCoMoEvaluator
from benchmarks.locomo.native_unified.renderer import RENDERER_VERSION, render_evidence
from benchmarks.locomo.native_unified.support import delivered_support, support_summary
from benchmarks.locomo.native_unified.types import RetrievedEvidence
from methods.memfolio_agent import MemFolioAgent
from scripts.analyze_memfolio_support import analyze, paired, token_composition
from src.result import ResultCollector


def turns(context='c', session='s'):
    return [dict(sample_id=context, session_id=session, turn_id=str(i), speaker='Alice', text=text)
            for i, text in enumerate(['first complete turn', 'second lengthy turn'], 1)]


def source(text=None, context='c', session='s'):
    lines = ['  Alice (date): first complete turn', '  Alice (date): second lengthy turn']
    full = 'Header\n' + '\n'.join(lines)
    return RetrievedEvidence(full if text is None else text, native_id='block',
             source_turn_ids=['1', '2'], source_session_ids=[session],
             metadata={'source_turn_entries': [('e', str(i), line) for i, line in enumerate(lines, 1)],
                       'source_entry_offsets': [len('Header\n'), len('Header\n' + lines[0] + '\n')],
                       'source_entries_complete': True, 'context_id': context})


def test_provenance_without_original_text_is_zero_and_unknown_artifact_unavailable():
    block = RetrievedEvidence('summary of first complete turn', source_turn_ids=['1'],
              metadata={'source_turn_entries': [], 'provenance_basis': 'claim_evidence_refs'})
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator._support_turns = {'c': turns()}
    q = evaluator._support_quality(SimpleNamespace(evidence=['1']), {'context_id': 'c', 'evidence': [block]})
    assert q['evidence_recall_at_context_budget'] == 1
    assert q['delivered_gold_turn_recall'] == 0
    assert q['complete_delivered_support'] is False
    block.metadata = {}
    assert not delivered_support(['1'], [block], turns(), 'c')['delivered_support_available']


def test_complete_source_duplicates_and_conversation_scope():
    block = source()
    q = delivered_support(['1', '1', '2'], [block, block], turns() + turns('other'), 'c')
    assert q['delivered_gold_turn_recall'] == 1
    assert q['gold_source_turn_count'] == 2
    assert q['complete_delivered_support'] is True
    assert not delivered_support(['1'], [source(context='other')], turns(), 'c')['delivered_support_available']
    assert delivered_support(['1'], [source(context='other')], turns('other'), 'other')['delivered_gold_turn_recall'] == 1


def test_partial_block_preserves_earlier_complete_turn_and_annotated_span():
    block = source('Header\n  Alice (date): first complete turn\n  Alice (date): second')
    block.metadata['truncated'] = True
    q = delivered_support(['1', '2'], [block], turns(), 'c')
    assert q['delivered_gold_turn_recall'] == .5
    assert q['complete_delivered_support'] is False
    for span in ['second', {'start': 0, 'end': 6, 'text': 'second'}]:
        q = delivered_support([{'turn_id': '2', 'required_spans': [span]}], [block], turns(), 'c')
        assert q['complete_delivered_support'] is True
    q = delivered_support([{'turn_id': '2', 'spans': ['second', 'lengthy']}], [block], turns(), 'c')
    assert q['delivered_gold_turn_recall'] == 0
    assert q['delivered_evidence_unit_count'] == 1


def test_outer_packing_loses_support_despite_internal_ledger_and_ids():
    block = source()
    # Use a character tokenizer to preserve the final rendered source offsets.
    packed, _ = pack_evidence([block], len(render_evidence([block])) - 4, len,
                             lambda x, n: x[:n], render_evidence)
    assert packed[0].source_turn_ids == ['1', '2']
    assert packed[0].metadata['truncated']
    q = delivered_support(['1', '2'], packed, turns(), 'c')
    assert q['delivered_gold_turn_recall'] == .5
    assert delivered_support(['1', '2'], [block], turns(), 'c')['complete_delivered_support']


@pytest.mark.parametrize('gold,evidence,original', [([], [source()], turns()),
                        (['1'], None, turns()), (['1'], [source()], None),
                        (['missing'], [source()], turns()),
                        ([{'turn_id': '1', 'spans': ['absent']}], [source()], turns())])
def test_missing_or_unverifiable_inputs_are_unavailable(gold, evidence, original):
    q = delivered_support(gold, evidence, original, 'c')
    assert not q['delivered_support_available']
    assert q['delivered_gold_turn_recall'] is None
    assert q['complete_delivered_support'] is None


def test_duplicate_turn_ids_across_sessions_require_scope():
    original = turns() + turns(session='other')
    assert not delivered_support(['1'], [source()], original, 'c')['delivered_support_available']
    q = delivered_support([{'turn_id': '1', 'session_id': 's'},
                           {'turn_id': '1', 'session_id': 'other'}], [source()], original, 'c')
    assert q['delivered_gold_turn_recall'] == .5


def test_historical_source_lines_and_dense_format_are_verified():
    block = source()
    block.metadata.pop('source_entry_offsets')
    assert delivered_support(['1', '2'], [block], turns(), 'c')['complete_delivered_support']
    block.native_type = 'raw_evidence_expansion'
    block.text = 'Header\n  1 | Alice: first complete turn\n  2 | Alice: second lengthy turn'
    assert delivered_support(['1', '2'], [block], turns(), 'c')['complete_delivered_support']
    block.text = 'Header\nfirst complete turn (summary)'
    assert not delivered_support(['1'], [block], turns(), 'c')['delivered_support_available']


def test_summary_availability_excludes_unknowns():
    summary = support_summary([delivered_support(['1'], [source()], turns(), 'c'),
                               delivered_support([], [source()], turns(), 'c')])
    assert summary['delivered_gold_turn_recall'] == 1
    assert summary['complete_delivered_support_availability_count'] == 1
    assert summary['complete_delivered_support_unavailable_count'] == 1
    assert summary['verified_source_support'] == 0.5
    assert summary['verified_source_support_count'] == 1
    assert summary['source_support_query_count'] == 2
    assert support_summary([])['verified_source_support'] is None


def test_adapter_retains_diagnostics_without_duplicating_text():
    backend = MemFolioRetrievalBackend(SimpleNamespace(set_context_id=lambda _: None), {})
    extra = {'retrieval_diagnostics_level': 'full', 'selected_claim_count': 3,
             'final_source_evidence': [source().__dict__]}
    retrieved = backend._records_from_prepared({'native_evidence': [source().__dict__], 'extra': extra}, 'test')
    assert retrieved.metadata['method_retrieval']['selected_claim_count'] == 3
    assert 'final_source_evidence' not in retrieved.metadata['method_retrieval']


def test_export_offsets_use_actual_rendering_after_internal_truncation():
    line = '  1 | Alice: first complete turn'
    block = {'text': 'Header\n' + line, 'source_turn_entries': [('e', '1', 'legacy line')],
             'rendered_source_turn_entries': [('e', '1', line)], 'source_session_id': 's'}
    result = MemFolioAgent._native_evidence_from_blocks([
        {'block': block, 'text': block['text'][:-4], 'truncated': True}], [])
    assert result[0]['metadata']['source_entry_offsets'] == [7]
    assert delivered_support(['1'], result, turns(), 'c')['delivered_gold_turn_recall'] == 0


def offline_fixture(tmp_path):
    data = [{'sample_id': 'c', 'conversation': {'speaker_a': 'Alice', 'speaker_b': 'Bob',
             'session_1': [{'dia_id': '1', 'speaker': 'Alice', 'text': 'first complete turn'},
                           {'dia_id': '2', 'speaker': 'Alice', 'text': 'second lengthy turn'}]},
             'qa': [{'question': 'q', 'answer': 'a', 'category': 4, 'evidence': ['1', '2']}]}]
    dataset = tmp_path / 'dataset.json'; dataset.write_text(json.dumps(data))
    block = source(session='1')
    record = {'context_id': 'c', 'query_id': 'c_q0', 'evidence': [block.__dict__],
              'renderer_version': RENDERER_VERSION,
              'rendered_evidence_sha256': hashlib.sha256(render_evidence([block]).encode()).hexdigest()}
    (tmp_path / 'native_unified_retrieval.json').write_text(json.dumps({'records': {'r': record}}))
    (tmp_path / 'test_query_answer.json').write_text(json.dumps({'queries': [
        {'context_id': 'c', 'query_id': 'c_q0', 'score': 1, 'evaluation_details': {'official_f1': 1, 'category': 4}}]}))
    return dataset, record


def test_offline_reanalysis_leaves_cached_answers_and_historical_budgets_untouched(tmp_path):
    dataset, record = offline_fixture(tmp_path)
    cache = tmp_path / 'native_unified_reader_answers.json'; cache.write_text('{"answers": {"r": "cached"}}')
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    report = analyze(tmp_path, dataset)
    assert report['summary']['delivered_gold_turn_recall'] == 1
    assert report['summary']['answer_f1']['mean'] == 1
    assert report['summary']['stages']['candidate_retrieval']['availability_count'] == 0
    assert all(p.read_bytes() == before[p.name] for p in tmp_path.iterdir())
    record['rendered_evidence_sha256'] = 'invalid'
    (tmp_path / 'native_unified_retrieval.json').write_text(json.dumps({'records': {'r': record}}))
    assert analyze(tmp_path, dataset)['summary']['delivered_gold_turn_recall'] is None


def test_completed_sequential_resume_recomputes_support_preserving_cached_quality(tmp_path):
    dataset, record = offline_fixture(tmp_path)
    result = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    result._retrieval_path = tmp_path / 'native_unified_retrieval.json'
    result._progress_path = tmp_path / 'progress.json'
    result._support_turns = {'c': turns(session='1')}
    result._support_queries = {('c', 'c_q0'): SimpleNamespace(evidence=['1', '2'])}
    result._progress_identity = lambda: 'unchanged'
    result.collector = ResultCollector()
    result._unit_memory_digests = {}
    stored = {'query_id': 'c_q0', 'query_type': 'single_hop', 'score': 1, 'is_correct': True,
              'model_output': 'cached', 'expected_answer': 'a', 'question': 'q', 'context_id': 'c',
              'details': {'common_judge': {'score': 1}, 'locomo_retrieval_quality': {'available': True}}}
    result._progress_path.write_text(json.dumps({'batch_mode': 'sequential', 'progress_identity': 'unchanged',
                                               'results': [stored], 'completed_contexts': ['c']}))
    assert result._restore_context_progress() == {'c'}
    restored = result.results[0]
    assert restored.model_output == 'cached'
    assert restored.details['common_judge']['score'] == 1
    assert restored.details['locomo_retrieval_quality']['complete_delivered_support']


def test_paired_bootstrap_uses_conversations_and_context_scoped_query_ids():
    def run(shift):
        return {'queries': [{'context_id': c, 'query_id': q, 'category': 4, 'answer_f1': base + shift,
                            'support': {'delivered_gold_turn_recall': base, 'complete_delivered_support': False}}
                           for c, q, base in [('a', 'q', 0), ('a', 'q2', 1), ('b', 'q', .5)]]}
    report = paired(run(0), run(.25), samples=50, seed=4)
    assert report['matched_query_count'] == 3
    assert report['bootstrap']['answer_f1_difference']['conversation_count'] == 2
    assert report['bootstrap']['answer_f1_difference']['ci_95'] == [.25, .25]
    assert report['by_category']['4']['delivered_gold_turn_recall_difference']['mean'] == 0


def test_tokenizer_mismatch_is_flagged_without_loading_another_tokenizer():
    report = token_composition([source().__dict__], {'name': 'cl100k_base', 'version': 'old'}, 'o200k_base')
    assert not report['available']
    assert 'differs' in report['reason']


def test_reader_cache_is_reused_when_only_support_metrics_change(tmp_path):
    evaluator = NativeUnifiedLoCoMoEvaluator.__new__(NativeUnifiedLoCoMoEvaluator)
    evaluator._answers_path = tmp_path / 'answers.json'
    evaluator._reader_identity = lambda: 'reader-unchanged'
    evaluator.primary_categories = [1, 2, 3, 4]
    evaluator.execute_categories = None
    evaluator.resume = True
    evaluator.verbose = False
    evaluator._support_turns = {'c': turns()}
    query = SimpleNamespace(query_id='q', evidence=['1', '2'])
    item = {'query': query, 'context_id': 'c', 'evidence': [source()],
            'reader_request_identity': 'request-unchanged', 'rendered_evidence_sha256': 'hash', 'prepared': {}}
    pending = {'r': item}
    evaluator._save_answers({'r': 'cached'}, pending)
    item['support'] = evaluator._support_quality(query, item)
    responses, _ = evaluator._read_answers(SimpleNamespace(answer=lambda _: pytest.fail('paid reader called')), pending)
    assert responses == {'r': 'cached'}
    assert item['support']['complete_delivered_support']


def test_legacy_artifacts_require_final_blocks_not_visibility_ledgers(tmp_path):
    dataset, record = offline_fixture(tmp_path)
    (tmp_path / 'native_unified_retrieval.json').unlink()
    legacy = {'records': [{'context_id': 'c', 'query_id': 'c_q0',
              'method_retrieval': {'final_source_evidence': record['evidence'],
                                   'retrieval_diagnostics_level': 'full'}}]}
    path = tmp_path / 'test_retrieval_records.json'
    path.write_text(json.dumps(legacy))
    assert analyze(tmp_path, dataset)['summary']['delivered_gold_turn_recall'] == 1
    legacy['records'][0]['method_retrieval'] = {'final_visible_turn_ledger': [{'turn_id': '1'}]}
    path.write_text(json.dumps(legacy))
    assert analyze(tmp_path, dataset)['summary']['delivered_gold_turn_recall'] is None


def test_new_headlines_survive_result_serialization(tmp_path):
    from src.result import EvaluationReport
    summary = support_summary([delivered_support(['1'], [source()], turns(), 'c')])
    summary.update(total=1, mean_f1=1, f1_query_count=1)
    report = EvaluationReport('method', 'model', 'locomo', 'start', 'end', 1,
                               summary, metadata={'locomo_protocol': 'native_unified'})
    path = ResultCollector()._save_result_json(report, tmp_path, 'run', {})
    score = json.loads(path.read_text())['score_summary']
    assert score['delivered_gold_turn_recall'] == 1
    assert score['complete_delivered_support_availability_count'] == 1
    assert score['support_metric_version'] == summary['support_metric_version']
    assert score['verified_source_support'] == 1
    assert score['verified_source_support_count'] == score['source_support_query_count'] == 1


def test_historical_duplicate_text_does_not_impersonate_a_later_gold_turn():
    line = '  Alice (date): identical'
    block = RetrievedEvidence('Header\n' + line, source_session_ids=['s'],
             metadata={'source_turn_entries': [('e', '1', line), ('e', '2', line)], 'truncated': True})
    original = [dict(sample_id='c', session_id='s', turn_id=i, speaker='Alice', text='identical') for i in ['1', '2']]
    assert delivered_support(['2'], [block], original, 'c')['delivered_gold_turn_recall'] == 0


def test_historical_partial_line_checks_annotated_span():
    block = source('Header\n  Alice (date): first complete turn\n  Alice (date): second')
    block.metadata.pop('source_entry_offsets')
    block.metadata['truncated'] = True
    q = delivered_support([{'turn_id': '2', 'spans': ['second']}], [block], turns(), 'c')
    assert q['complete_delivered_support']


def test_truncated_decoder_replacement_does_not_discard_complete_earlier_turns():
    block = source('Header\n  Alice (date): first complete turn\n  Alice (date): second length\ufffd')
    block.metadata['truncated'] = True
    q = delivered_support(['1', '2'], [block], turns(), 'c')
    assert q['delivered_support_available']
    assert q['delivered_gold_turn_recall'] == .5


def test_speaker_label_cannot_substitute_for_same_named_original_turn():
    line = '  Alice (date): Alice'
    original = [dict(sample_id='c', session_id='s', turn_id='1', speaker='Alice', text='Alice')]
    block = RetrievedEvidence('Header\n  Alice (date): ', source_session_ids=['s'], metadata={
        'source_turn_entries': [('e', '1', line)], 'source_entry_offsets': [7], 'truncated': True})
    assert delivered_support(['1'], [block], original, 'c')['delivered_gold_turn_recall'] == 0
    block.text += 'Alice'
    assert delivered_support(['1'], [block], original, 'c')['delivered_gold_turn_recall'] == 1


def test_offline_tokenizer_missing_asset_never_downloads(tmp_path, monkeypatch):
    import tiktoken
    import tiktoken.registry
    monkeypatch.setattr(tiktoken.registry, 'ENCODINGS', {})
    monkeypatch.setenv('TIKTOKEN_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(tiktoken, 'get_encoding', lambda _: pytest.fail('attempted tokenizer download'))
    report = token_composition([source().__dict__], {'name': 'cl100k_base', 'version': tiktoken.__version__}, None)
    assert not report['available']
    assert 'offline' in report['reason']


def test_pairs_without_conversation_scope_remain_unavailable():
    report = paired({'queries': [{'query_id': 'q', 'answer_f1': 0, 'support': {}}]},
                    {'queries': [{'query_id': 'q', 'answer_f1': 1, 'support': {}}]}, samples=10)
    assert report['matched_query_count'] == 0
    assert report['unscoped_pair_count'] == 1
    assert not report['bootstrap']['answer_f1_difference']['available']


def test_historical_final_strip_preserves_earlier_turns_without_truncation_flag():
    block = source()
    block.metadata.pop('source_entry_offsets')
    entries = block.metadata['source_turn_entries']
    entries[1] = ('e', '2', entries[1][2] + '   ')
    original = turns()
    original[1]['text'] += '   '
    q = delivered_support(['1', '2'], [block], original, 'c')
    assert q['delivered_support_available']
    assert q['delivered_gold_turn_recall'] == .5
