"""Release compatibility and labelled synthetic offline integration coverage."""
import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.locomo.native_unified.backends import MemFolioRetrievalBackend
from benchmarks.locomo.native_unified.registry import BACKEND_STATUS, backend_capability, create_backend
from benchmarks.medmemorybench.checkpoint import compute_build_config_hash, compute_memory_query_compatibility_hash, compute_query_config_hash, is_supported_memory_manifest
from benchmarks.snapshot_artifacts import load_memory_state_embedding_artifacts, publish_memory_state_embedding_artifacts
from methods.memfolio.schemas import Episode, TurnEvidence
from methods.memfolio.store import MemFolioStore
from methods.memfolio_agent import MemFolioAgent
from scripts.migrate_memfolio_snapshot import migrate
from src.agent import AgentManager
from src.config import APIConfig, ConfigLoader, DatasetConfig, MethodConfig, method_config_from_snapshot
from src.preflight import dry_run_summary
from utils.llm_client import LLMResponse, get_usage_tracker


@pytest.mark.parametrize('name', ['unknown','long_context','embedding_rag','bm25_rag','amem','mem0','memos','memoryos','structmem','lightmem','hipporag','remem','mirix','letta','zep','memrl','memfolio_typo','prefix_memfolio'])
def test_removed_and_unknown_methods_fail_explicitly(name):
    with pytest.raises(ValueError,match='Unknown or removed method'):
        AgentManager._matched_method_key(name)
    with pytest.raises(ValueError,match='Unknown or removed method'):
        create_backend(name,SimpleNamespace())


def test_only_one_implementation_is_exposed():
    from methods import MemFolioAgent as ExportedAgent
    assert ExportedAgent is MemFolioAgent
    assert set(AgentManager.SUPPORTED_METHODS) == set(BACKEND_STATUS) == {'memfolio'}
    assert AgentManager._matched_method_key('event_state') == 'memfolio'
    assert AgentManager._matched_method_key('MemFolio') == 'memfolio'
    loader=ConfigLoader()
    assert all(name.startswith('memfolio_') for name in loader.list_method_configs())
    assert loader.load_method_config('event_state_gpt4o_mini').method_name == 'memfolio'


def test_legacy_configs_normalize_without_changing_payloads_or_hashes(monkeypatch):
    monkeypatch.setattr('src.config.get_api_config',lambda:APIConfig())
    old={'method_name':'event_state','method_type':'agentic_memory',
         'query_model':{'provider':'openai','name':'gpt-4o-mini'},
         'build_config':{'event_state_semantic_version':'2.12','enable_state_compilation':True},
         'retrieval_config':{'planner_mode':'off','evidence_count':8},
         'description':'literal event_state in an arbitrary description'}
    original=copy.deepcopy(old)
    new=copy.deepcopy(old);new['method_name']='memfolio';new['build_config']['memfolio_semantic_version']=new['build_config'].pop('event_state_semantic_version')
    a,b=MethodConfig.from_dict(old),MethodConfig.from_dict(new)
    assert old==original
    assert a.raw_config['description']==old['description']
    assert a.build_config==b.build_config
    dataset=DatasetConfig(dataset_name='medmemorybench')
    for fn in (compute_build_config_hash,compute_memory_query_compatibility_hash,compute_query_config_hash):
        assert fn(a,dataset) and fn(a,dataset)==fn(b,dataset)
    restored=method_config_from_snapshot({**asdict(a),'build_config':old['build_config'],'raw_config':old})
    assert restored.build_config==a.build_config
    conflict=copy.deepcopy(old);conflict['build_config']['memfolio_semantic_version']='999'
    with pytest.raises(ValueError,match='Conflicting legacy'):
        MethodConfig.from_dict(conflict)
    assert is_supported_memory_manifest({'format':'locomo.event_state_memory_manifest','version':2})
    assert is_supported_memory_manifest({'format':'locomo.memfolio_memory_manifest','version':2})


def _store():
    store=MemFolioStore('fixture')
    store.add_episode(Episode(episode_id='E-immutable',context_id='fixture',source_session_id='s1',source_session_index=0,
        source_event_id='event1',recorded_at='2024-01-01',participants=['Alice'],conversation_scope='primary_user',
        raw_text='literal event_state saved conversation',summary='Alice lives in Boston',
        turn_evidence=[TurnEvidence(turn_id='D1:1',speaker='Alice',role='user',text='literal EventStateAgent in evidence',
                                  source_session_id='s1',source_session_index=0,source_event_id='event1')]),
        embedding=[.5,.25],turn_embeddings=[[.75,.5]])
    return store


@pytest.mark.parametrize('schema',[4,5,6])
def test_legacy_snapshots_preserve_ids_provenance_and_vectors(tmp_path,schema):
    store=_store();state=store.export();state['method']='event_state'
    if schema in (4,5):
        state['schema_version']=schema;state.pop('embedding_artifacts')
        for name in store.EMBEDDING_ARTIFACT_NAMES:state[name]=getattr(store,name)
        loaded=MemFolioStore.from_export(state)
    else:
        for name,artifact in store.export_embedding_artifacts().items():state['embedding_artifacts'][name]['values']=artifact['values']
        path=tmp_path/'legacy.json';publish_memory_state_embedding_artifacts(state,path);path.write_text(json.dumps(state))
        state=json.loads(path.read_text());load_memory_state_embedding_artifacts(state,path)
        loaded=MemFolioStore.from_export(state)
        sidecar=next(tmp_path.glob('*.npy'));sidecar.write_bytes(sidecar.read_bytes()+b'corrupt')
        with pytest.raises(ValueError):load_memory_state_embedding_artifacts(json.loads(path.read_text()),path)
    assert loaded.episode_embeddings==store.episode_embeddings
    assert loaded.turn_embeddings==store.turn_embeddings
    assert asdict(loaded.episodes['E-immutable'])==asdict(store.episodes['E-immutable'])
    assert loaded.export()['method']=='memfolio'
    state['semantic_version']='2.11'
    with pytest.raises(ValueError,match='semantic version'):MemFolioStore.from_export(state)


def test_snapshot_migration_creates_valid_copy_and_preserves_original(tmp_path):
    store=_store();state=store.export();state['method']='event_state'
    for name,artifact in store.export_embedding_artifacts().items():state['embedding_artifacts'][name]['values']=artifact['values']
    source=tmp_path/'old.json';publish_memory_state_embedding_artifacts(state,source);source.write_text(json.dumps(state))
    original={p.name:p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='SHA256'):migrate(source,tmp_path/'bad','wrong')
    dest=migrate(source,tmp_path/'copy',digest)
    copied=json.loads(dest.read_text());load_memory_state_embedding_artifacts(copied,dest)
    restored=MemFolioStore.from_export(copied)
    assert restored.turn_embeddings==store.turn_embeddings
    assert all((tmp_path/name).read_bytes()==raw for name,raw in original.items())
    with pytest.raises(ValueError,match='new directory'):migrate(source,tmp_path/'copy',digest)


@pytest.mark.parametrize('section', ['build_config', 'effective_agent'])
def test_query_provenance_retains_legacy_memory_semantic_identity(tmp_path, section):
    from src.evaluator import Evaluator
    method = {'method_name': 'event_state'}
    version = {'event_state_semantic_version': '2.12'}
    method[section] = {'constructor_params': version} if section == 'effective_agent' else version
    source = tmp_path / 'historical-memory'
    (source / 'memory').mkdir(parents=True)
    config_path = source / 'run_config.json'
    config_path.write_text(json.dumps({'run_id': 'historical-build', 'method_config': method,
                                      'source_revision': {'commit_sha': 'historical-commit'}}))
    manifest_path = source / 'memory/manifest.json'
    manifest_path.write_text(json.dumps({'build_config_hash': 'historical-build-hash', 'snapshots': []}))
    originals = {path: path.read_bytes() for path in (config_path, manifest_path)}
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.memory_source_run_dir = source
    evaluator.dataset_config = DatasetConfig(dataset_name='medmemorybench')
    provenance = evaluator._memory_source_provenance()
    assert provenance['memory_semantic_version'] == '2.12'
    assert provenance['source_memory_run_id'] == 'historical-build'
    assert provenance['source_commit_sha'] == 'historical-commit'
    assert provenance['memory_configuration_hash'] == 'historical-build-hash'
    assert provenance['memory_manifest_sha256'] == hashlib.sha256(originals[manifest_path]).hexdigest()
    assert all(path.read_bytes() == raw for path, raw in originals.items())


def test_preflight_rejects_missing_data_and_lfs_pointers_without_clients(tmp_path,monkeypatch):
    monkeypatch.setattr('src.preflight.PROJECT_ROOT',tmp_path)
    method=MethodConfig.from_dict({'method_name':'memfolio','query_model':{'name':'gpt-4o-mini'}})
    dataset=DatasetConfig.from_dict({'dataset_name':'locomo','data':{'root_dir':'data','data_file':'locomo10.json'}})
    with pytest.raises(FileNotFoundError,match='Dataset file is missing'):dry_run_summary(method,dataset)
    (tmp_path/'data').mkdir();(tmp_path/'data/locomo10.json').write_text('version https://git-lfs.github.com/spec/v1\noid sha256:fixture\n')
    with pytest.raises(ValueError,match='Unhydrated Git LFS'):dry_run_summary(method,dataset)


def test_synthetic_locomo_memory_query_and_resume_run_with_injected_clients(tmp_path,monkeypatch):
    from benchmarks.locomo.native_unified.evaluator import NativeUnifiedLoCoMoEvaluator
    from benchmarks.locomo.native_unified.validation import validate_native_unified_run
    data=tmp_path/'data';data.mkdir()
    (data/'locomo10.json').write_text(json.dumps([{'sample_id':'synthetic',
        'conversation':{'speaker_a':'Alice','speaker_b':'Bob','session_1_date_time':'10:00 AM on 01 January, 2024',
                        'session_1':[{'dia_id':'D1:1','speaker':'Alice','text':'I live in Boston.','blip_caption':'A city photo'}]},
        'qa':[{'question':'Where does Alice live?','answer':'Boston','category':4,'evidence':['D1:1']}]}]))
    calls=[]
    class Embeddings:
        def embed_documents(self,texts):return [[1.,0.] for _ in texts]
        def embed_query(self,text):return [1.,0.]
    class Client:
        def chat(self,messages,**kwargs):
            calls.append(copy.deepcopy(messages));text=messages[0]['content']
            if 'Extract conversational memory' in text:
                assert 'Reference answer:' not in str(messages)
                content='{"episode_summary":"Alice lives in Boston", "claims":[{"subject":"Alice","predicate":"lives_in","value":"Boston","source_turn_ids":["D1:1"]}]}'
            elif 'Judge whether' in text:content='{"is_correct":true}'
            else:content='Boston'
            response=LLMResponse(content,input_tokens=12,output_tokens=3,model='fixture')
            get_usage_tracker().record(response);return response
    monkeypatch.setattr('benchmarks.locomo.native_unified.reader.create_llm_client',lambda *a,**k:Client())
    monkeypatch.setattr('benchmarks.locomo.native_unified.judge.create_llm_client',lambda *a,**k:Client())
    method=MethodConfig.from_dict({
        'method_name':'memfolio', 'method_type':'agentic_memory',
        'query_model':{'provider':'openai','name':'gpt-4o-mini','max_tokens':256},
        'memorize_model':{'provider':'openai','name':'gpt-4o-mini'},
        'judge_model':{'provider':'openai','name':'gpt-4o-mini','include_reason':False},
        'embedding':{'provider':'local','model':'BAAI/bge-small-en-v1.5'},
        'build_config':{'enable_state_compilation':False},
        'retrieval_config':{'planner_mode':'off'},
    })
    dataset=DatasetConfig.from_dict({'dataset_name':'locomo','language':'en','data':{'root_dir':str(data),'data_file':'locomo10.json'},
                                    'evaluation':{'locomo_protocol':'official_shared_reader'}})
    agent=MemFolioAgent(model='gpt-4o-mini',llm_client=Client(),memory_llm_client=Client(),embedding_client=Embeddings(),enable_state_compilation=False)
    monkeypatch.setattr('benchmarks.locomo.native_unified.evaluator.AgentManager',lambda *a,**k:SimpleNamespace(agent=agent))
    # Effective config resolution remains the real implementation for identities.
    from src.agent import AgentManager as RealManager
    monkeypatch.setattr(NativeUnifiedLoCoMoEvaluator,'_effective_adapter_params',lambda self,**k:RealManager.resolve_effective_init_params(method,dataset)[1])
    memory=tmp_path/'memory';memory.mkdir()
    evaluator=NativeUnifiedLoCoMoEvaluator(method,dataset,memory,execution_stage='memory',verbose=False)
    evaluator.evaluate()
    assert list(memory.rglob('*.npy'))
    snapshots=list(memory.rglob('*.json'));assert snapshots
    query_dir=tmp_path/'query';query_dir.mkdir()
    query=NativeUnifiedLoCoMoEvaluator(method,dataset,query_dir,execution_stage='query',memory_source_run_dir=memory,verbose=False)
    report=query.evaluate()
    assert report.summary['total']==1
    assert report.summary['mean_f1']==1.0
    assert any('A city photo' in str(message) for message in calls)
    original_queries=len(calls)
    resumed=NativeUnifiedLoCoMoEvaluator(method,dataset,query_dir,execution_stage='query',memory_source_run_dir=memory,resume=True,verbose=False)
    again=resumed.evaluate()
    assert again.summary['mean_f1']==1.0
    assert len(calls)==original_queries
