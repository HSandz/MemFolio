#!/usr/bin/env python3
"""Create a validated standalone MemFolio snapshot COPY; never migrate a run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.snapshot_artifacts import load_memory_state_embedding_artifacts, publish_memory_state_embedding_artifacts
from methods.memfolio.store import MemFolioStore
from utils.json_artifacts import atomic_dump_json


def migrate(source: Path, destination: Path, expected_sha256: str):
    source, destination = source.resolve(), destination.resolve()
    if destination == source or destination.exists():
        raise ValueError("Destination must be a new directory; historical snapshots are never overwritten")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Source snapshot SHA256 mismatch; use the recorded manifest hash")
    payload = json.loads(raw)
    if payload.get('format') == 'medmemorybench.memory_snapshot':
        recorded = payload.get('integrity_hash')
        identity = dict(payload);identity.pop('integrity_hash', None)
        actual = hashlib.sha256(json.dumps(identity,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if not recorded or recorded != actual:
            raise ValueError('Medical snapshot integrity mismatch')
        state = payload.get('memory_state')
    elif 'native_memory_state' in payload:
        if payload.get('schema_version') != 1 or payload.get('adapter_class') not in {'EventStateAgent','MemFolioAgent'}:
            raise ValueError('Unsupported Native-Unified snapshot envelope')
        state = payload['native_memory_state']
    else:
        state = payload
    if not isinstance(state, dict):raise ValueError('Snapshot has no memory state')
    load_memory_state_embedding_artifacts(state, source)
    store = MemFolioStore.from_export(state)  # Full schema/semantic/ID/vector checks.
    exported = store.export()
    for name, artifact in store.export_embedding_artifacts().items():
        exported['embedding_artifacts'][name]['values'] = artifact['values']
    destination.mkdir(parents=True, exist_ok=False)
    snapshot = destination / 'memory_state.json'
    publish_memory_state_embedding_artifacts(exported, snapshot)
    atomic_dump_json(snapshot,exported)
    atomic_dump_json(destination/'migration_receipt.json', {
        'operation':'snapshot copy only; not a resumable run',
        'source_sha256':expected_sha256,
        'destination_sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        'schema_version':store.SCHEMA_VERSION,'semantic_version':store.SEMANTIC_VERSION,
        'method':'memfolio',
    })
    return snapshot


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('destination',type=Path)
    parser.add_argument('--sha256',required=True,help='Source SHA256 from the historical manifest')
    args=parser.parse_args()
    print(migrate(args.source,args.destination,args.sha256))

if __name__=='__main__':main()
