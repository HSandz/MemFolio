"""Prepare pinned English benchmark inputs without overwriting local datasets."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MEDICAL = ROOT / "data/medmemorybench_en_1939"
LOCOMO = ROOT / "data/locomo/data/locomo10.json"
HF = "https://huggingface.co/datasets/Cyan27/MedMemoryBench/resolve/8fff0b937c025eee3d123e96cccd883826542745/data/en/"
SOURCES = {
    "queries.parquet": (
        HF + "queries.parquet",
        "e7df46d3bc7f122c528b2054efeac1ca964da80334bfb70a59623d053a0e2782",
    ),
    "dialogues.parquet": (
        HF + "dialogues.parquet",
        "20b91b7cee522491d2b658ff51f8275a968dcb403a3baf5f817c2ec0103ed33a",
    ),
    "locomo10.json": (
        "https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json",
        "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
    ),
}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def obtain(name, directory, offline):
    url, expected = SOURCES[name]
    path = directory / name
    if not offline:
        with urlopen(url, timeout=120) as response, path.open("xb") as output:
            shutil.copyfileobj(response, output)
    if digest(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}. Check the dataset revision.")
    return path


def rows(path):
    import duckdb

    cursor = duckdb.connect().execute("SELECT * FROM read_parquet(?)", [str(path)])
    columns = [field[0] for field in cursor.description]
    # Avoid loading repeated session-level metadata for all 31,976 turns at once.
    while batch := cursor.fetchmany(256):
        for values in batch:
            yield dict(zip(columns, values))


def medical_files(dialogues, queries):
    sessions = {}
    grouped = {}
    for row in dialogues:
        persona, session = row["persona_id"], row["session_id"]
        by_id = sessions.setdefault(persona, {})
        if session not in by_id:
            by_id[session] = {
                **{
                    k: row[k]
                    for k in (
                        "persona_id",
                        "session_id",
                        "event_id",
                        "turn_count",
                        "kp_count",
                    )
                },
                "event_info": json.loads(row["event_info"]),
                "knowledge_points": json.loads(row["knowledge_points"]),
                "messages": [],
            }
        # User and assistant share each turn number. Preserve both in source order.
        by_id[session]["messages"].append({k: row[k] for k in ("turn", "role", "content", "agent_type")})
    for row in queries:
        query = dict(row)
        persona = query.pop("persona_id")
        if query["session_id"] not in sessions[persona] or query["session_id"] % 10:
            raise ValueError(f"Unresolved checkpoint for persona {persona}, query {query['query_id']}")
        for field in ("answers", "source_key_points", "metadata"):
            query[field] = json.loads(query[field])
        grouped.setdefault(persona, []).append(query)
    for persona, by_id in sessions.items():
        if list(by_id) != list(range(1, len(by_id) + 1)):
            raise ValueError(f"Sessions out of order for persona {persona}")
        directory = Path(f"persona_{persona}/eval")
        yield directory / "generated_dialogues.json", {"sessions": list(by_id.values())}
        yield directory / "generated_queries.json", {"queries": grouped[persona]}


def prepare_medical(directory, offline):
    dialogues = obtain("dialogues.parquet", directory, offline)
    queries = obtain("queries.parquet", directory, offline)
    MEDICAL.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MEDICAL.parent) as temp:
        target = Path(temp) / "prepared"
        for relative, data in medical_files(rows(dialogues), rows(queries)):
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
        if MEDICAL.exists():
            raise FileExistsError(MEDICAL)
        target.rename(MEDICAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("medmemorybench", "locomo", "all"), default="all")
    parser.add_argument(
        "--from-dir",
        type=Path,
        help="Use downloaded source files without network access",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        directory = args.from_dir or Path(temp)
        offline = args.from_dir is not None
        if args.dataset != "medmemorybench" and not LOCOMO.exists():
            source = obtain("locomo10.json", directory, offline)
            LOCOMO.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as original, LOCOMO.open("xb") as dest:
                shutil.copyfileobj(original, dest)
        if args.dataset != "locomo" and not MEDICAL.exists():
            prepare_medical(directory, offline)
    if __package__:
        from .verify_data import verify_data
    else:
        from verify_data import verify_data

    for path, status in verify_data(args.dataset).items():
        if status != "ok":
            parser.error(f"{status}: {path}. Existing paths are preserved. See docs/DATA.md.")
    print(f"Verified prepared data ({args.dataset}). Existing paths were preserved.")


if __name__ == "__main__":
    main()
