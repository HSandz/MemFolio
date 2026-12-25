"""Verify local benchmark datasets offline against configs/data.sha256."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path("configs/data.sha256")
LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"
LINE_RE = re.compile(r"^([0-9a-fA-F]{64})(?:[ \t]+\*|[ \t]+)(.+)$")
LOCOMO_PATHS = ("data/locomo/data/locomo10.json",)
MEDMEMORYBENCH_PATHS = tuple(
    f"data/medmemorybench_en_1939/persona_{i}/eval/{name}"
    for i in range(1, 21)
    for name in ("generated_dialogues.json", "generated_queries.json")
)
EXPECTED_PATHS = {
    "locomo": LOCOMO_PATHS,
    "medmemorybench": MEDMEMORYBENCH_PATHS,
    "all": MEDMEMORYBENCH_PATHS + LOCOMO_PATHS,
}


def normalize_relpath(raw: str) -> str:
    path = raw.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    parts = path.split("/")
    if (
        not path
        or path[0] == "/"
        or path[-1] == "/"
        or re.match(r"^[A-Za-z]:", path)
        or any(p in ("", ".", "..") for p in parts)
    ):
        raise ValueError(f"Invalid relative path in manifest: {raw!r}")
    return "/".join(parts)


def classify_path(rel_path: str) -> str:
    if rel_path.startswith("data/locomo/"):
        return "locomo"
    if rel_path.startswith("data/medmemorybench_en_1939/"):
        return "medmemorybench"
    raise ValueError(f"Unsupported dataset path in manifest: {rel_path}")


def parse_manifest(manifest_path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for lineno, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        match = LINE_RE.match(raw_line.rstrip("\r\n"))
        if not match:
            raise ValueError(f"Malformed sha256sum line {lineno}")
        digest, raw_path = match.groups()
        rel_path = normalize_relpath(raw_path)
        classify_path(rel_path)
        if rel_path in entries:
            raise ValueError(f"Duplicate manifest entry on line {lineno}: {rel_path}")
        entries[rel_path] = digest.lower()
    if not entries:
        raise ValueError("Manifest contains no entries")
    return entries


def check_file(root: Path, rel_path: str, expected_sha256: str) -> str:
    target = root.joinpath(*rel_path.split("/"))
    if not target.resolve().is_relative_to(root.resolve()) or not target.is_file():
        return "missing"
    hasher = hashlib.sha256()
    with target.open("rb") as handle:
        first = handle.read(65536)
        if first.removeprefix(b"\xef\xbb\xbf").startswith(LFS_PREFIX):
            return "unhydrated_pointer"
        hasher.update(first)
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return "ok" if hasher.hexdigest() == expected_sha256 else "wrong_bytes"


def verify_data(dataset: str = "all", root: Path = ROOT, manifest: Path | None = None) -> dict[str, str]:
    entries = parse_manifest(manifest or (root / DEFAULT_MANIFEST))
    selected = {p: h for p, h in entries.items() if dataset in ("all", classify_path(p))}
    missing = [p for p in EXPECTED_PATHS[dataset] if p not in selected]
    if missing:
        raise ValueError(f"Manifest missing expected {dataset} path: {missing[0]}")
    return {rel_path: check_file(root, rel_path, digest) for rel_path, digest in selected.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", "locomo", "medmemorybench"), default="all")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        results = verify_data(args.dataset, args.root, args.manifest)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    failures = {p: s for p, s in results.items() if s != "ok"}
    for path, status in failures.items():
        print(f"FAIL [{status}] {path}", file=sys.stderr)
    if not failures:
        print(f"OK: verified {len(results)} files ({args.dataset})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
