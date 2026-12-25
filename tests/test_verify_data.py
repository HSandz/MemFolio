"""Focused offline unit tests for scripts/verify_data.py using synthetic files."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import verify_data

LFS_POINTER = (
    b"version https://git-lfs.github.com/spec/v1\n"
    b"oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\n"
    b"size 12345\n"
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_workspace(root: Path) -> None:
    lines: list[str] = []
    for rel_path in verify_data.EXPECTED_PATHS["all"]:
        payload = json.dumps({"path": rel_path}).encode("utf-8")
        target = root.joinpath(*rel_path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        lines.append(f"{_sha256(payload)}  {rel_path}")
    manifest = root / "configs" / "data.sha256"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


class VerifyDataTests(unittest.TestCase):
    def test_expected_paths_and_default_all_verification(self) -> None:
        self.assertEqual(len(verify_data.EXPECTED_PATHS["all"]), 41)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_workspace(root)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = verify_data.main(["--root", str(root)])
            self.assertEqual(code, 0)
            self.assertIn("verified 41 files (all)", out.getvalue())
            self.assertEqual(err.getvalue(), "")

    def test_dataset_filter_isolates_locomo_and_medmemorybench(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_workspace(root)
            (root / "data/locomo/data/locomo10.json").unlink()
            med = verify_data.verify_data("medmemorybench", root=root)
            self.assertEqual(len(med), 40)
            self.assertTrue(all(status == "ok" for status in med.values()))
            self.assertEqual(
                verify_data.verify_data("locomo", root=root),
                {"data/locomo/data/locomo10.json": "missing"},
            )

    def test_detects_missing_unhydrated_pointer_and_wrong_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_workspace(root)
            missing_p = "data/medmemorybench_en_1939/persona_2/eval/generated_dialogues.json"
            pointer_p = "data/medmemorybench_en_1939/persona_9/eval/generated_queries.json"
            wrong_p = "data/locomo/data/locomo10.json"
            root.joinpath(*missing_p.split("/")).unlink()
            # Even if manifest hash matched the pointer bytes, LFS header must fail as pointer.
            root.joinpath(*pointer_p.split("/")).write_bytes(LFS_POINTER)
            manifest = root / "configs" / "data.sha256"
            manifest.write_text(
                "\n".join(
                    f"{_sha256(LFS_POINTER)}  {pointer_p}" if line.endswith(pointer_p) else line
                    for line in manifest.read_text(encoding="utf-8").splitlines()
                )
                + "\n",
                encoding="utf-8",
            )
            root.joinpath(*wrong_p.split("/")).write_bytes(b'{"corrupt": true}')

            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = verify_data.main(["--root", str(root)])
            self.assertEqual(code, 1)
            self.assertIn(f"FAIL [missing] {missing_p}", err.getvalue())
            self.assertIn(f"FAIL [unhydrated_pointer] {pointer_p}", err.getvalue())
            self.assertIn(f"FAIL [wrong_bytes] {wrong_p}", err.getvalue())

    def test_portable_relative_paths_extra_entries_and_invalid_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            locomo = root / "data/locomo/data/locomo10.json"
            extra = root / "data/locomo/data/extra.json"
            locomo.parent.mkdir(parents=True, exist_ok=True)
            locomo.write_bytes(b"[]")
            extra.write_bytes(b"{}")
            digest_a = _sha256(b"[]").upper()
            digest_b = _sha256(b"{}")

            manifest = root / "configs" / "portable.sha256"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(
                f"{digest_a} *./data\\locomo\\data\\locomo10.json\r\n"
                f"{digest_b}  data/locomo/data/extra.json\r\n",
                encoding="utf-8",
            )
            results = verify_data.verify_data("locomo", root=root, manifest=manifest)
            self.assertEqual(
                results,
                {
                    "data/locomo/data/locomo10.json": "ok",
                    "data/locomo/data/extra.json": "ok",
                },
            )

            for bad in ("/abs/path.json", "../escape.json", "C:\\data\\locomo\\x.json"):
                bad_manifest = root / "configs" / "bad.sha256"
                bad_manifest.write_text(f"{digest_a.lower()}  {bad}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    verify_data.parse_manifest(bad_manifest)


if __name__ == "__main__":
    unittest.main()
