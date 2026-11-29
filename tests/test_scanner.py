"""Tests for GGUF model directory scanning and multi-part shard grouping."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dsbench.scanner import scan_models


class ScannerTests(unittest.TestCase):
    def test_groups_split_shards_and_single_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "small-q4.gguf").write_bytes(b"a" * 1024)
            (root / "mmproj-vision-f16.gguf").write_bytes(b"v" * 512)
            (root / "model-mmproj.gguf").write_bytes(b"v" * 512)

            shard_dir = root / "big-model"
            shard_dir.mkdir()
            (shard_dir / "BigModel-00001-of-00003.gguf").write_bytes(b"b" * 2048)
            (shard_dir / "BigModel-00002-of-00003.gguf").write_bytes(b"b" * 2048)
            (shard_dir / "BigModel-00003-of-00003.gguf").write_bytes(b"b" * 1024)

            # Duplicate directory should be deduplicated
            models = scan_models([str(root), str(root)])
            self.assertEqual(len(models), 2)

            by_name = {m["name"]: m for m in models}
            self.assertIn("BigModel", by_name)
            self.assertEqual(by_name["BigModel"]["shards"], 3)
            self.assertEqual(by_name["BigModel"]["shards_found"], 3)
            self.assertTrue(by_name["BigModel"]["complete"])
            self.assertTrue(by_name["BigModel"]["path"].endswith("BigModel-00001-of-00003.gguf"))
            self.assertEqual(by_name["BigModel"]["size_bytes"], 5120)

            self.assertIn("small-q4", by_name)
            self.assertEqual(by_name["small-q4"]["shards"], 1)
            self.assertEqual(by_name["small-q4"]["size_bytes"], 1024)


if __name__ == "__main__":
    unittest.main()
