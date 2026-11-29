"""Tests for preset validation, command building, JSON extraction, and exports."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dsbench.config import BenchConfig
from dsbench.runner import (
    BenchmarkRunner,
    BenchmarkStore,
    build_command,
    export_csv,
    export_markdown,
    extract_json_array,
    normalize_preset,
)


class RunnerTests(unittest.TestCase):
    def test_build_command_numactl_and_llama_numa(self) -> None:
        cfg = BenchConfig(
            engines={
                "llama-bench": "/usr/bin/llama-bench",
                "ik-bench": "/opt/ik/llama-bench",
            }
        )
        p1 = normalize_preset({
            "label": "30B NUMA0",
            "engine": "ik-bench",
            "model": "/models/30b.gguf",
            "ngl": 99,
            "threads": 16,
            "numa_mode": "numactl_node0",
            "extra_flags": "-cmoe -rtr 1 -fmoe 1",
        })
        cmd1 = build_command(p1, cfg)
        self.assertEqual(cmd1[:3], ["numactl", "--cpunodebind=0", "--membind=0"])
        self.assertEqual(cmd1[3], "/opt/ik/llama-bench")
        self.assertIn("-cmoe", cmd1)
        self.assertEqual(cmd1[-2:], ["-o", "json"])

        p2 = normalize_preset({
            "label": "125B Distribute",
            "engine": "llama-bench",
            "model": "/models/125b.gguf",
            "ngl": 0,
            "threads": 32,
            "numa_mode": "llama_distribute",
        })
        cmd2 = build_command(p2, cfg)
        self.assertIn("--numa", cmd2)
        self.assertIn("distribute", cmd2)

    def test_build_command_omits_none_flags(self) -> None:
        cfg = BenchConfig(engines={"llama-bench": "/usr/bin/llama-bench"})
        p = normalize_preset({
            "label": "Engine Defaults",
            "engine": "llama-bench",
            "model": "/models/9b.gguf",
        })
        cmd = build_command(p, cfg)
        self.assertEqual(cmd, ["/usr/bin/llama-bench", "-m", "/models/9b.gguf", "-o", "json"])

    def test_extract_json_array_ignores_ggml_logs(self) -> None:
        raw = (
            "ggml_cuda_init: found 1 CUDA devices\n"
            "build: 1234 (abcd)\n"
            '[{"n_prompt": 512, "n_gen": 0, "avg_ts": 120.5},'
            ' {"n_prompt": 0, "n_gen": 128, "avg_ts": 21.34}]\n'
        )
        rows = extract_json_array(raw)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["avg_ts"], 120.5)
        self.assertEqual(rows[1]["avg_ts"], 21.34)

    def test_store_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = BenchmarkStore(Path(tmp))
            preset = store.upsert_preset({
                "label": "Test 9B",
                "engine": "llama-bench",
                "model": "/models/9b.gguf",
            })
            self.assertEqual(len(store.load_presets()), 1)
            self.assertTrue(store.delete_preset(preset["id"]))
            self.assertEqual(len(store.load_presets()), 0)

            sample = [{
                "id": "r1",
                "preset_id": "p1",
                "label": "Test 9B",
                "phase": "Baseline",
                "engine": "llama-bench",
                "model_file": "9b.gguf",
                "n_prompt": 512,
                "n_gen": 128,
                "pp_ts": 60.4,
                "tg_ts": 19.7,
                "peak_temp_cpu0": 55.0,
                "peak_temp_gpu": 60.0,
                "timestamp": "2026-11-28 20:00:00",
            }]
            md = export_markdown(sample)
            self.assertIn("| Test 9B | Baseline |", md)
            csv_out = export_csv(sample)
            self.assertIn("Test 9B,Baseline,llama-bench,9b.gguf", csv_out)

    def test_steady_median_uses_last_third(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = BenchmarkRunner(BenchmarkStore(Path(tmp)))
            # 9 samples -> last third is last 3 samples [60, 62, 64] -> median 62.0
            for idx, temp in enumerate([40, 42, 44, 46, 48, 50, 60, 62, 64]):
                runner._update_peaks({"temp_c": temp}, ts=float(idx))
            self.assertEqual(runner._steady_median("cpu0"), 62.0)

    def test_steady_median_filters_before_first_stdout_ts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = BenchmarkRunner(BenchmarkStore(Path(tmp)))
            runner._steady_start_ts = 50.0
            # Model load samples (t=10..40) must be discarded; only t>=50 kept
            for ts, temp in [(10.0, 38), (20.0, 40), (40.0, 42), (50.0, 60), (52.0, 62), (54.0, 64)]:
                runner._update_peaks({"temp_c": temp}, ts=ts)
            self.assertEqual(runner._steady_median("cpu0"), 62.0)


if __name__ == "__main__":
    unittest.main()
