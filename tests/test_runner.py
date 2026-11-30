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
    extract_strata_metrics,
    format_command_with_env,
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



    def test_build_command_strata_and_q36(self) -> None:
        cfg = BenchConfig(
            engines={
                "strata": "/opt/Strata/build/strata",
                "strata-q36": "/opt/Strata/build/strata-q36",
            }
        )
        p_strata = normalize_preset({
            "label": "125B Strata",
            "engine": "strata",
            "model": "/srv/nvme/strata-pack-iq4xs",
            "n_prompt": 8,
            "n_gen": 32,
            "extra_flags": "--expert-cache 960 --spec 2",
        })
        cmd_s = build_command(p_strata, cfg)
        self.assertEqual(cmd_s[:3], ["/opt/Strata/build/strata", "--pack", "/srv/nvme/strata-pack-iq4xs"])
        self.assertIn("--expert-cache", cmd_s)
        self.assertIn("--tokens", cmd_s)
        self.assertEqual(cmd_s[-2:], ["--max-new", "32"])

        p_q36 = normalize_preset({
            "label": "35B q36",
            "engine": "strata-q36",
            "model": "/models/qwen35.gguf",
            "n_prompt": 512,
            "n_gen": 128,
            "numa_mode": "numactl_node0",
        })
        cmd_q = build_command(p_q36, cfg)
        self.assertEqual(cmd_q[:4], ["numactl", "--cpunodebind=0", "--membind=0", "/opt/Strata/build/strata-q36"])
        self.assertIn("--bench-pp", cmd_q)
        self.assertIn("512", cmd_q)
        self.assertIn("--bench-tg", cmd_q)
        self.assertIn("128", cmd_q)

    def test_extract_strata_metrics(self) -> None:
        raw_strata = (
            "decode                   32 tokens in 3579.3 ms  ->  8.94 tok/s\n"
            "prefill                  8 tokens in 1721.8 ms  ->  4.65 tok/s  (time to first token 2851.1 ms)\n"
        )
        pp, tg, np, ng = extract_strata_metrics(raw_strata, "strata")
        self.assertEqual((pp, tg, np, ng), (4.65, 8.94, 8, 32))

        raw_q36 = (
            "bench 0: pp512 273.3 tok/s, tg128 28.5 tok/s\n"
            "bench 1: pp512 274.2 tok/s, tg128 28.9 tok/s\n"
        )
        pp2, tg2, np2, ng2 = extract_strata_metrics(raw_q36, "strata-q36")
        self.assertEqual((pp2, tg2, np2, ng2), (273.75, 28.7, 512, 128))

    def test_build_command_and_metrics_kindi(self) -> None:
        cfg = BenchConfig(engines={"kindi": "/srv/hub/tools/kindi/.venv/bin/python"})
        p_kindi = normalize_preset({
            "label": "125B Kindi CPU",
            "engine": "kindi",
            "model": "/srv/nvme/kindi-pack-iq3s",
            "n_prompt": 57,
            "n_gen": 200,
            "extra_flags": "--ctx 4096 --warmup 1",
        })
        cmd = build_command(p_kindi, cfg)
        self.assertEqual(
            cmd[:5],
            ["/srv/hub/tools/kindi/.venv/bin/python", "-m", "dsbench.kindi_runner", "--pack", "/srv/nvme/kindi-pack-iq3s"],
        )
        self.assertIn("--n-prompt", cmd)
        self.assertIn("57", cmd)
        self.assertIn("--n-gen", cmd)
        self.assertIn("200", cmd)
        self.assertIn("--ctx", cmd)

        raw_kindi = (
            "prefill 57 tokens in 863.40 ms -> 66.02 tok/s\n"
            "decode 200 tokens in 11037.50 ms -> 18.12 tok/s\n"
        )
        pp, tg, np, ng = extract_strata_metrics(raw_kindi, "kindi")
        self.assertEqual((pp, tg, np, ng), (66.02, 18.12, 57, 200))

    def test_normalize_preset_null_and_env(self) -> None:
        p = normalize_preset({
            "label": "Null Test",
            "engine": "kindi",
            "model": "/srv/nvme/kindi-pack-iq3s",
            "phase": None,
            "extra_flags": None,
            "env": {"KINDI_DEVICE": "cpu"},
        })
        self.assertNotIn("phase", p)
        self.assertEqual(p["extra_flags"], "")
        self.assertEqual(p["env"], {"KINDI_DEVICE": "cpu"})

    def test_format_command_with_env_and_duplicate_guard(self) -> None:
        formatted = format_command_with_env(["/usr/bin/python", "-m", "kindi"], {"KINDI_DEVICE": "cpu", "KINDI_FN_DRAFT_K": "3"})
        self.assertEqual(formatted, "KINDI_DEVICE=cpu KINDI_FN_DRAFT_K=3 /usr/bin/python -m kindi")

        with tempfile.TemporaryDirectory() as tmp:
            store = BenchmarkStore(Path(tmp))
            cfg = BenchConfig(engines={"kindi": "/srv/hub/tools/kindi/.venv/bin/python"})
            p1 = store.upsert_preset({
                "label": "125B",
                "phase": "A",
                "engine": "kindi",
                "model": "/srv/nvme/kindi-pack-iq3s",
                "env": {"KINDI_DEVICE": "cpu"},
            })
            p2 = store.upsert_preset({
                "label": "125B Other Label",
                "phase": "B",
                "engine": "kindi",
                "model": "/srv/nvme/kindi-pack-iq3s",
                "env": {"KINDI_DEVICE": "cpu"},
            })
            runner = BenchmarkRunner(store)
            with self.assertRaises(ValueError):
                runner.start_suite([p1["id"], p2["id"]], "Baseline", cfg)


if __name__ == "__main__":
    unittest.main()
