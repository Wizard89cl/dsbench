"""Tests for telemetry snapshot with dsmon and Linux fallback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dsbench.hardware import _detect_amd_gpus
from dsbench.telemetry import _read_amd_gpu_sysfs, get_telemetry_snapshot


class TelemetryTests(unittest.TestCase):
    def test_uses_dsmon_when_available(self) -> None:
        fake_json = '{"cpu_pct": 12.5, "ram_used_gb": 10.0, "ram_total_gb": 128.0}'
        with patch("shutil.which", return_value="/usr/local/bin/dsmon"), patch(
            "subprocess.check_output", return_value=fake_json
        ):
            snap = get_telemetry_snapshot()
        self.assertEqual(snap["source"], "dsmon")
        self.assertEqual(snap["cpu_pct"], 12.5)

    def test_falls_back_when_dsmon_missing(self) -> None:
        with patch("shutil.which", return_value=None):
            snap = get_telemetry_snapshot()
        self.assertEqual(snap["source"], "fallback")
        self.assertIn("ram_total_gb", snap)

    def test_reads_amd_gpu_from_sysfs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp)
            dev = drm / "card0" / "device"
            hm = dev / "hwmon" / "hwmon0"
            hm.mkdir(parents=True)
            (dev / "vendor").write_text("0x1002\n", encoding="utf-8")
            (dev / "gpu_busy_percent").write_text("42\n", encoding="utf-8")
            (dev / "mem_info_vram_used").write_text(str(2048 * 1024 * 1024), encoding="utf-8")
            (dev / "mem_info_vram_total").write_text(str(16384 * 1024 * 1024), encoding="utf-8")
            (hm / "temp1_input").write_text("58000\n", encoding="utf-8")
            (hm / "power1_average").write_text("125000000\n", encoding="utf-8")

            gpus = _detect_amd_gpus(drm_root=drm)
            self.assertEqual(len(gpus), 1)
            self.assertEqual(gpus[0]["vendor"], "amd")
            self.assertEqual(gpus[0]["vram_mb"], 16384)

            snap = _read_amd_gpu_sysfs(drm_root=drm)
            self.assertEqual(snap["gpu_util_pct"], 42.0)
            self.assertEqual(snap["vram_used_mb"], 2048.0)
            self.assertEqual(snap["vram_total_mb"], 16384.0)
            self.assertEqual(snap["gpu_temp_c"], 58.0)
            self.assertEqual(snap["gpu_power_w"], 125.0)


if __name__ == "__main__":
    unittest.main()
