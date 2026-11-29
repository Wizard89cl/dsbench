"""Live system telemetry using dsmon with automatic Linux /proc + nvidia-smi fallback."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


_CPU_LOCK = threading.Lock()
_PREV_CPU_TIMES: tuple[int, int] | None = None


def _read_proc_cpu_pct() -> float | None:
    """Compute aggregate CPU usage % across two /proc/stat samples."""
    global _PREV_CPU_TIMES
    try:
        with _CPU_LOCK:
            with open("/proc/stat", "r", encoding="utf-8") as fh:
                first = fh.readline().split()
            if not first or first[0] != "cpu":
                return None
            vals = [int(v) for v in first[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            if _PREV_CPU_TIMES is None:
                _PREV_CPU_TIMES = (idle, total)
                time.sleep(0.05)
                with open("/proc/stat", "r", encoding="utf-8") as fh:
                    second = fh.readline().split()
                vals2 = [int(v) for v in second[1:]]
                idle2 = vals2[3] + (vals2[4] if len(vals2) > 4 else 0)
                total2 = sum(vals2)
                d_idle = idle2 - idle
                d_total = total2 - total
                _PREV_CPU_TIMES = (idle2, total2)
            else:
                prev_idle, prev_total = _PREV_CPU_TIMES
                d_idle = idle - prev_idle
                d_total = total - prev_total
                _PREV_CPU_TIMES = (idle, total)
            if d_total <= 0:
                return 0.0
            return round(100.0 * (1.0 - d_idle / d_total), 1)
    except Exception:
        return None


def _read_proc_mem() -> tuple[float | None, float | None, float | None]:
    """Return (used_gb, total_gb, pct) from /proc/meminfo."""
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
        total_kb = info.get("MemTotal", 0)
        avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
        if total_kb <= 0:
            return None, None, None
        used_kb = max(0, total_kb - avail_kb)
        total_gb = round(total_kb / (1024 * 1024), 1)
        used_gb = round(used_kb / (1024 * 1024), 1)
        pct = round(100.0 * used_kb / total_kb, 1)
        return used_gb, total_gb, pct
    except Exception:
        return None, None, None


def _read_amd_gpu_sysfs(drm_root: Path = Path("/sys/class/drm")) -> dict[str, Any]:
    """Query first AMD GPU via Linux amdgpu sysfs (works without rocm-smi)."""
    if not drm_root.is_dir():
        return {}

    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        vendor_file = dev / "vendor"
        if not vendor_file.is_file():
            continue
        try:
            if vendor_file.read_text(encoding="utf-8").strip().lower() != "0x1002":
                continue
        except OSError:
            continue

        def _read_num(path: Path, scale: float = 1.0) -> float | None:
            if not path.is_file():
                return None
            try:
                return round(float(path.read_text(encoding="utf-8").strip()) / scale, 1)
            except (OSError, ValueError):
                return None

        temp_c = None
        power_w = None
        hwmon_dir = dev / "hwmon"
        if hwmon_dir.is_dir():
            for hm in sorted(hwmon_dir.glob("hwmon*")):
                if temp_c is None:
                    temp_c = _read_num(hm / "temp1_input", 1000.0)
                if power_w is None:
                    power_w = _read_num(hm / "power1_average", 1_000_000.0)

        return {
            "gpu_util_pct": _read_num(dev / "gpu_busy_percent"),
            "vram_used_mb": _read_num(dev / "mem_info_vram_used", 1024 * 1024),
            "vram_total_mb": _read_num(dev / "mem_info_vram_total", 1024 * 1024),
            "gpu_temp_c": temp_c,
            "gpu_power_w": power_w,
        }
    return {}


def _read_gpu_fallback() -> dict[str, Any]:
    """Query first NVIDIA GPU via nvidia-smi, or fall back to AMD sysfs."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]

                def _f(idx: int) -> float | None:
                    if idx >= len(parts):
                        return None
                    val = parts[idx]
                    if not val or val in ("[N/A]", "N/A", "[Not Supported]"):
                        return None
                    try:
                        return round(float(val), 1)
                    except ValueError:
                        return None

                return {
                    "gpu_util_pct": _f(0),
                    "vram_used_mb": _f(1),
                    "vram_total_mb": _f(2),
                    "gpu_temp_c": _f(3),
                    "gpu_power_w": _f(4),
                }
        except Exception:
            pass

    return _read_amd_gpu_sysfs()


def _read_cpu_temps_fallback() -> tuple[float | None, float | None]:
    """Read package temperatures via lm-sensors (sensors -j)."""
    if shutil.which("sensors"):
        try:
            out = subprocess.check_output(["sensors", "-j"], text=True, timeout=2)
            data = json.loads(out)
            pkgs: list[float] = []
            for chip, readings in sorted(data.items()):
                if not isinstance(readings, dict):
                    continue
                if "coretemp" not in chip.lower() and "k10temp" not in chip.lower() and "zenpower" not in chip.lower():
                    continue
                chip_temp: float | None = None
                for label, fields in sorted(readings.items()):
                    if not isinstance(fields, dict):
                        continue
                    if "package" in label.lower() or "tctl" in label.lower() or "tdie" in label.lower():
                        for k, v in fields.items():
                            if k.endswith("_input") and isinstance(v, (int, float)):
                                chip_temp = round(float(v), 1)
                                break
                    if chip_temp is not None:
                        break
                if chip_temp is not None:
                    pkgs.append(chip_temp)
            if pkgs:
                return pkgs[0], (pkgs[1] if len(pkgs) > 1 else None)
        except Exception:
            pass
    return None, None


def get_telemetry_snapshot() -> dict[str, Any]:
    """Return telemetry snapshot from dsmon if installed, else native Linux fallback."""
    if shutil.which("dsmon"):
        try:
            out = subprocess.check_output(
                ["dsmon", "--snapshot", "--json"],
                text=True,
                timeout=3,
                stderr=subprocess.DEVNULL,
            )
            data = json.loads(out)
            if isinstance(data, dict):
                data.setdefault("source", "dsmon")
                return data
        except Exception:
            pass

    cpu_pct = _read_proc_cpu_pct()
    ram_used_gb, ram_total_gb, ram_pct = _read_proc_mem()
    gpu = _read_gpu_fallback()
    temp0, temp1 = _read_cpu_temps_fallback()

    snap: dict[str, Any] = {
        "source": "fallback",
        "cpu_pct": cpu_pct,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "ram_pct": ram_pct,
        "temp_c": temp0,
        "temp_cpu1_c": temp1,
    }
    snap.update(gpu)
    return snap
