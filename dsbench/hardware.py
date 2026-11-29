"""Hardware and NUMA topology detection (Linux /proc, lscpu, nvidia-smi)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


_HW_CACHE: dict[str, Any] | None = None


def detect_hardware(force_refresh: bool = False) -> dict[str, Any]:
    """Inspect CPU sockets, cores, NUMA nodes, RAM, and NVIDIA GPUs."""
    global _HW_CACHE
    if _HW_CACHE is not None and not force_refresh:
        return _HW_CACHE

    cpu_model = "Unknown CPU"
    sockets = 1
    cores_per_socket = 1
    threads = os.cpu_count() or 1
    numa_nodes = 1

    try:
        env = {**os.environ, "LC_ALL": "C"}
        out = subprocess.check_output(["lscpu"], text=True, timeout=5, env=env)
        for line in out.splitlines():
            low = line.lower()
            try:
                if "model name" in low:
                    cpu_model = line.split(":", 1)[1].strip()
                elif "socket(s)" in low:
                    sockets = max(1, int(line.split(":", 1)[1].strip()))
                elif "core(s) per socket" in low:
                    cores_per_socket = max(1, int(line.split(":", 1)[1].strip()))
                elif line.startswith("CPU(s):"):
                    threads = max(1, int(line.split(":", 1)[1].strip()))
                elif "numa node(s)" in low:
                    numa_nodes = max(1, int(line.split(":", 1)[1].strip()))
            except ValueError:
                continue
    except Exception:
        pass

    ram_total_gb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_total_gb = round(kb / (1024 * 1024), 1)
                    break
    except Exception:
        pass

    gpus: list[dict[str, Any]] = []
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            for idx, line in enumerate(out.splitlines()):
                parts = [p.strip() for p in line.split(",")]
                if parts and parts[0]:
                    vram_mb = int(float(parts[1])) if len(parts) > 1 and parts[1].replace(".", "").isdigit() else 0
                    gpus.append({"index": idx, "vendor": "nvidia", "name": parts[0], "vram_mb": vram_mb})
        except Exception:
            pass

    gpus.extend(_detect_amd_gpus(start_index=len(gpus)))

    gpu_name = ", ".join(g["name"] for g in gpus) if gpus else "No GPU"
    phys_cores = sockets * cores_per_socket

    _HW_CACHE = {
        "cpu_model": cpu_model,
        "sockets": sockets,
        "cores_per_socket": cores_per_socket,
        "phys_cores": phys_cores,
        "threads": threads,
        "numa_nodes": numa_nodes,
        "ram_total_gb": ram_total_gb,
        "gpu_name": gpu_name,
        "gpus": gpus,
        "has_numactl": shutil.which("numactl") is not None,
        "has_dsmon": shutil.which("dsmon") is not None,
    }
    return _HW_CACHE


def _detect_amd_gpus(start_index: int = 0, drm_root: Path = Path("/sys/class/drm")) -> list[dict[str, Any]]:
    """Detect AMD GPUs via Linux DRM sysfs (works for ROCm and Vulkan setups)."""
    found: list[dict[str, Any]] = []
    if not drm_root.is_dir():
        return found

    has_lspci = shutil.which("lspci") is not None
    idx = start_index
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

        vram_mb = 0
        vram_file = dev / "mem_info_vram_total"
        if vram_file.is_file():
            try:
                vram_mb = int(int(vram_file.read_text(encoding="utf-8").strip()) / (1024 * 1024))
            except (OSError, ValueError):
                pass

        name = "AMD Radeon GPU"
        uevent = dev / "uevent"
        if has_lspci and uevent.is_file():
            try:
                for line in uevent.read_text(encoding="utf-8").splitlines():
                    if line.startswith("PCI_SLOT_NAME="):
                        slot = line.split("=", 1)[1].strip()
                        out = subprocess.check_output(["lspci", "-s", slot], text=True, timeout=2).strip()
                        if ":" in out:
                            desc = out.split(": ", 1)[1].strip()
                            name = desc.split(" (rev ")[0].strip()
                        break
            except Exception:
                pass

        found.append({"index": idx, "vendor": "amd", "name": name, "vram_mb": vram_mb})
        idx += 1

    return found
