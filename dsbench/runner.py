"""Benchmark preset store, command builder, async runner, and exporters."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import BenchConfig
from .hardware import detect_hardware
from .telemetry import get_telemetry_snapshot


VALID_ENGINES = {"llama-bench", "ik-bench"}

VALID_NUMA_MODES = {
    "none",
    "numactl_node0",
    "numactl_node1",
    "llama_isolate",
    "llama_distribute",
}


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_").lower()
    return cleaned[:48] or f"preset_{uuid.uuid4().hex[:8]}"


class BenchmarkStore:
    """Thread-safe JSON persistence for presets and benchmark results."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.presets_file = self.data_dir / "presets.json"
        self.results_file = self.data_dir / "results.json"
        self._lock = threading.Lock()

    def _read_unlocked(self, path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_unlocked(self, path: Path, items: list[dict[str, Any]]) -> None:
        path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    def load_presets(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_unlocked(self.presets_file)

    def save_presets(self, presets: list[dict[str, Any]]) -> None:
        with self._lock:
            self._write_unlocked(self.presets_file, presets)

    def upsert_preset(self, raw: dict[str, Any]) -> dict[str, Any]:
        preset = normalize_preset(raw)
        with self._lock:
            presets = self._read_unlocked(self.presets_file)
            idx = next((i for i, p in enumerate(presets) if p["id"] == preset["id"]), None)
            if idx is not None:
                presets[idx] = preset
            else:
                presets.append(preset)
            self._write_unlocked(self.presets_file, presets)
        return preset

    def delete_preset(self, preset_id: str) -> bool:
        with self._lock:
            presets = self._read_unlocked(self.presets_file)
            filtered = [p for p in presets if p.get("id") != preset_id]
            if len(filtered) == len(presets):
                return False
            self._write_unlocked(self.presets_file, filtered)
            return True

    def load_results(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_unlocked(self.results_file)

    def save_results(self, results: list[dict[str, Any]]) -> None:
        with self._lock:
            self._write_unlocked(self.results_file, results)

    def append_result(self, entry: dict[str, Any]) -> None:
        with self._lock:
            items = self._read_unlocked(self.results_file)
            items.append(entry)
            self._write_unlocked(self.results_file, items)

    def delete_result(self, result_id: str) -> bool:
        with self._lock:
            results = self._read_unlocked(self.results_file)
            filtered = [r for r in results if r.get("id") != result_id]
            if len(filtered) == len(results):
                return False
            self._write_unlocked(self.results_file, filtered)
            return True


def normalize_preset(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a preset payload."""
    label = str(raw.get("label", "")).strip()
    if not label:
        raise ValueError("Preset label is required")
    model = str(raw.get("model", "")).strip()
    if not model:
        raise ValueError("Model path is required")
    if Path(model).suffix.lower() != ".gguf":
        raise ValueError("Model must be a .gguf file")

    engine = str(raw.get("engine", "llama-bench")).strip() or "llama-bench"
    if engine not in VALID_ENGINES:
        raise ValueError(f"Unsupported engine: {engine}")
    numa_mode = str(raw.get("numa_mode", "none")).strip() or "none"
    if numa_mode not in VALID_NUMA_MODES:
        raise ValueError(f"Invalid numa_mode: {numa_mode}")

    preset_id = str(raw.get("id", "")).strip() or f"{_slugify(label)}_{uuid.uuid4().hex[:6]}"

    def _opt_int(key: str, min_val: int) -> int | None:
        val = raw.get(key)
        if val is None or val == "":
            return None
        try:
            return max(min_val, int(val))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid integer for {key}") from exc

    ngl = _opt_int("ngl", 0)
    threads = _opt_int("threads", 1)
    n_prompt = _opt_int("n_prompt", 0)
    n_gen = _opt_int("n_gen", 0)
    reps = _opt_int("reps", 1)
    extra_flags = str(raw.get("extra_flags", "")).strip()

    # Validate extra_flags tokenization early
    if extra_flags:
        shlex.split(extra_flags)

    return {
        "id": preset_id,
        "label": label,
        "engine": engine,
        "model": model,
        "ngl": ngl,
        "threads": threads,
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "reps": reps,
        "numa_mode": numa_mode,
        "extra_flags": extra_flags,
    }


def build_command(preset: dict[str, Any], cfg: BenchConfig) -> list[str]:
    """Build a safe argv list for llama-bench or ik_llama.cpp."""
    engine_key = preset["engine"]
    if engine_key not in VALID_ENGINES:
        raise ValueError(f"Unsupported engine: {engine_key}")
    engine_bin = cfg.engines.get(engine_key)
    if not engine_bin and engine_key == "llama-bench":
        engine_bin = shutil.which("llama-bench") or ""
    if not engine_bin:
        raise ValueError(f"Engine '{engine_key}' is not configured or found in PATH")

    cmd: list[str] = []
    numa_mode = preset.get("numa_mode", "none")
    if numa_mode == "numactl_node0":
        cmd.extend(["numactl", "--cpunodebind=0", "--membind=0"])
    elif numa_mode == "numactl_node1":
        cmd.extend(["numactl", "--cpunodebind=1", "--membind=1"])

    cmd.extend([engine_bin, "-m", str(preset["model"])])

    if preset.get("ngl") is not None:
        cmd.extend(["-ngl", str(preset["ngl"])])
    if preset.get("threads") is not None:
        cmd.extend(["-t", str(preset["threads"])])

    if numa_mode == "llama_isolate":
        cmd.extend(["--numa", "isolate"])
    elif numa_mode == "llama_distribute":
        cmd.extend(["--numa", "distribute"])

    extra = str(preset.get("extra_flags", "")).strip()
    if extra:
        cmd.extend(shlex.split(extra))

    if preset.get("n_prompt") is not None:
        cmd.extend(["-p", str(preset["n_prompt"])])
    if preset.get("n_gen") is not None:
        cmd.extend(["-n", str(preset["n_gen"])])
    if preset.get("reps") is not None:
        cmd.extend(["-r", str(preset["reps"])])

    cmd.extend(["-o", "json"])
    return cmd


def extract_json_array(raw: str) -> list[dict[str, Any]]:
    """Extract JSON array from llama-bench stdout, ignoring diagnostic log lines."""
    decoder = json.JSONDecoder()
    idx = len(raw)
    while idx > 0:
        pos = raw.rfind("[", 0, idx)
        if pos == -1:
            break
        try:
            parsed, _ = decoder.raw_decode(raw, pos)
            if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
                return parsed
        except json.JSONDecodeError:
            pass
        idx = pos
    return []


def export_markdown(results: list[dict[str, Any]]) -> str:
    """Render benchmark results as a GitHub-flavored Markdown table."""
    lines = [
        "| Preset | Phase | Engine | Model | PP (tok/s) | TG (tok/s) | Peak CPU0 | Peak GPU | Timestamp |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in results:
        pp = f"{r['pp_ts']:.2f}" if isinstance(r.get("pp_ts"), (int, float)) else "-"
        tg = f"{r['tg_ts']:.2f}" if isinstance(r.get("tg_ts"), (int, float)) else "-"
        c0 = f"{r['peak_temp_cpu0']:.1f}C" if isinstance(r.get("peak_temp_cpu0"), (int, float)) else "-"
        g0 = f"{r['peak_temp_gpu']:.1f}C" if isinstance(r.get("peak_temp_gpu"), (int, float)) else "-"
        lines.append(
            f"| {r.get('label', '')} | {r.get('phase', '')} | {r.get('engine', '')} | "
            f"{r.get('model_file', '')} | {pp} | {tg} | {c0} | {g0} | {r.get('timestamp', '')} |"
        )
    return "\n".join(lines) + "\n"


def export_csv(results: list[dict[str, Any]]) -> str:
    """Render benchmark results as CSV."""
    buf = io.StringIO()
    fields = [
        "id",
        "preset_id",
        "label",
        "phase",
        "engine",
        "model_file",
        "n_prompt",
        "n_gen",
        "pp_ts",
        "tg_ts",
        "peak_temp_cpu0",
        "peak_temp_cpu1",
        "peak_temp_gpu",
        "cpu_model",
        "gpu_name",
        "timestamp",
        "cmd",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in results:
        writer.writerow(row)
    return buf.getvalue()


class BenchmarkRunner:
    """Asynchronous suite runner with live telemetry peak tracking."""

    def __init__(self, store: BenchmarkStore) -> None:
        self.store = store
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._temp_samples: dict[str, list[float]] = {"cpu0": [], "cpu1": [], "gpu": []}
        self._state: dict[str, Any] = {
            "status": "idle",
            "current_test": None,
            "current_index": 0,
            "total_tests": 0,
            "started_at": None,
            "peak_temp_cpu0": None,
            "peak_temp_cpu1": None,
            "peak_temp_gpu": None,
            "logs": [],
            "last_error": None,
        }

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "logs": list(self._state["logs"]),
            }

    def append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._state["logs"].append(f"[{ts}] {msg}")
            if len(self._state["logs"]) > 200:
                self._state["logs"] = self._state["logs"][-200:]

    def _update_peaks(self, snap: dict[str, Any], ts: float | None = None) -> None:
        now = ts if ts is not None else time.monotonic()
        with self._lock:
            for snap_key, state_key, sample_key in [
                ("temp_c", "peak_temp_cpu0", "cpu0"),
                ("temp_cpu1_c", "peak_temp_cpu1", "cpu1"),
                ("gpu_temp_c", "peak_temp_gpu", "gpu"),
            ]:
                val = snap.get(snap_key)
                if isinstance(val, (int, float)):
                    fval = round(float(val), 1)
                    self._temp_samples[sample_key].append((now, fval))
                    cur = self._state[state_key]
                    if cur is None or fval > cur:
                        self._state[state_key] = fval

    def _steady_median(self, sample_key: str) -> float | None:
        with self._lock:
            vals = self._temp_samples[sample_key]
            if not vals:
                return None
            anchor = getattr(self, "_steady_start_ts", None)
            if anchor is not None:
                after = [v for ts, v in vals if ts >= anchor]
                if after:
                    return round(float(statistics.median(after)), 1)
            tail = [v for _, v in vals[-max(1, len(vals) // 3):]]
            return round(float(statistics.median(tail)), 1)

    def start_suite(self, preset_ids: list[str], phase: str, cfg: BenchConfig, cooldown_sec: int = 0) -> bool:
        presets_by_id = {p["id"]: p for p in self.store.load_presets()}
        selected = [presets_by_id[pid] for pid in preset_ids if pid in presets_by_id]
        if not selected:
            raise ValueError("No valid presets selected")

        with self._lock:
            if self._state["status"] == "running":
                return False
            self._state["status"] = "running"
            self._state["total_tests"] = len(selected)
            self._state["current_index"] = 0
            self._state["current_test"] = None
            self._state["started_at"] = datetime.now().isoformat(timespec="seconds")
            self._state["last_error"] = None
            self._state["logs"] = []

        thread = threading.Thread(
            target=self._run_worker,
            args=(selected, phase.strip() or "Baseline", cfg, max(0, int(cooldown_sec))),
            daemon=True,
        )
        thread.start()
        return True

    def stop_suite(self) -> bool:
        with self._lock:
            if self._state["status"] != "running":
                return False
            self._state["status"] = "stopping"
            proc = self._proc
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                proc.terminate()
        self.append_log("Stop requested by user.")
        return True

    def _run_worker(self, selected: list[dict[str, Any]], phase: str, cfg: BenchConfig, cooldown_sec: int = 0) -> None:
        hw = detect_hardware()
        self.append_log(f"Starting suite ({len(selected)} tests) on {hw['cpu_model']} [{phase}]")

        try:
            for idx, preset in enumerate(selected, start=1):
                with self._lock:
                    if self._state["status"] != "running":
                        break
                    self._state["current_index"] = idx
                    self._state["current_test"] = preset["label"]
                    self._state["peak_temp_cpu0"] = None
                    self._state["peak_temp_cpu1"] = None
                    self._state["peak_temp_gpu"] = None
                    self._temp_samples = {"cpu0": [], "cpu1": [], "gpu": []}
                    self._steady_start_ts = None

                model_path = Path(preset["model"])
                if not model_path.is_file():
                    msg = f"Model file not found: {model_path}"
                    self.append_log(msg)
                    with self._lock:
                        self._state["last_error"] = msg
                    continue

                try:
                    cmd = build_command(preset, cfg)
                except Exception as exc:
                    msg = f"Config error for '{preset['label']}': {exc}"
                    self.append_log(msg)
                    with self._lock:
                        self._state["last_error"] = msg
                    continue

                self.append_log(f"[{idx}/{len(selected)}] Running: {preset['label']}")
                self.append_log("CMD: " + " ".join(cmd))

                try:
                    stdout_lines: list[str] = []
                    stderr_lines: list[str] = []

                    def _drain(pipe: Any, sink: list[str], stream_to_log: bool, mark_steady: bool) -> None:
                        try:
                            for line in iter(pipe.readline, ""):
                                sink.append(line)
                                stripped = line.rstrip()
                                # Only anchor once llama-bench emits a real measurement.
                                # The first stdout lines are the JSON array opening ("[" / "{")
                                # printed long before any test runs, so anchoring there would
                                # include model-load time in the "steady state" median.
                                if mark_steady and self._steady_start_ts is None and '"avg_ts"' in stripped:
                                    with self._lock:
                                        if self._steady_start_ts is None:
                                            self._steady_start_ts = time.monotonic()
                                if stream_to_log and stripped:
                                    self.append_log(stripped[:220])
                        finally:
                            pipe.close()

                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        bufsize=1,
                        start_new_session=True,
                    )
                    test_start = time.monotonic()
                    last_beat = 0
                    with self._lock:
                        self._proc = proc
                        self._state["elapsed_sec"] = 0

                    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_lines, False, True), daemon=True)
                    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_lines, True, False), daemon=True)
                    t_out.start()
                    t_err.start()

                    while proc.poll() is None:
                        snap = get_telemetry_snapshot()
                        self._update_peaks(snap)
                        elapsed = int(time.monotonic() - test_start)
                        with self._lock:
                            self._state["elapsed_sec"] = elapsed
                        if elapsed > 0 and elapsed % 5 == 0 and elapsed != last_beat:
                            last_beat = elapsed
                            c0 = snap.get("temp_c")
                            g0 = snap.get("gpu_temp_c")
                            self.append_log(f"... measuring ({elapsed}s) | CPU0: {c0}C GPU: {g0}C")
                        time.sleep(1.0)

                    t_out.join(timeout=3)
                    t_err.join(timeout=3)
                    self._update_peaks(get_telemetry_snapshot())

                    stdout = "".join(stdout_lines)
                    stderr = "".join(stderr_lines)

                    with self._lock:
                        stopping = self._state["status"] == "stopping"

                    if stopping:
                        self.append_log("Benchmark stopped by user.")
                        break

                    if proc.returncode != 0:
                        tail = (stderr or stdout or "").strip().splitlines()[-3:]
                        msg = f"Failed rc={proc.returncode}: {' | '.join(tail)}"
                        self.append_log(msg)
                        with self._lock:
                            self._state["last_error"] = msg
                        continue

                    rows = extract_json_array(stdout)
                    pp_row = next((r for r in rows if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0), None)
                    tg_row = next((r for r in rows if r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0), None)

                    pp_ts = round(float(pp_row.get("avg_ts", 0.0)), 2) if pp_row else None
                    tg_ts = round(float(tg_row.get("avg_ts", 0.0)), 2) if tg_row else None

                    with self._lock:
                        p0 = self._state["peak_temp_cpu0"]
                        p1 = self._state["peak_temp_cpu1"]
                        pg = self._state["peak_temp_gpu"]

                    entry = {
                        "id": f"{preset['id']}_{int(time.time() * 1000)}",
                        "preset_id": preset["id"],
                        "label": preset["label"],
                        "phase": phase,
                        "engine": preset["engine"],
                        "model_file": model_path.name,
                        "n_prompt": pp_row.get("n_prompt") if pp_row else preset.get("n_prompt"),
                        "n_gen": tg_row.get("n_gen") if tg_row else preset.get("n_gen"),
                        "pp_ts": pp_ts,
                        "tg_ts": tg_ts,
                        "peak_temp_cpu0": p0,
                        "peak_temp_cpu1": p1,
                        "peak_temp_gpu": pg,
                        "median_temp_cpu0": self._steady_median("cpu0"),
                        "median_temp_cpu1": self._steady_median("cpu1"),
                        "median_temp_gpu": self._steady_median("gpu"),
                        "cpu_model": hw["cpu_model"],
                        "gpu_name": hw["gpu_name"],
                        "cmd": " ".join(cmd),
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    self.store.append_result(entry)
                    self.append_log(
                        f"OK -> pp{entry['n_prompt'] or ''}: {pp_ts} t/s | "
                        f"tg{entry['n_gen'] or ''}: {tg_ts} t/s | Tmax CPU0: {p0}C GPU: {pg}C"
                    )
                except Exception as exc:
                    msg = f"Execution error: {exc}"
                    self.append_log(msg)
                    with self._lock:
                        self._state["last_error"] = msg
                finally:
                    with self._lock:
                        still_running = self._state["status"] == "running"
                    if still_running and cooldown_sec > 0 and idx < len(selected):
                        self.append_log(f"Cooling down for {cooldown_sec}s...")
                        for _ in range(cooldown_sec):
                            with self._lock:
                                if self._state["status"] != "running":
                                    break
                            time.sleep(1.0)
        finally:
            with self._lock:
                self._proc = None
                self._state["status"] = "idle"
                self._state["current_test"] = None
                self._state["elapsed_sec"] = 0
            self.append_log("Suite finished.")
