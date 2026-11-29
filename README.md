![dsbench](assets/banner.png)

# dsbench

Web UI and automated benchmark runner for `llama-bench` (`llama.cpp`) and `ik_llama.cpp` — companion to [`dsmon`](https://github.com/Wizard89cl/dsmon).

## Features

- **Zero external Python dependencies:** Runs on standard-library Python 3.10+.
- **Multi-engine support:** Auto-detects or lets you configure `llama-bench` and `ik_llama.cpp` binaries.
- **NUMA & Dual-Socket Ready:** First-class support for `numactl --cpunodebind/--membind`, `--numa isolate`, `--numa distribute`, and custom engine flags (`-cmoe`, `-rtr 1`, `-fmoe 1`, `-fa 1`).
- **Local GGUF Scanner:** Scans one or more local directories, filters out `mmproj` vision projectors, and groups multi-part split shards (`*-00001-of-00004.gguf`) into a single selectable entry. *(No automatic HuggingFace downloader — bring your own local GGUFs.)*
- **Visual Preset Builder:** Create, edit, and queue benchmark presets with optional flag checkboxes, quick templates, and live command preview.
- **Phase Comparison & Export:** Tag runs with any phase label (e.g., `Baseline`, `Upgrade`, `NUMA Tuning`), compare results visually, and export to **Markdown**, **CSV**, or **JSON**.
- **Live Telemetry (Linux):** Integrates with `dsmon --snapshot --json` when installed, with automatic fallback to `/proc`, `lm-sensors`, `nvidia-smi` (NVIDIA), and `/sys/class/drm` `amdgpu` sysfs (AMD ROCm/Vulkan).

## Quick Start

```bash
git clone https://github.com/Wizard89cl/dsbench.git
cd dsbench
python3 dsbench.py --models-dir /path/to/models --host 127.0.0.1 --port 8785
```

Or install as a CLI command:

```bash
pip install -e .
dsbench --models-dir /path/to/models
```

Open `http://127.0.0.1:8785` in your browser.

## CLI Options

| Flag | Description | Default |
| :--- | :--- | :--- |
| `--host` | Bind IP address | `127.0.0.1` |
| `--port` | HTTP server port | `8785` |
| `--config` | Path to `config.json` | `./config.json` |
| `--data-dir` | Directory for `presets.json` and `results.json` | `--config` parent or `.` |
| `--models-dir` | Directory to scan for `.gguf` files (repeatable) | `~/models` (if present) |
| `--llama-bench` | Explicit path to `llama.cpp` `llama-bench` binary | Auto-detected from `PATH` |
| `--ik-bench` | Explicit path to `ik_llama.cpp` `llama-bench` binary | Auto-detected (`ik-llama-bench` / `ik_llama-bench`) |

> **Security note:** `dsbench` has no built-in authentication. Keep `--host 127.0.0.1` for local use or put it behind an authenticated reverse proxy / trusted LAN if binding to `0.0.0.0`.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

<img width="1337" height="987" alt="Captura desde 2026-11-28 22-15-19" src="https://github.com/user-attachments/assets/ac028036-9a58-4418-876c-4170624523df" />


## License

MIT — see [LICENSE](LICENSE).
