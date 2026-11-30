"""Command-line entrypoint for dsbench."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_HOST, DEFAULT_PORT, BenchConfig
from .server import create_server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dsbench",
        description="Web UI & automated benchmark runner for llama-bench and ik_llama.cpp",
    )
    parser.add_argument("--host", default=None, help=f"Bind address (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=None, help=f"HTTP port (default: {DEFAULT_PORT})")
    parser.add_argument("--config", default="config.json", help="Path to config.json (default: ./config.json)")
    parser.add_argument("--data-dir", default=None, help="Directory for presets.json and results.json")
    parser.add_argument(
        "--models-dir",
        action="append",
        dest="models_dirs",
        default=None,
        help="Directory containing .gguf models (repeatable)",
    )
    parser.add_argument("--llama-bench", default=None, help="Path to llama.cpp llama-bench binary")
    parser.add_argument("--ik-bench", default=None, help="Path to ik_llama.cpp llama-bench binary")
    parser.add_argument("--strata", default=None, help="Path to Strata binary")
    parser.add_argument("--strata-q36", default=None, help="Path to strata-q36 binary")
    parser.add_argument("--kindi", default=None, help="Path to Kindi venv python binary")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config).expanduser().resolve()
    overrides = {
        "host": args.host,
        "port": args.port,
        "data_dir": args.data_dir,
        "models_dirs": args.models_dirs,
        "llama_bench": args.llama_bench,
        "ik_bench": args.ik_bench,
        "strata": args.strata,
        "strata_q36": args.strata_q36,
        "kindi": args.kindi,
    }
    cfg = BenchConfig.load(config_path=config_path, cli_overrides=overrides)
    server = create_server(cfg, config_path=config_path)
    print(f"dsbench listening on http://{cfg.host}:{cfg.port} (data_dir={cfg.data_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
