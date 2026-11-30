"""Portable configuration loading, saving, and binary auto-detection."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_PORT = 8785
DEFAULT_HOST = "127.0.0.1"


def _detect_binary(candidates: list[str]) -> str | None:
    """Return the first executable found in PATH or explicit candidate paths."""
    for candidate in candidates:
        if os.path.isabs(candidate):
            p = Path(candidate)
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
        else:
            found = shutil.which(candidate)
            if found:
                return found
    return None


@dataclass
class BenchConfig:
    """Runtime configuration for dsbench."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    data_dir: str = "."
    models_dirs: list[str] = field(default_factory=list)
    engines: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        config_path: Path | None = None,
        cli_overrides: dict[str, Any] | None = None,
    ) -> "BenchConfig":
        """Load config from JSON file, apply auto-detection and CLI overrides."""
        raw: dict[str, Any] = {}
        if config_path and config_path.is_file():
            raw = json.loads(config_path.read_text(encoding="utf-8"))

        cfg = cls(
            host=str(raw.get("host", DEFAULT_HOST)),
            port=int(raw.get("port", DEFAULT_PORT)),
            data_dir=str(raw.get("data_dir", str(config_path.parent) if config_path else ".")),
            models_dirs=[str(p) for p in raw.get("models_dirs", []) if p],
            engines={str(k): str(v) for k, v in raw.get("engines", {}).items() if v},
        )

        # Auto-detect engines if not explicitly configured
        if "llama-bench" not in cfg.engines:
            detected = _detect_binary([
                "llama-bench",
                "/usr/local/bin/llama-bench",
                str(Path.home() / "llama.cpp/build/bin/llama-bench"),
            ])
            if detected:
                cfg.engines["llama-bench"] = detected

        if "ik-bench" not in cfg.engines:
            detected = _detect_binary([
                "ik-llama-bench",
                "ik_llama-bench",
                str(Path.home() / "ik_llama.cpp/build/bin/llama-bench"),
            ])
            if detected:
                cfg.engines["ik-bench"] = detected

        if "strata" not in cfg.engines:
            detected = _detect_binary([
                "strata",
                "/srv/hub/tools/Strata/build/strata",
                str(Path.home() / "Strata/build/strata"),
            ])
            if detected:
                cfg.engines["strata"] = detected

        if "strata-q36" not in cfg.engines:
            detected = _detect_binary([
                "strata-q36",
                "/srv/hub/tools/Strata/build/strata-q36",
                str(Path.home() / "Strata/build/strata-q36"),
            ])
            if detected:
                cfg.engines["strata-q36"] = detected

        if "kindi" not in cfg.engines:
            detected = _detect_binary([
                "/srv/hub/tools/kindi/.venv/bin/python",
                str(Path.home() / "kindi/.venv/bin/python"),
            ])
            if detected:
                cfg.engines["kindi"] = detected

        # Default models directory if none provided
        if not cfg.models_dirs:
            home_models = Path.home() / "models"
            if home_models.is_dir():
                cfg.models_dirs = [str(home_models)]

        if cli_overrides:
            if cli_overrides.get("host"):
                cfg.host = str(cli_overrides["host"])
            if cli_overrides.get("port") is not None:
                cfg.port = int(cli_overrides["port"])
            if cli_overrides.get("data_dir"):
                cfg.data_dir = str(cli_overrides["data_dir"])
            if cli_overrides.get("models_dirs"):
                cfg.models_dirs = [str(p) for p in cli_overrides["models_dirs"] if p]
            if cli_overrides.get("llama_bench"):
                cfg.engines["llama-bench"] = str(cli_overrides["llama_bench"])
            if cli_overrides.get("ik_bench"):
                cfg.engines["ik-bench"] = str(cli_overrides["ik_bench"])
            if cli_overrides.get("strata"):
                cfg.engines["strata"] = str(cli_overrides["strata"])
            if cli_overrides.get("strata_q36"):
                cfg.engines["strata-q36"] = str(cli_overrides["strata_q36"])
            if cli_overrides.get("kindi"):
                cfg.engines["kindi"] = str(cli_overrides["kindi"])

        return cfg

    def save(self, config_path: Path) -> None:
        """Persist configuration to JSON."""
        config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "host": self.host,
            "port": self.port,
            "data_dir": self.data_dir,
            "models_dirs": self.models_dirs,
            "engines": self.engines,
        }
        config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
