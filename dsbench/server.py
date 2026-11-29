"""HTTP REST server and static asset handler for dsbench."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .config import BenchConfig
from .hardware import detect_hardware
from .runner import VALID_ENGINES, BenchmarkRunner, BenchmarkStore, export_csv, export_markdown
from .scanner import scan_models
from .telemetry import get_telemetry_snapshot


STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


class AppContext:
    """Shared application state injected into HTTP request handlers."""

    def __init__(self, cfg: BenchConfig, config_path: Path | None = None) -> None:
        self.cfg = cfg
        self.config_path = config_path
        self.store = BenchmarkStore(Path(cfg.data_dir))
        self.runner = BenchmarkRunner(self.store)


def make_handler(ctx: AppContext) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to an AppContext."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, content_type: str, data: bytes, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 1_048_576:
                raise ValueError("Invalid Content-Length")
            if length == 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/":
                file_path = STATIC_DIR / "index.html"
                self._send_bytes(HTTPStatus.OK, CONTENT_TYPES[".html"], file_path.read_bytes())
                return

            if path.startswith("/static/"):
                rel = path[len("/static/"):].lstrip("/")
                file_path = (STATIC_DIR / rel).resolve()
                if not file_path.is_relative_to(STATIC_DIR.resolve()):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid static path"})
                    return
                if not file_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return
                ctype = CONTENT_TYPES.get(file_path.suffix, "application/octet-stream")
                self._send_bytes(HTTPStatus.OK, ctype, file_path.read_bytes())
                return

            if path == "/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "service": "dsbench"})
                return

            if path == "/api/state":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "hardware": detect_hardware(),
                        "config": ctx.cfg.to_dict(),
                        "presets": ctx.store.load_presets(),
                        "results": ctx.store.load_results(),
                        "runner": ctx.runner.snapshot_state(),
                    },
                )
                return

            if path == "/api/models":
                self._send_json(HTTPStatus.OK, {"models": scan_models(ctx.cfg.models_dirs)})
                return

            if path == "/api/telemetry":
                self._send_json(HTTPStatus.OK, get_telemetry_snapshot())
                return

            if path == "/api/export":
                qs = parse_qs(parsed.query)
                fmt = (qs.get("format", ["json"])[0] or "json").lower()
                results = ctx.store.load_results()
                if fmt == "md":
                    md = export_markdown(results).encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        "text/markdown; charset=utf-8",
                        md,
                        {"Content-Disposition": 'attachment; filename="dsbench-results.md"'},
                    )
                    return
                if fmt == "csv":
                    csv_data = export_csv(results).encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        "text/csv; charset=utf-8",
                        csv_data,
                        {"Content-Disposition": 'attachment; filename="dsbench-results.csv"'},
                    )
                    return
                self._send_json(HTTPStatus.OK, {"results": results})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            if path == "/api/config":
                models_dirs = body.get("models_dirs")
                engines = body.get("engines")
                if isinstance(models_dirs, list):
                    ctx.cfg.models_dirs = [str(d).strip() for d in models_dirs if str(d).strip()]
                if isinstance(engines, dict):
                    ctx.cfg.engines = {
                        str(k).strip(): str(v).strip()
                        for k, v in engines.items()
                        if str(k).strip() in VALID_ENGINES and str(v).strip()
                    }
                if ctx.config_path:
                    ctx.cfg.save(ctx.config_path)
                self._send_json(HTTPStatus.OK, {"config": ctx.cfg.to_dict()})
                return

            if path == "/api/presets":
                try:
                    preset = ctx.store.upsert_preset(body)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"preset": preset, "presets": ctx.store.load_presets()})
                return

            if path == "/api/run":
                preset_ids = body.get("preset_ids") or []
                phase = str(body.get("phase") or "Baseline")
                try:
                    cooldown_sec = max(0, min(300, int(body.get("cooldown_sec") or 0)))
                except (ValueError, TypeError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid cooldown_sec"})
                    return
                if not isinstance(preset_ids, list) or not preset_ids:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "preset_ids must be a non-empty list"})
                    return
                try:
                    started = ctx.runner.start_suite([str(x) for x in preset_ids], phase, ctx.cfg, cooldown_sec=cooldown_sec)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                if not started:
                    self._send_json(HTTPStatus.CONFLICT, {"error": "A benchmark suite is already running"})
                    return
                self._send_json(HTTPStatus.ACCEPTED, {"ok": True})
                return

            if path == "/api/stop":
                stopped = ctx.runner.stop_suite()
                self._send_json(HTTPStatus.OK, {"ok": stopped})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path.startswith("/api/presets/"):
                preset_id = unquote(path[len("/api/presets/"):].strip("/"))
                if not preset_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing preset id"})
                    return
                deleted = ctx.store.delete_preset(preset_id)
                if not deleted:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Preset not found"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "presets": ctx.store.load_presets()})
                return

            if path == "/api/results":
                ctx.store.save_results([])
                self._send_json(HTTPStatus.OK, {"ok": True, "results": []})
                return

            if path.startswith("/api/results/"):
                result_id = unquote(path[len("/api/results/"):].strip("/"))
                if not result_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing result id"})
                    return
                deleted = ctx.store.delete_result(result_id)
                if not deleted:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Result not found"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "results": ctx.store.load_results()})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return Handler


def create_server(cfg: BenchConfig, config_path: Path | None = None) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer for dsbench."""
    ctx = AppContext(cfg, config_path=config_path)
    return ThreadingHTTPServer((cfg.host, cfg.port), make_handler(ctx))
