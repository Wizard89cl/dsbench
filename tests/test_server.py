"""Integration tests for the dsbench HTTP API."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from dsbench.config import BenchConfig
from dsbench.server import create_server


class ServerTests(unittest.TestCase):
    def test_health_state_and_presets_crud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BenchConfig(host="127.0.0.1", port=0, data_dir=tmp, models_dirs=[tmp])
            server = create_server(cfg)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/health") as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(data["ok"])

                req = Request(
                    f"http://127.0.0.1:{port}/api/presets",
                    data=json.dumps({
                        "label": "Smoke 9B",
                        "engine": "llama-bench",
                        "model": f"{tmp}/fake.gguf",
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req) as resp:
                    self.assertEqual(resp.status, 200)
                    created = json.loads(resp.read().decode("utf-8"))
                    preset_id = created["preset"]["id"]

                with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
                    state = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(state["presets"]), 1)

                del_req = Request(
                    f"http://127.0.0.1:{port}/api/presets/{preset_id}",
                    method="DELETE",
                )
                with urlopen(del_req) as resp:
                    self.assertEqual(resp.status, 200)

                clear_req = Request(f"http://127.0.0.1:{port}/api/results", method="DELETE")
                with urlopen(clear_req) as resp:
                    self.assertEqual(resp.status, 200)
                    cleared = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(cleared["results"], [])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
