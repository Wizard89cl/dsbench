"""Local GGUF model directory scanner with multi-part shard grouping."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def scan_models(models_dirs: list[str]) -> list[dict[str, Any]]:
    """Scan configured directories for .gguf files, grouping split shards into one entry."""
    entries: dict[str, dict[str, Any]] = {}
    seen_real_dirs: set[Path] = set()

    for raw_dir in models_dirs:
        if not raw_dir:
            continue
        root = Path(raw_dir).expanduser()
        if not root.is_dir():
            continue
        real_root = root.resolve()
        if real_root in seen_real_dirs:
            continue
        seen_real_dirs.add(real_root)

        for path in sorted(real_root.rglob("*.gguf")):
            if not path.is_file():
                continue
            low_name = path.name.lower()
            if low_name.startswith("mmproj") or "-mmproj." in low_name:
                continue
            try:
                size_bytes = path.stat().st_size
            except OSError:
                continue

            match = _SHARD_RE.match(path.name)
            if match:
                stem = match.group("stem")
                total_parts = int(match.group("total"))
                part_num = int(match.group("part"))
                group_key = str(path.parent / f"{stem}::of-{total_parts}")
                item = entries.get(group_key)
                if item is None:
                    item = {
                        "id": group_key,
                        "name": stem,
                        "filename": path.name,
                        "path": str(path),
                        "dir": str(path.parent),
                        "shards": total_parts,
                        "shards_found": 0,
                        "size_bytes": 0,
                        "part_one_path": str(path) if part_num == 1 else None,
                    }
                    entries[group_key] = item
                item["shards_found"] += 1
                item["size_bytes"] += size_bytes
                if part_num == 1:
                    item["path"] = str(path)
                    item["filename"] = path.name
                    item["part_one_path"] = str(path)
            else:
                key = str(path)
                entries[key] = {
                    "id": key,
                    "name": path.stem,
                    "filename": path.name,
                    "path": str(path),
                    "dir": str(path.parent),
                    "shards": 1,
                    "shards_found": 1,
                    "size_bytes": size_bytes,
                }

    results = []
    for item in entries.values():
        item.pop("part_one_path", None)
        item["size_gb"] = round(item["size_bytes"] / (1024 ** 3), 2)
        item["complete"] = item["shards_found"] == item["shards"]
        results.append(item)

    results.sort(key=lambda x: (x["name"].lower(), x["path"]))
    return results
