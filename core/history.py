"""Local history of analyses: one JSON object per line in results/history.jsonl."""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = ROOT / "results" / "history.jsonl"
MAX_ENTRIES = 200

_lock = threading.Lock()


def add(result: dict, path: Path = HISTORY_PATH) -> dict:
    """Save a detection result and return it with an id and timestamp added."""
    entry = {**result}
    entry.setdefault("id", uuid.uuid4().hex[:10])
    entry.setdefault("created", datetime.now().isoformat(timespec="seconds"))
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        entries = load(path)
        entries = [e for e in entries if e.get("id") != entry["id"]]
        entries.append(entry)
        entries = entries[-MAX_ENTRIES:]
        path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return entry


def load(path: Path = HISTORY_PATH) -> list[dict]:
    """All saved results, oldest first. Lines that cannot be parsed are skipped."""
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def recent(n: int = 6, path: Path = HISTORY_PATH) -> list[dict]:
    return list(reversed(load(path)))[:n]


def get(entry_id: str, path: Path = HISTORY_PATH) -> dict | None:
    return next((e for e in load(path) if e.get("id") == entry_id), None)


def clear(path: Path = HISTORY_PATH) -> None:
    with _lock:
        if path.exists():
            path.unlink()
