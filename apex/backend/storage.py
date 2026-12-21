"""SQLite store of completed experiments."""

from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY, created_at REAL NOT NULL, status TEXT NOT NULL,
    strategy TEXT NOT NULL, scenario TEXT NOT NULL, seed INTEGER NOT NULL,
    agent_version TEXT NOT NULL, checkpoint TEXT, config_digest TEXT NOT NULL,
    config TEXT NOT NULL, metrics TEXT NOT NULL, series TEXT NOT NULL, log TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS experiments_created ON experiments (created_at DESC);
"""
SUMMARY = ("id", "created_at", "status", "strategy", "scenario", "seed", "agent_version",
           "checkpoint", "config_digest", "metrics")  # fmt: skip
JSON_FIELDS = {"config", "metrics", "series", "log"}


def clean(value: Any) -> Any:
    """JSON has no NaN or infinity, so undefined metrics are stored and sent as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item"):
        return clean(value.item())
    return value


class ExperimentStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, **fields: Any) -> str:
        record = {"id": uuid.uuid4().hex[:12], "created_at": time.time(), "checkpoint": None, **fields}
        for name in JSON_FIELDS:
            record[name] = json.dumps(clean(record[name]), allow_nan=False)
        columns = ", ".join(record)
        marks = ", ".join(f":{c}" for c in record)
        with self._connect() as db:
            db.execute(f"INSERT INTO experiments ({columns}) VALUES ({marks})", record)
        return record["id"]

    def list(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                f"SELECT {', '.join(SUMMARY)} FROM experiments ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._decode(row) for row in rows]

    def get(self, experiment_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        return self._decode(row) if row else None

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        return {k: json.loads(row[k]) if k in JSON_FIELDS else row[k] for k in row.keys()}  # noqa: SIM118
