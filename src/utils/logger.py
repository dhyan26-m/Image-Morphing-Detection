"""Minimal training-history logger: append-only JSON, one record per epoch.

No external experiment-tracking dependency required; good enough to plot
loss curves later and to keep an exact record of what a run actually did.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class HistoryLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []

    def log(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        self.path.write_text(json.dumps(self.records, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> list[dict[str, Any]]:
        path = Path(path)
        if not path.exists():
            return []
        return json.loads(path.read_text())
