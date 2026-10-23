"""Loads config.yaml into a plain, dot-accessible object.

Kept deliberately simple: one YAML file is the single source of truth for
every hyperparameter used across scripts, so runs stay reproducible and
comparable (Section 53 of the project guide).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """A dict that also supports attribute access, recursively."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[name] = value
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    return Config(raw)


def resolve_path(base_dir: str | Path, relative: str | Path) -> Path:
    """Resolve a config path relative to the project root (base_dir)."""
    p = Path(relative)
    return p if p.is_absolute() else Path(base_dir) / p
