"""YAML configuration loading.

Everything that can change a result lives in a config file: paths, label set,
models, seeds. Nothing is passed as a loose argument inside the code, so a run
can be reproduced from its logged config alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class Config:
    """A parsed config file plus the path it came from."""

    path: Path
    values: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Read a dotted key such as ``paths.features`` with a fallback."""
        node: Any = self.values
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, key: str) -> Any:
        """Read a dotted key, raising if it is absent."""
        sentinel = object()
        value = self.get(key, sentinel)
        if value is sentinel:
            raise KeyError(f"{self.path}: missing required key {key!r}")
        return value


def load_config(path: str | Path) -> Config:
    """Load a YAML config, resolving an optional ``extends:`` parent path."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")

    values = yaml.safe_load(path.read_text()) or {}
    if not isinstance(values, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")

    parent = values.pop("extends", None)
    if parent:
        base = load_config((path.parent / parent).resolve())
        values = _merge(base.values, values)
    return Config(path=path, values=values)


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged
