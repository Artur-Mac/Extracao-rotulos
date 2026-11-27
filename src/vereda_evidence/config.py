"""Configuration loader for taxonomy and experimental matrix."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the repository root path."""
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=4)
def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load and cache a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def load_taxonomy(path: str | Path | None = None) -> dict[str, Any]:
    """Load configs/taxonomy.yaml."""
    target = Path(path) if path else get_project_root() / "configs" / "taxonomy.yaml"
    return load_yaml_config(target)


def load_experiments(path: str | Path | None = None) -> dict[str, Any]:
    """Load configs/experiments.yaml."""
    target = Path(path) if path else get_project_root() / "configs" / "experiments.yaml"
    return load_yaml_config(target)
