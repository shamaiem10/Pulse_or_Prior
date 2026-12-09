"""Single source of truth for file locations (reads paths.yaml at the repo root)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def _cfg() -> dict:
    with open(REPO / "paths.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get(key: str) -> Path:
    p = Path(_cfg()[key])
    return p if p.is_absolute() else REPO / p


SPLITS_JSON = REPO / "splits" / "splits.json"
WINDOWS_CSV = REPO / "splits" / "windows.csv"
SUBJECTS_CSV = REPO / "splits" / "subjects.csv"
