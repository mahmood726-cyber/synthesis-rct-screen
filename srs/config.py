"""Runtime configuration. Data and weights never live in the repo.

SRS_DATA must point at the data root (raw/, processed/, models/, runs/).
There is no default path: a missing setting fails loudly.
"""
from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    v = os.environ.get("SRS_DATA")
    if not v:
        raise RuntimeError("Set SRS_DATA to the data directory (see config.example.env)")
    p = Path(v)
    if not p.is_dir():
        raise RuntimeError(f"SRS_DATA={v} is not a directory")
    return p


def sub(name: str) -> Path:
    p = data_root() / name
    p.mkdir(parents=True, exist_ok=True)
    return p
