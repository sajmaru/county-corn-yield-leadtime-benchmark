"""Small helpers for tying generated outputs to their exact input matrix."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .config import INPUT_MATRIX


def file_sha256(path: Path = INPUT_MATRIX) -> str:
    """Return a streaming SHA-256 digest without loading the matrix into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
