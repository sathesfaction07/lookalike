"""Keeps every fingerprint, so that a stopped run continues and nothing is worked out twice.

A fingerprint is stored under the content of the picture file, not under the product's id. A changed
picture is therefore new, and the same file under two ids is worked out once.
"""

import hashlib
import sqlite3
from pathlib import Path

import numpy as np


def content_key(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Store:
    def __init__(self, path: Path | None, model: str):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.db = sqlite3.connect(path or ":memory:")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS fingerprints "
            "(model TEXT, content TEXT, vector BLOB, PRIMARY KEY (model, content))"
        )

    def known(self) -> set[str]:
        rows = self.db.execute("SELECT content FROM fingerprints WHERE model = ?", (self.model,))
        return {r[0] for r in rows}

    def add(self, keys: list[str], rows: np.ndarray) -> None:
        with self.db:  # all of a batch or none of it, also if the computer stops here
            self.db.executemany(
                "INSERT OR REPLACE INTO fingerprints VALUES (?, ?, ?)",
                [
                    (self.model, k, r.astype("<f4").tobytes())
                    for k, r in zip(keys, rows, strict=True)
                ],
            )

    def get(self, keys: list[str]) -> np.ndarray:
        ask = "SELECT vector FROM fingerprints WHERE model = ? AND content = ?"
        found = [self.db.execute(ask, (self.model, k)).fetchone()[0] for k in keys]
        return np.stack([np.frombuffer(v, "<f4") for v in found]).astype(np.float32)

    def close(self) -> None:
        self.db.close()
