"""
Persistent SQLite + In-Memory LRU Embedding Cache for Model 2 Visual Matching.

Keyed by `(model_version, content_key)` where `content_key` is a SHA-256 hash of
normalized image bytes, URL, or text string. Keeps repeated shopping product images
and uploaded garments from being re-encoded on CPU.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


class EmbeddingCache:
    """Thread-safe two-tier (LRU RAM + SQLite disk) cache for L2-normalized float32 embeddings."""

    def __init__(
        self,
        db_path: str | Path = "backend/ml/checkpoints/embedding_cache.sqlite",
        *,
        max_memory_items: int = 2048,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._max_mem = max(64, int(max_memory_items))
        self._lock = threading.Lock()
        self._lru: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self.hits_ram = 0
        self.hits_disk = 0
        self.misses = 0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    model_version TEXT NOT NULL,
                    content_key TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (model_version, content_key)
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _put_lru(self, key: tuple[str, str], vec: np.ndarray) -> None:
        self._lru[key] = vec
        self._lru.move_to_end(key)
        while len(self._lru) > self._max_mem:
            self._lru.popitem(last=False)

    def get(self, model_version: str, content_key: str) -> Optional[np.ndarray]:
        k = (model_version, content_key)
        with self._lock:
            if k in self._lru:
                self._lru.move_to_end(k)
                self.hits_ram += 1
                return self._lru[k]

        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT dim, vector FROM embeddings WHERE model_version = ? AND content_key = ?",
                (model_version, content_key),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            with self._lock:
                self.misses += 1
            return None

        dim, blob = int(row[0]), row[1]
        vec = np.frombuffer(blob, dtype=np.float32).copy()
        if vec.shape[0] != dim:
            return None

        with self._lock:
            self._put_lru(k, vec)
            self.hits_disk += 1
        return vec

    def put(self, model_version: str, content_key: str, vector: np.ndarray) -> None:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO embeddings (model_version, content_key, dim, vector, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (model_version, content_key, int(vec.shape[0]), vec.tobytes(), time.time()),
            )
            conn.commit()
        finally:
            conn.close()
        with self._lock:
            self._put_lru((model_version, content_key), vec)

    def get_stats(self) -> Dict[str, Any]:
        conn = self._connect()
        try:
            total_rows = int(conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])
        finally:
            conn.close()
        with self._lock:
            total_req = self.hits_ram + self.hits_disk + self.misses
            hit_rate = (self.hits_ram + self.hits_disk) / float(total_req) if total_req else 0.0
            return {
                "db_path": str(self.db_path),
                "stored_vectors": total_rows,
                "ram_lru_size": len(self._lru),
                "hits_ram": self.hits_ram,
                "hits_disk": self.hits_disk,
                "misses": self.misses,
                "hit_rate": round(hit_rate, 4),
            }
