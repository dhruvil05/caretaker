"""
storage/vector_db.py — the semantic-search index.

One vector per memory, stored in SQLite (`memory_vectors`, next to the
memories, backed up with them) and searched in memory with numpy: about a
millisecond for 10,000 memories. Replaces ChromaDB (0.6).

Several processes can use it at once (one MCP server per AI app, the
dashboard, the CLI): before each search the in-memory copy picks up vectors
other processes added (`seq > last seen`) and reloads fully when some were
removed. Only processes that create the index with `allow_download=True` (the
MCP server) download the model; the others search only when it is on disk.

Without the model — not downloaded yet, offline, or `semantic_search: false` —
`ready` is False, searches return nothing and recall uses keyword search.
"""

import logging
import re
import threading
from typing import Dict, List, Optional

import numpy as np

from caretaker.storage import embedder as _embedder

logger = logging.getLogger(__name__)

_INDEX_WORDS = 60
_TIERS = {"PRIORITY_HOT", "HOT", "WARM", "COLD"}


def index_text(short: Optional[str], full: Optional[str]) -> str:
    """What gets embedded: the summary, or the first words until one exists."""
    if short and short.strip():
        return short.strip()
    words = re.sub(r"\s+", " ", (full or "").strip()).split()
    return " ".join(words[:_INDEX_WORDS])


class VectorDB:
    """Semantic index over memories. Thread-safe; safe to share between processes."""

    def __init__(self, config: Optional[dict] = None, allow_download: bool = False, embedder=None):
        self._config = config
        self._allow_download = allow_download
        self._embedder = embedder
        self._lock = threading.RLock()
        self._indexing = threading.Lock()         # one indexing run at a time
        self._ids: List[str] = []                 # row i of the buffer belongs to _ids[i]
        self._row: Dict[str, int] = {}
        self._buf = np.empty((0, _embedder.DIM), dtype=np.float32)   # grows in chunks
        self._seen_seq = 0
        self._seen_removals = 0
        self.status = "starting"          # starting | ready | downloading | off | unavailable

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def initialize(self, on_ready=None):
        """Load stored vectors and the model. If the model is missing and this
        process may download it, fetch it in the background, then call
        `on_ready()` (the server uses that to index memories saved meanwhile)."""
        config = self._config if self._config is not None else self._load_config()
        self._reload()
        if self._embedder is not None:
            self.status = "ready"
            return
        if not _embedder.enabled(config):
            self.status = "off"
            return
        if _embedder.model_ready(config):
            self._embedder = _embedder.load(config)
            self.status = "ready"
            return
        if not self._allow_download:
            self.status = "unavailable"
            return
        self.status = "downloading"
        threading.Thread(target=self._download, args=(config, on_ready),
                         name="caretaker-model-download", daemon=True).start()

    def _download(self, config, on_ready):
        try:
            _embedder.download_model(config)
            self._embedder = _embedder.load(config)
            self.status = "ready"
            logger.info("[VectorDB] Semantic search model ready.")
            if on_ready:
                on_ready()
        except Exception as e:
            self.status = "unavailable"
            logger.warning(f"[VectorDB] Model download failed ({e}); using keyword search.")

    @property
    def ready(self) -> bool:
        return self.status == "ready" and self._embedder is not None

    @staticmethod
    def _load_config() -> dict:
        from caretaker.paths import load_config
        return load_config()

    # ── In-memory copy ─────────────────────────────────────────────────────────

    def _reload(self):
        from caretaker.storage.local_db import get_connection
        with get_connection() as conn:
            seq, removals = self._version(conn)
            rows = conn.execute("SELECT id, vec FROM memory_vectors WHERE model = ?",
                                (_embedder.MODEL_ID,)).fetchall()
        with self._lock:
            self._ids = [r["id"] for r in rows]
            self._row = {mid: i for i, mid in enumerate(self._ids)}
            self._buf = np.empty((max(1024, len(rows) * 2), _embedder.DIM), dtype=np.float32)
            if rows:
                self._buf[:len(rows)] = np.frombuffer(b"".join(r["vec"] for r in rows),
                                                      dtype=np.float32).reshape(len(rows), _embedder.DIM)
            self._seen_seq, self._seen_removals = seq, removals

    @staticmethod
    def _version(conn):
        """(newest seq, removals so far): both are single-row reads."""
        seq = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM memory_vectors").fetchone()[0]
        removals = conn.execute("SELECT removals FROM vector_state WHERE id = 1").fetchone()[0]
        return seq, removals

    def _refresh(self):
        """Pick up changes made by other processes since the last look: new or
        replaced vectors by seq; any removal means a full reload (rare)."""
        from caretaker.storage.local_db import get_connection
        with get_connection() as conn:
            seq, removals = self._version(conn)
            if removals != self._seen_removals:
                new = None
            elif seq != self._seen_seq:
                new = conn.execute("SELECT id, vec FROM memory_vectors WHERE seq > ? AND model = ?",
                                   (self._seen_seq, _embedder.MODEL_ID)).fetchall()
            else:
                return
        if new is None:
            self._reload()
            return
        with self._lock:
            for r in new:
                self._put(r["id"], np.frombuffer(r["vec"], dtype=np.float32))
            self._seen_seq = max(self._seen_seq, seq)

    def _put(self, memory_id: str, vec: np.ndarray):
        if memory_id in self._row:
            self._buf[self._row[memory_id]] = vec
            return
        n = len(self._ids)
        if n == len(self._buf):         # full: double the room (amortised O(1) per add)
            bigger = np.empty((max(1024, n * 2), _embedder.DIM), dtype=np.float32)
            bigger[:n] = self._buf[:n]
            self._buf = bigger
        self._buf[n] = vec
        self._row[memory_id] = n
        self._ids.append(memory_id)

    def _drop(self, memory_id: str):
        i = self._row.pop(memory_id, None)
        if i is None:
            return
        last = len(self._ids) - 1
        if i != last:                   # move the last row into the gap
            moved = self._ids[last]
            self._ids[i] = moved
            self._buf[i] = self._buf[last]
            self._row[moved] = i
        self._ids.pop()

    # ── Writes ─────────────────────────────────────────────────────────────────

    def _store(self, items: List[tuple]):
        """items: (memory_id, text, vector)."""
        from caretaker.storage.local_db import get_connection
        with get_connection() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO memory_vectors (id, model, text, vec) VALUES (?, ?, ?, ?)",
                [(mid, _embedder.MODEL_ID, text, vec.astype(np.float32).tobytes()) for mid, text, vec in items])
        with self._lock:
            for mid, _, vec in items:
                self._put(mid, vec)
        # _seen_seq is not advanced here: another process may have added vectors
        # just before ours, and the next refresh must still pick those up (it
        # re-reads ours too, which is harmless).

    def upsert(self, memory_id: str, short: str, keywords: Optional[List[str]] = None,
               temperature: str = "HOT", memory_type: str = "LEARNING", importance_score: float = 0.5):
        """Index one memory's text. Metadata comes from SQLite at search time, so
        the extra arguments are accepted for compatibility and not stored."""
        if not self.ready or not short or not short.strip():
            return
        self._store([(memory_id, short.strip(), self._embedder.encode([short.strip()])[0])])

    def add(self, memory_id: str, text: str, metadata: Optional[Dict] = None):
        self.upsert(memory_id, text)

    def delete(self, memory_id: str):
        from caretaker.storage.local_db import get_connection
        with get_connection() as conn:
            deleted = conn.execute("DELETE FROM memory_vectors WHERE id = ?", (memory_id,)).rowcount
            _, removals = self._version(conn)
        with self._lock:
            self._drop(memory_id)
            if deleted and removals == self._seen_removals + 1:   # only ours: no reload needed
                self._seen_removals = removals

    def prune(self) -> int:
        """Drop vectors of memories that are no longer ACTIVE (replaced or archived)."""
        from caretaker.storage.local_db import get_connection
        with get_connection() as conn:
            removed = conn.execute(
                "DELETE FROM memory_vectors WHERE id NOT IN "
                "(SELECT id FROM memories WHERE status = 'ACTIVE')").rowcount
        if removed:
            self._reload()
        return removed

    def index_missing(self, batch_size: int = 32, limit: Optional[int] = None) -> int:
        """Embed every ACTIVE memory whose vector is missing or out of date
        (new, edited, summarised, or made by another model). Returns the count."""
        if not self.ready or not self._indexing.acquire(blocking=False):
            return 0                    # off, or another run (startup / nightly) is on it
        try:
            return self._index_missing(batch_size, limit)
        finally:
            self._indexing.release()

    def _index_missing(self, batch_size: int, limit: Optional[int]) -> int:
        from caretaker.storage.local_db import get_connection
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT m.id, m.short, m.full, v.text AS indexed, v.model FROM memories m "
                "LEFT JOIN memory_vectors v ON v.id = m.id WHERE m.status = 'ACTIVE'").fetchall()
        todo = []
        for r in rows:
            text = index_text(r["short"], r["full"])
            if text and (r["indexed"] != text or r["model"] != _embedder.MODEL_ID):
                todo.append((r["id"], text))
        if limit is not None:
            todo = todo[:limit]
        for start in range(0, len(todo), batch_size):
            chunk = todo[start:start + batch_size]
            vectors = self._embedder.encode([t for _, t in chunk], batch_size=batch_size)
            self._store([(mid, text, vec) for (mid, text), vec in zip(chunk, vectors)])
        if todo:
            logger.info(f"[VectorDB] Indexed {len(todo)} memories.")
        return len(todo)

    # ── Reads ──────────────────────────────────────────────────────────────────

    def get(self, memory_id: str) -> Optional[Dict]:
        from caretaker.storage.local_db import get_connection
        with get_connection() as conn:
            row = conn.execute("SELECT text FROM memory_vectors WHERE id = ?", (memory_id,)).fetchone()
        return {"memory_id": memory_id, "short": row["text"]} if row else None

    def count(self) -> int:
        self._refresh()
        return len(self._ids)

    def search(self, query: str, n_results: int = 10,
               temperature_filter: Optional[List[str]] = None) -> List[Dict]:
        """Closest memories to `query`: memory_id, `distance` (cosine distance,
        0 = same meaning) and the metadata ranking needs. The searcher reads the
        memories themselves from SQLite, so no text is loaded here."""
        if not self.ready or not query or not query.strip():
            return []
        self._refresh()
        vec = self._embedder.encode([query])[0]
        allowed = set(temperature_filter or ()) & _TIERS
        narrowing = bool(allowed) and allowed != _TIERS
        with self._lock:
            if not self._ids:
                return []
            scores = self._buf[:len(self._ids)] @ vec
            # Over-fetch only when the filter will drop some hits.
            k = min(len(scores), n_results * 4 if narrowing else n_results)
            top = np.argpartition(-scores, k - 1)[:k]
            top = top[np.argsort(-scores[top])]
            candidates = [(self._ids[i], float(scores[i])) for i in top]

        from caretaker.storage.local_db import get_connection
        ids = [mid for mid, _ in candidates]
        with get_connection() as conn:
            meta = {r["id"]: r for r in conn.execute(
                f"SELECT id, temperature, type, importance FROM memories "
                f"WHERE id IN ({','.join('?' * len(ids))})", ids)}
        hits = []
        for mid, score in candidates:
            m = meta.get(mid)
            if m is None or (narrowing and m["temperature"] not in allowed):
                continue
            hits.append({
                "memory_id": mid,
                "distance": 1.0 - score,
                "temperature": m["temperature"] or "WARM",
                "memory_type": m["type"] or "",
                "importance_score": float(m["importance"] or 0.5),
            })
            if len(hits) >= n_results:
                break
        return hits
