"""
tests/phase3/test_vector_db.py
The 0.6 semantic index: vectors in SQLite, searched with numpy. A small
deterministic embedder stands in for the model, so nothing is downloaded.
"""

import uuid
from datetime import datetime, timezone

import numpy as np
import pytest

import caretaker.storage.local_db as db
from caretaker.storage import embedder as emb
from caretaker.storage.vector_db import VectorDB, index_text
from tests.fixtures.word_embedder import WordEmbedder


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "vectors.db"))
    monkeypatch.setenv("CARETAKER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CARETAKER_CONFIG", str(tmp_path / "config.json"))
    db._FTS_CACHE.clear()
    db.run_migrations()


def mem(full, **kw):
    now = datetime.now(timezone.utc).isoformat()
    m = {"id": str(uuid.uuid4()), "source_agent": "claude", "keywords": None, "short": None, "full": full,
         "type": "PROJECT", "subtype": None, "fact_type": "ADDITIVE", "status": "ACTIVE", "superseded_by": None,
         "importance": 0.6, "decay_score": 1.0, "temperature": "WARM", "retrieval_count": 0,
         "created_at": now, "updated_at": now, "last_used": now}
    m.update(kw)
    db.save_memory(m)
    return m


def index(**kw):
    v = VectorDB(config={}, embedder=WordEmbedder(), **kw)
    v.initialize()
    return v


def test_index_and_search_by_closeness():
    a = mem("billing service uses postgres for invoices")
    b = mem("the mobile app crashes when the camera is denied")
    v = index()
    assert v.index_missing() == 2 and v.count() == 2
    hits = v.search("which database stores invoices", n_results=2)
    assert hits[0]["memory_id"] == a["id"] and hits[0]["distance"] < hits[1]["distance"]
    assert {h["memory_id"] for h in hits} == {a["id"], b["id"]}
    assert hits[0]["temperature"] == "WARM" and hits[0]["memory_type"] == "PROJECT"


def test_index_missing_only_does_new_or_changed_memories():
    a = mem("first fact about deploys")
    v = index()
    assert v.index_missing() == 1
    assert v.index_missing() == 0                     # nothing changed
    db.update_memory_fields(a["id"], {"short": "deploys happen on fridays"})
    mem("second fact")
    assert v.index_missing() == 2                     # summarised + new
    assert v.get(a["id"])["short"] == "deploys happen on fridays"


def test_temperature_filter_and_cold_memories():
    cold = mem("cold fact about kafka queues", temperature="COLD")
    v = index()
    v.index_missing()
    assert v.search("kafka queues", temperature_filter=["HOT", "WARM"]) == []
    assert v.search("kafka queues")[0]["memory_id"] == cold["id"]


def test_prune_and_delete_keep_index_in_sync():
    a = mem("replaced fact")
    b = mem("archived fact")
    c = mem("active fact")
    cold = mem("cold but still active fact", temperature="COLD")
    v = index()
    v.index_missing()
    db.update_memory_fields(a["id"], {"status": "OUTDATED"})
    db.update_memory_fields(b["id"], {"status": "ARCHIVED"})
    assert v.prune() == 2 and v.count() == 2          # cold memories stay searchable
    v.delete(c["id"])
    assert [h["memory_id"] for h in v.search("fact")] == [cold["id"]]


def test_deleting_a_memory_deletes_its_vector():
    a = mem("short lived")
    v = index()
    v.index_missing()
    with db.get_connection() as conn:
        conn.execute("DELETE FROM memories WHERE id = ?", (a["id"],))
    assert v.count() == 0


def test_two_processes_see_each_others_changes():
    """One MCP server per AI app: each keeps its own copy of the index."""
    server_a, server_b = index(), index()
    m1 = mem("orbit deploys with terraform")
    server_a.upsert(m1["id"], m1["full"])
    assert server_b.search("terraform deploys")[0]["memory_id"] == m1["id"]   # picked up new vector
    server_a.delete(m1["id"])
    assert server_b.search("terraform deploys") == []                         # and the removal


def test_many_vectors_grow_without_copying_each_time():
    v = index()
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((3000, emb.DIM)).astype(np.float32)
    v._store([(f"id{i}", "t", vecs[i]) for i in range(3000)])
    assert v.count() == 3000 and len(v._buf) >= 3000
    v._drop("id5")
    assert "id5" not in v._row and v._ids[v._row["id2999"]] == "id2999"


def test_without_model_index_is_off_and_never_downloads(monkeypatch):
    calls = []
    monkeypatch.setattr(emb, "download_model", lambda *a, **k: calls.append(1))
    v = VectorDB(config={})
    v.initialize()
    assert v.status == "unavailable" and not v.ready and v.search("anything") == []
    v.upsert("x", "some text")                        # silently skipped
    assert calls == []
    off = VectorDB(config={"semantic_search": False}, allow_download=True)
    off.initialize()
    assert off.status == "off" and calls == []


def test_server_downloads_in_background_then_indexes(monkeypatch):
    m = mem("indexed once the model arrives")
    monkeypatch.setattr(emb, "download_model", lambda config=None: None)
    monkeypatch.setattr(emb, "load", lambda config=None: WordEmbedder())
    done = []
    v = VectorDB(config={}, allow_download=True)
    v.initialize(on_ready=lambda: done.append(v.index_missing()))
    for _ in range(100):
        if done:
            break
        import time
        time.sleep(0.02)
    assert v.ready and done == [1] and v.search("model arrives")[0]["memory_id"] == m["id"]


def test_download_rejects_a_tampered_file(tmp_path, monkeypatch):
    import io

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(emb.urllib.request, "urlopen", lambda *a, **k: FakeResponse(b"not the model"))
    with pytest.raises(ValueError, match="SHA-256"):
        emb.download_model({})
    assert not emb.model_ready({})
    assert not any(p.name.endswith(".part") for p in emb.model_dir({}).iterdir())


def test_index_text_prefers_summary():
    assert index_text("A summary", "the full text") == "A summary"
    assert index_text(None, "word " * 100).count("word") == 60


def test_own_write_does_not_hide_another_process_write():
    a, b = index(), index()
    m1, m2 = mem("first written by server b"), mem("then server a writes")
    b.upsert(m1["id"], m1["full"])          # b writes first...
    a.upsert(m2["id"], m2["full"])          # ...then a, before a looked again
    assert {h["memory_id"] for h in a.search("written server", n_results=5)} == {m1["id"], m2["id"]}


def test_only_one_indexing_run_at_a_time():
    mem("a memory to index")
    v = index()
    v._indexing.acquire()               # e.g. startup indexing still running
    try:
        assert v.index_missing() == 0   # nightly run skips instead of duplicating work
    finally:
        v._indexing.release()
    assert v.index_missing() == 1
