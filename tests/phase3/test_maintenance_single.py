"""
tests/phase3/test_maintenance_single.py
0.6: one maintenance pipeline. Cold memories stay searchable by meaning, and
`scheduler_enabled: false` is respected.
"""

import asyncio
import uuid
from datetime import datetime, timezone

import pytest

import caretaker.storage.local_db as db


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "maint.db"))
    db._FTS_CACHE.clear()
    db.run_migrations()


def mem(**kw):
    now = datetime.now(timezone.utc).isoformat()
    m = {"id": str(uuid.uuid4()), "source_agent": "claude", "keywords": '["a", "b"]', "short": "a short",
         "full": "a full text", "type": "PROJECT", "subtype": None, "fact_type": "ADDITIVE", "status": "ACTIVE",
         "superseded_by": None, "importance": 0.6, "decay_score": 1.0, "temperature": "HOT",
         "retrieval_count": 0, "created_at": now, "updated_at": now, "last_used": now}
    m.update(kw)
    db.save_memory(m)
    return m


class RecordingIndex:
    def __init__(self):
        self.deleted, self.added, self.items = [], [], {}

    def delete(self, memory_id):
        self.deleted.append(memory_id)

    def get(self, memory_id):
        return self.items.get(memory_id)

    def add(self, memory_id, text, metadata=None):
        self.added.append(memory_id)

    def count(self):
        return len(self.items)


def runner(index, config=None):
    from caretaker.scheduler.nightly_maintenance import NightlyMaintenance
    return NightlyMaintenance(local_db=db, vector_db=index, config=config or {})


def test_index_sync_keeps_cold_memories_and_drops_replaced_ones():
    cold = mem(temperature="COLD")
    replaced = mem(status="OUTDATED")
    archived = mem(status="ARCHIVED")
    index = RecordingIndex()
    asyncio.run(runner(index)._task_chromadb_sync())
    assert cold["id"] not in index.deleted
    assert set(index.deleted) == {replaced["id"], archived["id"]}


def test_reindex_includes_cold_memories():
    cold = mem(temperature="COLD", short="cold but relevant")
    unsummarised = mem(short=None)
    index = RecordingIndex()
    asyncio.run(runner(index)._task_chromadb_reindex())
    assert cold["id"] in index.added
    assert unsummarised["id"] not in index.added


def test_only_one_maintenance_pipeline_exists():
    import importlib.util

    import caretaker
    import caretaker.scheduler as sched
    assert importlib.util.find_spec("caretaker.scheduler.maintenance") is None
    assert not hasattr(sched, "MaintenanceRunner") and not hasattr(caretaker, "MaintenanceRunner")


def test_server_respects_scheduler_enabled_false():
    import inspect

    from caretaker.mcp_server import server
    src = inspect.getsource(server._startup)
    assert 'get("scheduler_enabled") is False' in src
    assert "MaintenanceRunner" not in inspect.getsource(server)
