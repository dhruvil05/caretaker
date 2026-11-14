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
        self.calls = []

    def prune(self):
        self.calls.append("prune")
        return 2

    def index_missing(self):
        self.calls.append("index_missing")
        return 3

    def count(self):
        return 0


def runner(index, config=None):
    from caretaker.scheduler.nightly_maintenance import NightlyMaintenance
    return NightlyMaintenance(local_db=db, vector_db=index, config=config or {})


def test_maintenance_uses_the_index_cleanup_and_indexing():
    index = RecordingIndex()
    assert asyncio.run(runner(index)._task_index_cleanup()) == 2
    assert asyncio.run(runner(index)._task_index_update()) == 3
    assert index.calls == ["prune", "index_missing"]
    assert asyncio.run(runner(None)._task_index_update()) == 0     # no index: skipped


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
    assert 'setting_on(_config, "scheduler_enabled")' in src
    assert "MaintenanceRunner" not in inspect.getsource(server)
