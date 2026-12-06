"""
tests/phase3/test_settings.py
0.6 Settings page: everyday settings saved safely (never secrets, never over a
broken config.json), and "Run maintenance now" with progress.
"""

import asyncio
import json
import time

import pytest
from starlette.testclient import TestClient

import caretaker.storage.local_db as db

TOKEN = "tok"
H = {"X-Caretaker-Token": TOKEN}
SECRET = "sk-ant-" + "api03-" + "Qw1Er2Ty3Ui4Op5As6Df7Gh8Jk9Lz0Xc1"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "settings.db"))
    monkeypatch.setenv("CARETAKER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CARETAKER_CONFIG", str(tmp_path / "config.json"))
    for var in ("CARETAKER_RECALL_LOG", "CARETAKER_SEMANTIC_SEARCH", "CARETAKER_MAINTENANCE_TIME", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    db._FTS_CACHE.clear()
    db.run_migrations()


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"anthropic_api_key": SECRET, "supabase_key": "service-role-secret",
                                "encrypt_key": "correct horse battery", "user_handle": "Sam"}), encoding="utf-8")
    return path


@pytest.fixture
def client():
    from caretaker.dashboard.app import create_app
    return TestClient(create_app(TOKEN, allowed_hosts=["testserver"]))


def test_settings_need_the_token(client, cfg):
    assert client.get("/api/settings").status_code == 401
    assert client.put("/api/settings", json={"recall_log": False}).status_code == 401
    assert client.post("/api/maintenance/run").status_code == 401


def test_settings_never_include_secrets(client, cfg):
    r = client.get("/api/settings", headers=H)
    d = r.json()
    for secret in (SECRET, "service-role-secret", "correct horse battery"):
        assert secret not in r.text
    assert d["anthropic_key_set"] is True
    assert d["values"]["user_handle"] == "Sam" and d["values"]["semantic_search"] is True
    assert d["values"]["recall_log_days"] == 30 and d["values"]["min_relevance"] == 0.6


def test_saving_keeps_everything_else(client, cfg, tmp_path):
    r = client.put("/api/settings", json={"recall_log": False, "min_relevance": 0.7}, headers=H).json()
    assert r["saved"] == ["min_relevance", "recall_log"] and r["restart_needed"] == []
    saved = json.loads(cfg.read_text(encoding="utf-8"))
    assert saved["recall_log"] is False and saved["min_relevance"] == 0.7
    assert saved["anthropic_api_key"] == SECRET and saved["encrypt_key"] == "correct horse battery"
    assert not list(tmp_path.glob("*.tmp"))
    r = client.put("/api/settings", json={"maintenance_time": "03:30"}, headers=H).json()
    assert r["restart_needed"] == ["maintenance_time"] and r["values"]["maintenance_time"] == "03:30"


@pytest.mark.parametrize("body", [
    {"recall_log": "no"}, {"min_relevance": 2}, {"min_relevance": True}, {"maintenance_time": "25:00"},
    {"recall_log_days": 5}, {"compression_model": "gpt-4"}, {"user_handle": "x" * 61},
    {"anthropic_api_key": "sneaky"}, {}, [],
])
def test_bad_values_are_refused(client, cfg, body):
    before = cfg.read_text(encoding="utf-8")
    assert client.put("/api/settings", json=body, headers=H).status_code == 400
    assert cfg.read_text(encoding="utf-8") == before


def test_settings_from_environment_are_locked(client, cfg, monkeypatch):
    monkeypatch.setenv("CARETAKER_RECALL_LOG", "false")
    d = client.get("/api/settings", headers=H).json()
    assert d["locked"] == {"recall_log": "CARETAKER_RECALL_LOG"} and d["values"]["recall_log"] is False
    r = client.put("/api/settings", json={"recall_log": True}, headers=H)
    assert r.status_code == 409 and "CARETAKER_RECALL_LOG" in r.json()["error"]


def test_a_broken_config_file_is_never_overwritten(client, tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"anthropic_api_key": "' + SECRET + '", oops', encoding="utf-8")
    r = client.put("/api/settings", json={"recall_log": False}, headers=H)
    assert r.status_code == 409 and "could not be read" in r.json()["error"]
    assert SECRET in path.read_text(encoding="utf-8")
    r = client.put("/api/privacy/policy", json={"contact": "flag"}, headers=H)
    assert r.status_code == 409 and SECRET in path.read_text(encoding="utf-8")


def test_settings_change_what_recall_does(client, cfg):
    from caretaker.mcp_server.tools import get_context
    client.put("/api/settings", json={"recall_log": False}, headers=H)
    get_context("anything at all")
    assert db.recall_log_page()[1] == 0            # applies right away, no restart


# ── Run maintenance now ────────────────────────────────────────────────────────

def test_run_maintenance_now_reports_progress_and_result(client, cfg):
    r = client.post("/api/maintenance/run", headers=H)
    assert r.status_code == 202 and r.json()["running"] is True
    for _ in range(200):
        m = client.get("/api/maintenance", headers=H).json()
        if not m["running"]:
            break
        time.sleep(0.05)
    assert m["running"] is False and m["error"] is None
    assert m["steps"] == 8 and m["step"] == 8 and m["result"]["elapsed_seconds"] >= 0
    assert m["last_run"] is not None                # written to maintenance.log like the nightly run


def test_only_one_run_at_a_time(client, cfg):
    from caretaker.dashboard import settings_api
    settings_api._run_lock.acquire()
    try:
        assert client.post("/api/maintenance/run", headers=H).status_code == 409
    finally:
        settings_api._run_lock.release()


def test_pipeline_reports_each_step():
    from caretaker.scheduler.nightly_maintenance import NightlyMaintenance
    seen = []
    asyncio.run(NightlyMaintenance(local_db=db, vector_db=None, config={}).run_all(
        progress=lambda step, total, label: seen.append((step, total, label))))
    assert [s for s, _, _ in seen] == list(range(1, 9)) and all(t == 8 for _, t, _ in seen)
    assert seen[0][2] == "Cooling down memories not used lately"


# ── Robustness: a database that ran an in-development migration 4 ──────────────

def test_migration_6_repairs_missing_vector_state(tmp_path):
    import sqlite3

    from caretaker.storage import schema
    from caretaker.storage.vector_db import VectorDB
    from tests.fixtures.word_embedder import WordEmbedder
    with sqlite3.connect(db.DB_PATH) as conn:          # the state found on a real dev database
        conn.execute("DROP TRIGGER memory_vectors_ad")
        conn.execute("DROP TABLE vector_state")
        conn.execute("DELETE FROM schema_version WHERE version = 6")
    with pytest.raises(sqlite3.OperationalError, match="vector_state"):
        VectorDB(config={}, embedder=WordEmbedder()).initialize()
    assert schema.migrate(db.DB_PATH) == schema.LATEST_VERSION
    index = VectorDB(config={}, embedder=WordEmbedder())
    index.initialize()                                  # works again
    assert schema.migrate(db.DB_PATH) == schema.LATEST_VERSION   # and running it twice is harmless


def test_maintenance_runs_even_if_the_search_index_cannot_open(client, cfg, monkeypatch):
    from caretaker.dashboard import api_v05
    from caretaker.storage.vector_db import VectorDB

    def broken(self, on_ready=None):
        raise RuntimeError("no such table: vector_state")

    monkeypatch.setattr(VectorDB, "initialize", broken)
    monkeypatch.setattr(api_v05, "_semantic", None)
    assert api_v05.semantic_index() is None
    client.post("/api/maintenance/run", headers=H)
    for _ in range(200):
        m = client.get("/api/maintenance", headers=H).json()
        if not m["running"]:
            break
        time.sleep(0.05)
    assert m["error"] is None and m["step"] == 8
