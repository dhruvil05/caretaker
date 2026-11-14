"""
tests/phase3/test_recall_log.py
0.6 recall history: what each AI received, written with the recall counts,
privacy-checked, kept recall_log_days, switchable off, shown in the dashboard.
"""

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from starlette.testclient import TestClient

import caretaker.storage.local_db as db

TOKEN = "tok"
H = {"X-Caretaker-Token": TOKEN}
KEY = "sk-ant-" + "api03-" + "Qw1Er2Ty3Ui4Op5As6Df7Gh8Jk9Lz0Xc1"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "recalls.db"))
    monkeypatch.setenv("CARETAKER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CARETAKER_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.delenv("CARETAKER_PROJECT", raising=False)
    db._FTS_CACHE.clear()
    db.run_migrations()


@pytest.fixture
def config(tmp_path):
    def write(**values):
        (tmp_path / "config.json").write_text(json.dumps(values), encoding="utf-8")
    return write


def mem(full, **kw):
    now = datetime.now(timezone.utc).isoformat()
    m = {"id": str(uuid.uuid4()), "source_agent": "claude", "keywords": None, "short": None, "full": full,
         "type": "PROJECT", "subtype": None, "fact_type": "ADDITIVE", "status": "ACTIVE", "superseded_by": None,
         "importance": 0.6, "decay_score": 1.0, "temperature": "WARM", "retrieval_count": 0,
         "created_at": now, "updated_at": now, "last_used": None}
    m.update(kw)
    db.save_memory(m)
    return m


def entries(project=None):
    return db.recall_log_page(project=project)[0]


def test_recall_is_logged_with_app_question_and_memories():
    from caretaker.mcp_server.tools import get_context
    m = mem("Orbit deploys with Terraform every Friday", project="orbit")
    text = get_context(f"How does Orbit deploy? my key is {KEY}", agent_id="windsurf", project="orbit")
    [e] = entries()
    assert e["agent"] == "windsurf" and e["project"] == "orbit"
    assert KEY not in e["question"] and "How does Orbit deploy?" in e["question"]   # privacy-checked
    assert e["tokens"] == max(1, len(text) // 4)
    assert e["memories"] == [{"id": m["id"], "how": "keywords", "form": "SHORT"}]
    assert db.get_memory_by_id(m["id"])["retrieval_count"] == 1                     # still counted


def test_log_can_be_switched_off(config):
    from caretaker.mcp_server.tools import get_context
    config(recall_log=False)
    m = mem("Orbit deploys with Terraform")
    get_context("How does Orbit deploy?")
    assert entries() == []
    assert db.get_memory_by_id(m["id"])["retrieval_count"] == 1                     # counting is separate


def test_preview_and_dry_runs_are_not_logged():
    from caretaker.retrieval.retrieval_engine import retrieve_context
    mem("Orbit deploys with Terraform")
    ctx = retrieve_context("Orbit", dry_run=True)
    assert ctx["recalls"] == [] and entries() == []


def test_record_false_hands_the_counts_back():
    from caretaker.retrieval.retrieval_engine import retrieve_context
    m = mem("Orbit deploys with Terraform")
    ctx = retrieve_context("Orbit", record=False)
    assert ctx["recalls"] == [(m["id"], None)]
    assert db.get_memory_by_id(m["id"])["retrieval_count"] == 0


def test_long_questions_are_cut():
    from caretaker.mcp_server.tools import get_context
    get_context("word " * 400)
    assert len(entries()[0]["question"]) == 500


def test_retention_and_nightly_cleanup():
    from caretaker.scheduler.nightly_maintenance import NightlyMaintenance
    db.record_recalls([], log={"agent": "claude", "question": "new", "tokens": 1, "memories": []})
    with db.get_connection() as conn:
        conn.execute("INSERT INTO recall_log (at, agent, question, tokens, memories) VALUES (?, 'claude', 'old', 1, '[]')",
                     ((datetime.now(timezone.utc) - timedelta(days=40)).isoformat(),))
    assert NightlyMaintenance(local_db=db, vector_db=None, config={})._task_recall_log_cleanup() == 1
    assert [e["question"] for e in entries()] == ["new"]
    assert NightlyMaintenance(local_db=db, vector_db=None, config={"recall_log_days": 0})._task_recall_log_cleanup() == 1


def test_nightly_pipeline_runs_the_cleanup():
    from caretaker.scheduler.nightly_maintenance import NightlyMaintenance
    result = asyncio.run(NightlyMaintenance(local_db=db, vector_db=None, config={}).run_all())
    assert "recall_log_pruned" in result


# ── Dashboard ──────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    from caretaker.dashboard.app import create_app
    return TestClient(create_app(TOKEN, allowed_hosts=["testserver"]))


def test_dashboard_lists_what_each_ai_received(client):
    from caretaker.mcp_server.tools import get_context
    kept = mem("Orbit deploys with Terraform", project="orbit")
    gone = mem("Orbit staging lives on Hetzner", project="orbit")
    get_context("How does Orbit deploy to staging?", agent_id="cursor", project="orbit")
    get_context("Anything about billing?", agent_id="claude")
    with db.get_connection() as conn:
        conn.execute("DELETE FROM memories WHERE id = ?", (gone["id"],))

    assert client.get("/api/recalls").status_code == 401
    d = client.get("/api/recalls", headers=H).json()
    assert d["enabled"] is True and d["days"] == 30 and d["total"] == 2
    first, second = d["items"]
    assert first["agent"] == "claude" and second["agent"] == "cursor"               # newest first
    texts = {m["id"]: m for m in second["memories"]}
    assert texts[kept["id"]]["text"] == "Orbit deploys with Terraform"
    assert texts[gone["id"]]["status"] == "DELETED" and texts[gone["id"]]["text"] == ""

    scoped = client.get("/api/recalls", params={"project": "orbit"}, headers=H).json()
    assert scoped["total"] == 1 and scoped["items"][0]["agent"] == "cursor"
    assert client.get("/api/recalls", params={"limit": "x"}, headers=H).status_code == 400

    assert client.delete("/api/recalls", headers=H).json() == {"deleted": 2}
    assert client.get("/api/recalls", headers=H).json()["total"] == 0
    assert db.get_memory_by_id(kept["id"]) is not None                              # memories untouched


def test_dashboard_says_when_the_log_is_off(client, config):
    config(recall_log=False, recall_log_days=7)
    d = client.get("/api/recalls", headers=H).json()
    assert d["enabled"] is False and d["days"] == 7


# ── On/off settings ────────────────────────────────────────────────────────────

def test_config_set_stores_real_booleans_for_new_keys(tmp_path):
    from click.testing import CliRunner

    from caretaker.cli.main import cli
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    CliRunner().invoke(cli, ["config", "set", "recall_log", "false"])
    CliRunner().invoke(cli, ["config", "set", "user_handle", "Ada"])
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["recall_log"] is False and saved["user_handle"] == "Ada"


def test_switches_read_text_written_by_older_versions():
    from caretaker.paths import setting_on
    assert setting_on({}, "recall_log") is True
    assert setting_on({"recall_log": "false"}, "recall_log") is False
    assert setting_on({"recall_log": "Off"}, "recall_log") is False
    assert setting_on({"recall_log": "true"}, "recall_log") is True
    assert setting_on({"recall_log": False}, "recall_log") is False


def test_env_var_turns_the_log_off(monkeypatch):
    from caretaker.mcp_server.tools import get_context
    monkeypatch.setenv("CARETAKER_RECALL_LOG", "false")
    mem("Orbit deploys with Terraform")
    get_context("How does Orbit deploy?")
    assert entries() == []
