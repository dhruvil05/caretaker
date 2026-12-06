"""
tests/phase3/test_hybrid.py
0.6 hybrid recall: keyword matches and matches by meaning are merged instead of
the semantic results replacing the keyword ones. Plus the dashboard and doctor
side of semantic search.
"""

import json
import uuid
from datetime import datetime, timezone

import pytest
from starlette.testclient import TestClient

import caretaker.storage.local_db as db
from caretaker.retrieval import memory_selector
from caretaker.retrieval.retrieval_engine import _fuse, retrieve_context
from caretaker.storage.vector_db import VectorDB
from tests.fixtures.word_embedder import WordEmbedder

TOKEN = "tok"
H = {"X-Caretaker-Token": TOKEN}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "hybrid.db"))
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


class FakeSearcher:
    """Pretends these memories match the message by meaning."""

    def __init__(self, *memories, similarity=0.8):
        self.hits = [{**db.get_memory_by_id(m["id"]), "semantic_similarity": similarity,
                      "relevance_score": similarity} for m in memories]

    def search(self, query, n_results=10, force_include_cold=False):
        return self.hits[:n_results]


def ids(context):
    return [m["id"] for m in context["relevant"]]


# ── Fusion ─────────────────────────────────────────────────────────────────────

def test_fuse_ranks_agreement_first_and_keeps_both_kinds():
    a, b, c = {"id": "a", "semantic_similarity": 0.9}, {"id": "b"}, {"id": "c", "match_score": 0.7}
    fused = _fuse([a, b], [c, a])
    assert [m["id"] for m in fused] == ["a", "c", "b"]
    assert fused[0]["relevance_score"] > 0.9 and fused[0]["_found_by"] == ["meaning", "keywords"]
    assert fused[0]["semantic_similarity"] == 0.9                     # what each list knew survives
    assert 0.4 < fused[1]["relevance_score"] < 0.6
    assert len(_fuse([{"id": str(i)} for i in range(30)], [])) == 20


# ── Recall ─────────────────────────────────────────────────────────────────────

def test_keyword_and_meaning_matches_are_both_recalled():
    by_name = mem("Project Zylo007 stores its data in PostgreSQL")
    by_meaning = mem("I am allergic to peanuts and tree nuts")
    mem("unrelated note about the office plants")
    ctx = retrieve_context("Which database does Zylo007 use, and what food should I avoid?",
                           semantic_searcher=FakeSearcher(by_meaning), memory_selector=memory_selector)
    assert {by_name["id"], by_meaning["id"]} <= set(ids(ctx))       # 0.5 kept only the semantic one


def test_only_matches_by_meaning_warm_up():
    by_name = mem("Project Zylo007 stores its data in PostgreSQL", temperature="WARM")
    by_meaning = mem("I am allergic to peanuts", temperature="WARM")
    retrieve_context("Zylo007 database and food to avoid", semantic_searcher=FakeSearcher(by_meaning),
                     memory_selector=memory_selector)
    assert db.get_memory_by_id(by_meaning["id"])["temperature"] == "HOT"
    assert db.get_memory_by_id(by_name["id"])["temperature"] == "WARM"
    assert db.get_memory_by_id(by_name["id"])["retrieval_count"] == 1


def test_dry_run_counts_nothing():
    m = mem("Project Zylo007 stores its data in PostgreSQL")
    retrieve_context("Zylo007", semantic_searcher=FakeSearcher(m), dry_run=True)
    row = db.get_memory_by_id(m["id"])
    assert row["retrieval_count"] == 0 and row["temperature"] == "WARM"


def test_weak_meaning_matches_are_ignored():
    m = mem("completely unrelated text")
    ctx = retrieve_context("anything", semantic_searcher=FakeSearcher(m, similarity=0.55))
    assert m["id"] not in ids(ctx) or ctx["relevant"][0].get("_reason") == "background"


def test_hot_memories_can_be_sent_in_full():
    """The selector reads `full_text`; memories only had `full`, so it never sent full text."""
    from caretaker.retrieval.retrieval_engine import _fill_missing_summaries
    long = "Deploy checklist: " + "run migrations, warm caches, check dashboards; " * 6
    hot = {**db.get_memory_by_id(mem(long, temperature="PRIORITY_HOT", short="Deploy checklist")["id"]),
           "relevance_score": 1.0}
    _fill_missing_summaries([hot])
    chosen, _ = memory_selector.select_memory_forms([hot], token_budget=800)
    assert chosen[0]["selected_form"] == "FULL"


def test_memories_that_miss_the_budget_still_go_out_short():
    found = [mem(f"Zylo00{i} uses PostgreSQL for its data") for i in range(6)]
    ctx = retrieve_context("Zylo001 Zylo002 Zylo003 Zylo004 Zylo005 Zylo000",
                           semantic_searcher=FakeSearcher(*found), memory_selector=memory_selector)
    assert len(ctx["relevant"]) == 6                     # budget was ~1 memory; none dropped
    assert all(m["selected_form"] in ("SHORT", "FULL") for m in ctx["relevant"])


def test_keyword_only_install_is_unchanged():
    m = mem("Project Zylo007 stores its data in PostgreSQL")
    ctx = retrieve_context("Zylo007", memory_selector=memory_selector)
    assert ids(ctx) == [m["id"]] and "selected_form" not in ctx["relevant"][0]


# ── Dashboard ──────────────────────────────────────────────────────────────────

@pytest.fixture
def client(monkeypatch):
    from caretaker.dashboard import api_v05
    from caretaker.dashboard.app import create_app
    index = VectorDB(config={}, embedder=WordEmbedder())
    index.initialize()
    monkeypatch.setattr(api_v05, "semantic_index", lambda: index)
    return TestClient(create_app(TOKEN, allowed_hosts=["testserver"])), index


def test_preview_uses_meaning_and_explains_why(client):
    c, index = client
    m = mem("orbit deploys with terraform every friday")
    index.index_missing()
    d = c.get("/api/preview", params={"message": "how does orbit deploy"}, headers=H).json()
    assert d["memories"][0]["id"] == m["id"]
    assert d["memories"][0]["reason"] == "matches by meaning and by keywords"
    assert d["note"] == ""


def test_preview_says_when_meaning_is_not_ready(monkeypatch):
    from caretaker.dashboard import api_v05
    from caretaker.dashboard.app import create_app
    monkeypatch.setattr(api_v05, "semantic_index", lambda: None)
    mem("orbit deploys with terraform")
    d = TestClient(create_app(TOKEN, allowed_hosts=["testserver"])).get(
        "/api/preview", params={"message": "orbit"}, headers=H).json()
    assert "isn't ready yet" in d["note"] and d["memories"][0]["reason"] == "matches by keywords"


def test_edit_is_searchable_by_meaning_right_away(client):
    c, index = client
    m = mem("old text about invoices")
    index.index_missing()
    r = c.patch(f"/api/memories/{m['id']}", json={"full": "billing exports run nightly"}, headers=H).json()
    assert r["indexed"] is True
    assert index.search("billing exports")[0]["memory_id"] == m["id"]
    r = c.patch(f"/api/memories/{m['id']}", json={"importance": 0.9}, headers=H).json()
    assert r["indexed"] is None                       # text unchanged: nothing to re-index


def test_storage_reports_index_size(client):
    c, index = client
    mem("some fact")
    index.index_missing()
    assert c.get("/api/overview", headers=H).json()["storage"]["vector_index_bytes"] == 384 * 4


# ── Doctor ─────────────────────────────────────────────────────────────────────

def test_doctor_explains_search_by_meaning(tmp_path, monkeypatch):
    from caretaker.doctor import run_checks
    from caretaker.storage import embedder

    def check(config):
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return {c["id"]: c for c in run_checks()}["semantic"]

    assert "downloads" in check({})["fix"]
    assert check({"semantic_search": False})["detail"].startswith("Off")
    monkeypatch.setattr(embedder, "model_ready", lambda config=None: True)
    assert check({})["status"] == "ok"
