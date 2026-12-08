"""
tests/phase3/test_docker.py
0.7 Docker image: what the code does differently inside the container. The
image itself is built and run end to end in CI (scripts/docker_smoke.py).
"""

import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

import caretaker.storage.local_db as db
from caretaker import connect, paths
from caretaker.storage import embedder

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "tok"
H = {"X-Caretaker-Token": TOKEN}


@pytest.fixture
def container(monkeypatch, tmp_path):
    monkeypatch.setenv("CARETAKER_IN_CONTAINER", "1")
    monkeypatch.setenv("CARETAKER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CARETAKER_CONFIG", str(tmp_path / "data" / "config.json"))
    for var in ("CARETAKER_IMAGE", "CARETAKER_DOCKER_VOLUME"):
        monkeypatch.delenv(var, raising=False)


def test_not_in_a_container_by_default(monkeypatch):
    monkeypatch.delenv("CARETAKER_IN_CONTAINER", raising=False)
    assert paths.in_container() is False


def test_the_model_can_live_outside_the_data_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("CARETAKER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("CARETAKER_MODELS_DIR", raising=False)
    assert embedder.model_dir({}).parent == tmp_path / "data" / "cache" / "models"
    monkeypatch.setenv("CARETAKER_MODELS_DIR", str(tmp_path / "image-models"))
    assert embedder.model_dir({}).parent == tmp_path / "image-models"
    assert not embedder.model_ready({})


def test_ai_apps_get_a_docker_command_in_a_container(container, monkeypatch):
    entry = connect.server_entry()
    assert entry == {"command": "docker",
                     "args": ["run", "-i", "--rm", "-v", "caretaker-data:/data", "ghcr.io/dhruvil05/caretaker"]}
    monkeypatch.setenv("CARETAKER_IMAGE", "ghcr.io/dhruvil05/caretaker:0.7.0")
    monkeypatch.setenv("CARETAKER_DOCKER_VOLUME", "memories")
    assert connect.server_entry()["args"][-2:] == ["memories:/data", "ghcr.io/dhruvil05/caretaker:0.7.0"]


def test_setup_page_in_a_container(container, tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "docker.db"))
    db._FTS_CACHE.clear()
    db.run_migrations()
    from caretaker.dashboard.app import create_app
    d = TestClient(create_app(TOKEN, allowed_hosts=["testserver"])).get("/api/setup", headers=H).json()
    assert d["in_container"] is True
    cursor = json.loads(next(a for a in d["apps"] if a["id"] == "cursor")["snippet"])
    assert cursor["mcpServers"]["caretaker"]["command"] == "docker"


# ── Dashboard address ──────────────────────────────────────────────────────────

def test_dashboard_refuses_other_hosts_outside_a_container(monkeypatch):
    from caretaker.dashboard import app
    monkeypatch.delenv("CARETAKER_IN_CONTAINER", raising=False)
    monkeypatch.setattr(app.local_db, "run_migrations", lambda: pytest.fail("must refuse before starting"))
    with pytest.raises(SystemExit, match="only listens on this computer"):
        app.run_dashboard(host="0.0.0.0", open_browser=False)


def test_dashboard_in_a_container_keeps_its_port(container, monkeypatch, capsys):
    import uvicorn

    from caretaker.dashboard import app
    seen = {}
    monkeypatch.setattr(app.local_db, "run_migrations", lambda: None)
    monkeypatch.setattr(app, "_free_port", lambda *a: pytest.fail("the forwarded port must not change"))
    monkeypatch.setattr(uvicorn, "run", lambda application, **kw: seen.update(kw))
    app.run_dashboard(port=8765, host="0.0.0.0", open_browser=True)
    assert seen["host"] == "0.0.0.0" and seen["port"] == 8765
    assert "-p 127.0.0.1:8765:8765" in capsys.readouterr().out


def test_dashboard_host_comes_from_the_image(monkeypatch):
    from click.testing import CliRunner

    from caretaker.cli.main import cli
    from caretaker.dashboard import app
    seen = {}
    monkeypatch.setattr(app, "run_dashboard", lambda **kw: seen.update(kw))
    monkeypatch.setattr("caretaker.dashboard.run_dashboard", lambda **kw: seen.update(kw))
    monkeypatch.setenv("CARETAKER_DASHBOARD_HOST", "0.0.0.0")
    assert CliRunner().invoke(cli, ["dashboard", "--no-browser"]).exit_code == 0
    assert seen["host"] == "0.0.0.0"


# ── What goes into the image ───────────────────────────────────────────────────

def test_dockerignore_keeps_personal_files_out():
    lines = [x.strip() for x in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()]
    rules = [x for x in lines if x and not x.startswith("#")]
    assert rules[0] == "*"                                # allow-list: nothing goes in unless named
    assert {"!pyproject.toml", "!uv.lock", "!src/"} <= set(rules)
    for personal in ("src/**/*.db", "src/**/*.json", "src/caretaker/data/", "src/caretaker/chromadb/"):
        assert personal in rules


def test_image_runs_as_a_user_with_data_in_a_volume():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER caretaker" in text and "VOLUME /data" in text
    assert "CARETAKER_IN_CONTAINER=1" in text and "--require-hashes" in text


def test_connect_explains_itself_in_a_container(container):
    with pytest.raises(connect.ConnectError, match="running in Docker"):
        connect.connect("cursor")
    with pytest.raises(connect.ConnectError, match="doctor --setup"):
        connect.disconnect("claude-desktop")
    from caretaker.doctor import run_checks
    check = next(c for c in run_checks() if c["id"] == "clients")
    assert check["status"] == "ok" and "Docker" in check["detail"]
