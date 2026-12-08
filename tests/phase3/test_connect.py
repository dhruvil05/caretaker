"""
tests/phase3/test_connect.py
0.7 Connect: add Caretaker to AI apps from the dashboard or CLI without
breaking them. Only the "caretaker" entry ever changes, unreadable configs are
never written, the old file is backed up, and nothing leaks other servers'
settings. Everything runs against a fake home folder.
"""

import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

import caretaker.storage.local_db as db
from caretaker import connect

TOKEN = "tok"
H = {"X-Caretaker-Token": TOKEN}
OTHER = {"command": "npx", "args": ["-y", "some-server"], "env": {"API_KEY": "other-server-secret"}}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    fake = tmp_path / "home"
    fake.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake))
    monkeypatch.setenv("APPDATA", str(fake / "AppData" / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(fake / "AppData" / "Local"))
    monkeypatch.delenv("CARETAKER_DATA_DIR", raising=False)
    monkeypatch.delenv("CARETAKER_CONFIG", raising=False)
    monkeypatch.setattr(connect.shutil, "which", lambda name: None)   # no `claude` command
    return fake


def app(app_id):
    return next(a for a in connect.apps() if a.id == app_id)


def cursor_config(home, text=None):
    (home / ".cursor").mkdir(exist_ok=True)
    path = home / ".cursor" / "mcp.json"
    if text is not None:
        path.write_bytes(text.encode("utf-8"))
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ── Finding apps ───────────────────────────────────────────────────────────────

def test_only_installed_apps_can_be_connected(home):
    states = {a["id"]: a["state"] for a in connect.detect()}
    assert set(states.values()) == {"not_installed"}
    cursor_config(home)
    assert connect.status(app("cursor"))["state"] == "not_connected"
    with pytest.raises(connect.ConnectError, match="wasn't found"):
        connect.connect("windsurf")
    with pytest.raises(KeyError):
        connect.connect("../../etc/passwd")


def test_claude_desktop_store_config_wins_on_windows(tmp_path):
    appdata, local = tmp_path / "Roaming", tmp_path / "Local"
    (appdata / "Claude").mkdir(parents=True)                       # exists, but holds no config
    store = local / "Claude-Data" / "claude_abc"
    store.mkdir(parents=True)
    (store / "claude_desktop_config.json").write_text("{}", encoding="utf-8")
    assert connect._claude_desktop_folder_windows(appdata, local) == store
    (store / "claude_desktop_config.json").unlink()
    assert connect._claude_desktop_folder_windows(appdata, local) == store   # Store build still preferred
    assert connect._claude_desktop_folder_windows(appdata, tmp_path / "none") == appdata / "Claude"


# ── Connecting and disconnecting ───────────────────────────────────────────────

def test_connect_creates_the_config_when_there_is_none(home):
    path = cursor_config(home)
    r = connect.connect("cursor")
    assert r["changed"] and r["backup"] is None and "Restart Cursor" in r["message"]
    assert read(path)["mcpServers"]["caretaker"] == connect._entry_for(app("cursor"))
    assert r["app"]["state"] == "connected"


def test_connect_keeps_everything_else_and_backs_up(home):
    original = json.dumps({"theme": "dark", "mcpServers": {"other": OTHER}}, indent=4).replace("\n", "\r\n")
    path = cursor_config(home, original)
    r = connect.connect("cursor")
    data = read(path)
    assert data["theme"] == "dark" and data["mcpServers"]["other"] == OTHER
    assert list(data["mcpServers"]) == ["other", "caretaker"]
    assert Path(r["backup"]).read_bytes() == original.encode("utf-8")
    assert b"\r\n" in path.read_bytes()                            # keeps the file's line endings
    assert not list(path.parent.glob(".*.tmp"))
    again = connect.connect("cursor")                               # already there: nothing written
    assert again["changed"] is False and "already connected" in again["message"]


def test_disconnect_removes_only_caretaker(home):
    path = cursor_config(home, json.dumps({"mcpServers": {"other": OTHER}}))
    connect.connect("cursor")
    r = connect.disconnect("cursor")
    assert r["changed"] and read(path) == {"mcpServers": {"other": OTHER}}
    assert connect.disconnect("cursor")["changed"] is False


def test_disconnect_leaves_the_file_as_it_was(home):
    path = cursor_config(home, json.dumps({"theme": "dark"}))      # had no servers section at all
    connect.connect("cursor")
    connect.disconnect("cursor")
    assert read(path) == {"theme": "dark"}


def test_an_outdated_entry_is_updated(home):
    path = cursor_config(home, json.dumps({"mcpServers": {"caretaker": {"command": "old-path"}}}))
    assert connect.connect("cursor")["changed"]
    assert read(path)["mcpServers"]["caretaker"] == connect._entry_for(app("cursor"))


@pytest.mark.parametrize("text", [
    '{\n  // my servers\n  "mcpServers": {}\n}',     # comments (allowed by VS Code, not by JSON)
    '{"mcpServers": {"a": 1},}',                     # trailing comma
    '["not", "an", "object"]',
    '{"mcpServers": ["wrong"]}',
])
def test_unreadable_configs_are_never_written(home, text):
    path = cursor_config(home, text)
    with pytest.raises(connect.ConnectError, match="won't change it"):
        connect.connect("cursor")
    assert path.read_text(encoding="utf-8") == text
    assert not path.with_name(path.name + connect.BACKUP_SUFFIX).exists()
    s = connect.status(app("cursor"))
    assert s["state"] == "unreadable" and s["can_change"] is False


def test_a_bom_and_an_empty_file_are_fine(home):
    path = cursor_config(home, "﻿" + json.dumps({"mcpServers": {}}))
    assert connect.connect("cursor")["changed"]
    path.write_text("", encoding="utf-8")
    assert connect.connect("cursor")["changed"] and "caretaker" in read(path)["mcpServers"]


def test_caretaker_under_another_name_is_left_alone(home):
    path = cursor_config(home, json.dumps({"mcpServers": {"memory": {"command": "uvx", "args": ["caretaker-mcp"]}}}))
    s = connect.status(app("cursor"))
    assert s["connected"] and s["other_name"] == "memory" and s["can_change"] is False
    with pytest.raises(connect.ConnectError, match="memory"):
        connect.connect("cursor")
    assert "caretaker" not in read(path)["mcpServers"]


def test_vscode_uses_its_own_format(home):
    app("vscode").config.parent.mkdir(parents=True)
    connect.connect("vscode")
    entry = read(app("vscode").config)["servers"]["caretaker"]
    assert entry["type"] == "stdio" and entry["command"] == connect.server_entry()["command"]


def test_entry_uses_the_same_data_folder(home, monkeypatch, tmp_path):
    monkeypatch.setenv("CARETAKER_DATA_DIR", str(tmp_path / "my data"))
    assert connect.server_entry()["env"] == {"CARETAKER_DATA_DIR": str((tmp_path / "my data").resolve())}


# ── Claude Code: through its own command ───────────────────────────────────────

def test_claude_code_is_changed_with_its_cli(home, monkeypatch):
    calls = []
    monkeypatch.setattr(connect.shutil, "which", lambda name: "/bin/claude" if name == "claude" else None)

    class Done:
        returncode, stdout, stderr = 0, "", ""

    def run(args, **kw):
        calls.append(args)
        (home / ".claude.json").write_text(json.dumps({"mcpServers": {"caretaker": {"type": "stdio", **connect.server_entry(), "env": {}}}}))
        return Done()

    monkeypatch.setattr(connect.subprocess, "run", run)
    (home / ".claude.json").write_text(json.dumps({"mcpServers": {}, "projects": {}}))
    r = connect.connect("claude-code")
    entry = connect.server_entry()
    assert calls == [["/bin/claude", "mcp", "add", "--scope", "user", "caretaker", "--", entry["command"], *entry["args"]]]
    assert r["changed"] and r["app"]["state"] == "connected"
    assert connect.connect("claude-code")["changed"] is False      # extra fields Claude Code adds don't matter
    connect.disconnect("claude-code")
    assert calls[-1] == ["/bin/claude", "mcp", "remove", "caretaker", "--scope", "user"]


def test_claude_code_without_its_cli_shows_the_command(home):
    (home / ".claude").mkdir()
    s = connect.status(app("claude-code"))
    assert s["state"] == "not_connected" and s["can_change"] is False and "claude" in s["note"]
    assert connect.snippet(app("claude-code"))["command"].startswith("claude mcp add --scope user caretaker -- ")


# ── Dashboard ──────────────────────────────────────────────────────────────────

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "connect.db"))
    monkeypatch.setenv("CARETAKER_CONFIG", str(tmp_path / "config.json"))
    db._FTS_CACHE.clear()
    db.run_migrations()
    from caretaker.dashboard.app import create_app
    return TestClient(create_app(TOKEN, allowed_hosts=["testserver"]))


def test_dashboard_connects_and_disconnects(client, home):
    path = cursor_config(home, json.dumps({"mcpServers": {"other": OTHER}}))
    assert client.post("/api/apps/cursor/connect").status_code == 401
    r = client.post("/api/apps/cursor/connect", headers=H)
    assert r.status_code == 200 and r.json()["app"]["state"] == "connected"
    assert "caretaker" in read(path)["mcpServers"]
    r = client.post("/api/apps/cursor/disconnect", headers=H)
    assert r.status_code == 200 and read(path) == {"mcpServers": {"other": OTHER}}
    assert client.post("/api/apps/nope/connect", headers=H).status_code == 404
    assert client.post("/api/apps/cursor/delete", headers=H).status_code == 404
    assert client.post("/api/apps/windsurf/connect", headers=H).status_code == 409


def test_setup_lists_apps_without_other_servers_settings(client, home):
    cursor_config(home, json.dumps({"mcpServers": {"other": OTHER}}))
    r = client.get("/api/setup", headers=H)
    assert "other-server-secret" not in r.text and '"other"' not in r.text
    apps = {a["id"]: a for a in r.json()["apps"]}
    assert apps["cursor"]["state"] == "not_connected" and apps["cursor"]["can_change"]
    assert '"caretaker"' in apps["cursor"]["snippet"] and apps["windsurf"]["state"] == "not_installed"


def test_apps_start_this_environment_directly(monkeypatch, tmp_path):
    """Not `uv run`: that re-syncs the venv on every start and fails while the dashboard has it open."""
    scripts = tmp_path / "venv" / "Scripts"
    scripts.mkdir(parents=True)
    suffix = ".exe" if connect.sys.platform == "win32" else ""
    server, cli = scripts / f"caretaker-mcp{suffix}", scripts / f"caretaker{suffix}"
    server.write_text("")
    cli.write_text("")
    monkeypatch.setattr(connect.sys, "executable", str(scripts / "python.exe"))
    assert connect.server_command() == {"command": str(server), "args": []}
    server.unlink()                                       # half-updated environment: the CLI serves too
    assert connect.server_command() == {"command": str(cli), "args": ["serve"]}
    cli.unlink()
    assert connect.server_command()["command"] not in (str(server), str(cli))
