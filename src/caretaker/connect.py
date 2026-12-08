"""
caretaker/connect.py
Find the AI apps on this computer and connect Caretaker to them (or
disconnect it), for `caretaker connect`, `caretaker doctor` and the
dashboard's Setup page.

Rules, so connecting can never break an app:
  * Only the "caretaker" entry is ever added or removed. Every other server
    and setting in the app's config stays exactly as it was.
  * A config file that can't be read (invalid JSON, comments, wrong shape)
    is never written; the user is told to add the entry by hand.
  * Before a change the previous file is saved next to it
    (<file>.caretaker-backup), and the new file is written atomically.
  * Only the known config path of a known app is used: nothing from the
    caller decides which file is written.
  * Status never returns other servers' settings, env values or keys.
  * Claude Code keeps its config in a file it rewrites while it runs, so it
    is changed through its own `claude mcp` command instead.
"""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from caretaker import paths

SERVER_NAME = "caretaker"
BACKUP_SUFFIX = ".caretaker-backup"


class ConnectError(Exception):
    """Connecting or disconnecting was refused; the message says why, for the user."""


# ── How AI apps should start this Caretaker install ────────────────────────────

DOCKER_IMAGE = "ghcr.io/dhruvil05/caretaker"
DOCKER_VOLUME = "caretaker-data"


def docker_command() -> dict:
    """How an AI app starts the Docker image: one short-lived container per app, sharing the data volume."""
    image = os.environ.get("CARETAKER_IMAGE", "").strip() or DOCKER_IMAGE
    volume = os.environ.get("CARETAKER_DOCKER_VOLUME", "").strip() or DOCKER_VOLUME
    return {"command": "docker", "args": ["run", "-i", "--rm", "-v", f"{volume}:/data", image]}


def _own_server_command() -> Optional[dict]:
    """The server of the environment running right now (a project .venv, a `uv tool` or pip install).
    Starting it directly is fastest and never changes the environment: `uv run` re-syncs the venv on
    every start, which fails on Windows while anything from that venv (the dashboard, another AI app's
    server) is running."""
    folder = Path(sys.executable).parent
    if "archive-v" in str(folder):                     # uvx's temporary environment
        return None
    suffix = ".exe" if sys.platform == "win32" else ""
    for name, args in (("caretaker-mcp", []), ("caretaker", ["serve"])):
        exe = folder / f"{name}{suffix}"
        if exe.is_file():
            return {"command": str(exe), "args": args}
    return None


def server_command() -> dict:
    """{"command": ..., "args": [...]} that starts this Caretaker install."""
    if paths.in_container():
        return docker_command()
    own = _own_server_command()
    if own:
        return own
    if paths.IS_SOURCE_CHECKOUT:
        uv = shutil.which("uv") or "uv"
        return {"command": uv, "args": ["run", "--project", str(paths.PROJECT_ROOT), "caretaker-mcp"]}
    exe = shutil.which("caretaker-mcp")
    if exe and "archive-v" not in exe:      # not uvx's temporary environment
        return {"command": exe, "args": []}
    return {"command": "uvx", "args": ["caretaker-mcp"]}


def server_entry() -> dict:
    """The MCP server entry: same command, and the same config and data folder as this process."""
    entry = server_command()
    if paths.in_container():            # the image sets its own data folder and config
        return entry
    env = {name: str(paths._expand(os.environ[name]).resolve())
           for name in (paths.CONFIG_ENV, paths.DATA_DIR_ENV) if os.environ.get(name, "").strip()}
    if env:
        entry["env"] = env
    return entry


def _entry_for(app: "App") -> dict:
    entry = {k: v for k, v in server_entry().items() if v != []}
    return {"type": "stdio", **entry} if app.key == "servers" else entry


def _same(a, b) -> bool:
    """Same server, ignoring fields an app adds itself (Claude Code stores type and an empty env)."""
    def key(s):
        return (s.get("command"), list(s.get("args") or []), dict(s.get("env") or {}))
    return isinstance(a, dict) and isinstance(b, dict) and key(a) == key(b)


def _claude_add_args(entry: dict) -> list:
    """`claude mcp add` arguments: plain words, so no shell ever has to keep JSON quotes intact."""
    env = [f"{k}={v}" for k, v in (entry.get("env") or {}).items()]
    return ["add", "--scope", "user", SERVER_NAME, *(["-e", *env] if env else []),
            "--", entry["command"], *entry.get("args", [])]


# ── The AI apps Caretaker knows ─────────────────────────────────────────────────

@dataclass(frozen=True)
class App:
    id: str
    name: str
    config: Path          # its MCP config file
    key: str              # where servers live in that file: "mcpServers" or "servers"
    home: Path            # this folder exists when the app is installed
    where: str            # where a person finds the config, for the copy-paste fallback
    cli: bool = False     # Claude Code: changed with `claude mcp`, not by editing the file


def apps() -> list:
    home = Path.home()
    appdata = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
    local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
    claude_where = "Claude Desktop → Settings → Developer → Edit Config"
    out = []
    if sys.platform == "win32":
        claude, code = _claude_desktop_folder_windows(appdata, local), appdata / "Code" / "User"
        out.append(App("claude-desktop", "Claude Desktop", claude / "claude_desktop_config.json",
                       "mcpServers", claude, claude_where))
    elif sys.platform == "darwin":
        support = home / "Library" / "Application Support"
        claude, code = support / "Claude", support / "Code" / "User"
        out.append(App("claude-desktop", "Claude Desktop", claude / "claude_desktop_config.json",
                       "mcpServers", claude, claude_where))
    else:
        claude, code = home / ".config" / "Claude", home / ".config" / "Code" / "User"
        out.append(App("claude-desktop", "Claude Desktop", claude / "claude_desktop_config.json",
                       "mcpServers", claude, claude_where))
    out += [
        App("claude-code", "Claude Code", home / ".claude.json", "mcpServers", home / ".claude",
            "Run in a terminal", cli=True),
        App("cursor", "Cursor", home / ".cursor" / "mcp.json", "mcpServers", home / ".cursor",
            "~/.cursor/mcp.json (or .cursor/mcp.json in a project)"),
        App("vscode", "VS Code", code / "mcp.json", "servers", code, "MCP: Open User Configuration (mcp.json)"),
        App("windsurf", "Windsurf", home / ".codeium" / "windsurf" / "mcp_config.json", "mcpServers",
            home / ".codeium" / "windsurf", "~/.codeium/windsurf/mcp_config.json"),
    ]
    return out


def _claude_desktop_folder_windows(appdata: Path, local: Path) -> Path:
    """The one folder Claude Desktop reads its config from. The Microsoft Store build keeps it in
    Claude-Data (older Store builds: the package's LocalCache), even when %APPDATA%\\Claude exists too."""
    candidates = [*sorted(local.glob("Claude-Data/claude_*")),
                  *sorted(local.glob("Packages/Claude_*/LocalCache/Roaming/Claude")), appdata / "Claude"]
    folders = [p for p in candidates if p.is_dir()]
    with_config = [p for p in folders if (p / "claude_desktop_config.json").is_file()]
    return (with_config or folders or [appdata / "Claude"])[0]


IN_CONTAINER_NOTE = ("Caretaker is running in Docker, so it can't see or change the AI apps on your computer. "
                     "Run `caretaker doctor --setup` (or open the dashboard's Setup page) for the config to add.")


def _find(app_id: str) -> App:
    for app in apps():
        if app.id == app_id:
            if paths.in_container():
                raise ConnectError(IN_CONTAINER_NOTE)
            return app
    raise KeyError(app_id)


# ── Reading an app's config ────────────────────────────────────────────────────

def _read(app: App) -> tuple:
    """(whole config, original text or None). Raises ConnectError if it can't be read safely."""
    if not app.config.is_file():
        return {}, None
    try:
        text = app.config.read_bytes().decode("utf-8-sig")     # bytes: keep its line endings as they are
    except UnicodeDecodeError as e:
        raise ConnectError(f"{app.name}'s config file isn't UTF-8 text, so Caretaker won't change it.") from e
    except OSError as e:
        raise ConnectError(f"{app.name}'s config file can't be opened ({e.strerror or e}).") from e
    if not text.strip():
        return {}, text
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ConnectError(f"{app.name}'s config file isn't plain JSON (it may have comments or a typo), "
                           "so Caretaker won't change it. Add the entry by hand instead.") from e
    if not isinstance(data, dict) or not isinstance(data.get(app.key, {}), dict):
        raise ConnectError(f"{app.name}'s config file has an unexpected layout, so Caretaker won't change it.")
    return data, text


def _mentions_caretaker(server) -> bool:
    if not isinstance(server, dict):
        return False
    parts = [str(server.get("command", ""))] + [str(a) for a in server.get("args", []) if isinstance(a, str)]
    return any(SERVER_NAME in p.lower() for p in parts)


def _installed(app: App) -> bool:
    if app.config.is_file() or app.home.is_dir():
        return True
    return app.cli and shutil.which("claude") is not None


def status(app: App) -> dict:
    """What the Setup page shows for one app. Never includes other servers' settings."""
    info = {"id": app.id, "name": app.name, "path": str(app.config), "where": app.where,
            "state": "not_installed", "connected": False, "other_name": None, "note": "",
            "can_change": False}
    if not _installed(app):
        return info
    try:
        data, _ = _read(app)
    except ConnectError as e:
        info.update(state="unreadable", note=str(e))
        return info
    servers = data.get(app.key) or {}
    if SERVER_NAME in servers:
        info.update(state="connected", connected=True)
    else:
        other = next((name for name, s in servers.items() if _mentions_caretaker(s)), None)
        info.update(state="connected" if other else "not_connected", connected=bool(other), other_name=other)
    if app.cli and not shutil.which("claude"):
        info["note"] = "The `claude` command wasn't found, so use the command below in a terminal."
    else:
        info["can_change"] = info["other_name"] is None
    if info["other_name"]:
        info["note"] = f"Added under the name “{info['other_name']}”; change it in {app.name} itself."
    return info


def detect() -> list:
    """Every known app, installed or not. Inside a container no host app is visible."""
    return [status(app) for app in apps()]


# ── Changing an app's config ───────────────────────────────────────────────────

def _write(app: App, data: dict, original: Optional[str]) -> Optional[str]:
    """Back up the old file, then replace it atomically. Returns the backup path."""
    app.config.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if original is not None:
        backup = app.config.with_name(app.config.name + BACKUP_SUFFIX)
        backup.write_text(original, encoding="utf-8", newline="")
    newline = "\r\n" if original and "\r\n" in original else "\n"
    tmp = app.config.with_name(f".{app.config.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline=newline)
        os.replace(tmp, app.config)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise ConnectError(f"Couldn't save {app.name}'s config ({e.strerror or e}). "
                           f"Close {app.name} and try again.") from e
    return str(backup) if backup else None


def _claude(*args) -> None:
    exe = shutil.which("claude")
    if not exe:
        raise ConnectError("The `claude` command wasn't found. Run the command shown on the Setup page instead.")
    try:
        done = subprocess.run([exe, "mcp", *args], capture_output=True, text=True, timeout=60,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ConnectError(f"`claude mcp` didn't finish ({e}).") from e
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip().splitlines()
        raise ConnectError(f"`claude mcp` failed: {detail[-1] if detail else 'no details'}")


def _result(app: App, changed: bool, message: str, backup: Optional[str] = None) -> dict:
    return {"app": status(app), "changed": changed, "backup": backup, "message": message}


def connect(app_id: str) -> dict:
    """Add (or update) Caretaker in one app. Raises KeyError for an unknown app, ConnectError if refused."""
    app = _find(app_id)
    if not _installed(app):
        raise ConnectError(f"{app.name} wasn't found on this computer.")
    data, original = _read(app)
    servers = data.get(app.key) or {}
    entry = _entry_for(app)
    if _same(servers.get(SERVER_NAME), entry):
        return _result(app, False, f"Caretaker is already connected to {app.name}.")
    other = next((n for n, s in servers.items() if n != SERVER_NAME and _mentions_caretaker(s)), None)
    if other and SERVER_NAME not in servers:
        raise ConnectError(f"{app.name} already has Caretaker under the name “{other}”.")
    restart = f"Restart {app.name} to start using Caretaker."
    if app.cli:
        if SERVER_NAME in servers:
            _claude("remove", SERVER_NAME, "--scope", "user")
        _claude(*_claude_add_args(entry))
        return _result(app, True, f"Connected. {restart}")
    data[app.key] = {**servers, SERVER_NAME: entry}
    return _result(app, True, f"Connected. {restart}", _write(app, data, original))


def disconnect(app_id: str) -> dict:
    """Remove only the "caretaker" entry from one app."""
    app = _find(app_id)
    data, original = _read(app) if _installed(app) else ({}, None)
    servers = data.get(app.key) or {}
    if SERVER_NAME not in servers:
        return _result(app, False, f"Caretaker isn't connected to {app.name}.")
    restart = f"Restart {app.name} to finish."
    if app.cli:
        _claude("remove", SERVER_NAME, "--scope", "user")
        return _result(app, True, f"Disconnected. {restart}")
    rest = {n: s for n, s in servers.items() if n != SERVER_NAME}
    if rest:
        data[app.key] = rest
    else:
        data.pop(app.key, None)     # leave the file as it was before Caretaker was added
    return _result(app, True, f"Disconnected. {restart}", _write(app, data, original))


# ── Copy-paste fallback ────────────────────────────────────────────────────────

def snippet(app: App) -> dict:
    """What to paste (or run) to add Caretaker by hand."""
    entry = _entry_for(app)
    if app.cli:
        words = ["claude", "mcp", *_claude_add_args(entry)]
        return {"command": " ".join(f'"{w}"' if " " in w else w for w in words)}
    return {"json": {app.key: {SERVER_NAME: entry}}}
