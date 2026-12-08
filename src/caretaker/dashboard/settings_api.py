"""
dashboard/settings_api.py — the Settings page: everyday settings and
"Run maintenance now".

Only the settings listed in SETTINGS can be read or changed here. Keys (KEYS:
API key, Supabase, the encryption passphrase) are write-only: the page can set
or remove them but their values are never sent to it. Changes
are merged into config.json atomically, and refused if config.json can't be
read (so it is never replaced by a partial file). A setting fixed by an
environment variable is shown but can't be changed here: the variable wins.
"""

import asyncio
import re
import threading
from datetime import datetime, timezone

from starlette.requests import Request
from starlette.routing import Route

from caretaker import paths

from caretaker.compression.compressor import PROVIDERS, base_url_ok, summary_settings

NOW, RESTART = "now", "restart"      # when a change takes effect

# key → (kind, default, allowed values or max length or None, takes effect)
SETTINGS = {
    "user_handle":          ("text",   "",      60,                 NOW),
    "semantic_search":      ("switch", True,    None,               RESTART),
    "min_relevance":        ("number", 0.6,     (0.5, 0.9),         NOW),
    "recall_log":           ("switch", True,    None,               NOW),
    "recall_log_days":      ("choice", 30,      (7, 30, 90, 365),   RESTART),
    "compression_provider": ("choice", "local", PROVIDERS,          RESTART),
    "compression_model":    ("text",   "",      200,                RESTART),
    "compression_base_url": ("url",    "",      None,               RESTART),
    "scheduler_enabled":    ("switch", True,    None,               RESTART),
    "maintenance_time":     ("time",   "02:00", None,               RESTART),
}
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")

# Keys are write-only: the page can set or remove one ("" removes it) but only
# ever learns where each comes from. key → pattern a new value must match.
KEYS = {
    "anthropic_api_key": re.compile(r"^sk-ant-\S{10,300}$"),
    "supabase_url":      re.compile(r"^https://\S{4,300}$"),
    "supabase_key":      re.compile(r"^\S{20,2000}$"),
    "encrypt_key":       re.compile(r"^.{12,200}$"),      # a passphrase; see storage/encrypt.py
    "compression_api_key": re.compile(r"^\S{8,2000}$"),
}
_KEY_ERRORS = {
    "anthropic_api_key": "That doesn't look like an Anthropic API key (it starts with sk-ant-)",
    "supabase_url": "The Supabase URL must start with https://",
    "supabase_key": "That doesn't look like a Supabase key",
    "encrypt_key": "The encryption passphrase must be 12 to 200 characters",
    "compression_api_key": "That doesn't look like an API key",
}


def _app():
    from caretaker.dashboard import app   # late import: app.py imports this module
    return app


def _value(config: dict, key: str):
    kind, default, _, _ = SETTINGS[key]
    if kind == "switch":
        return paths.setting_on(config, key, default)
    value = config.get(key, default)
    try:
        if kind == "number":
            return float(value)
        if kind == "choice" and isinstance(default, int):
            return int(value)
    except (TypeError, ValueError):
        return default
    return value if value is not None else default


def _locked() -> dict:
    """Settings fixed by an environment variable: key → variable name."""
    import os
    return {key: env for env, key in paths.ENV_SETTINGS.items()
            if (key in SETTINGS or key in KEYS) and os.environ.get(env, "").strip()}


def _key_sources(config: dict, locked: dict) -> dict:
    """key → where it is set: an environment variable, "file", or None. Never the value."""
    in_file = paths.read_config_file()
    sources = {}
    for key in KEYS:
        if key in locked:
            sources[key] = locked[key]
        elif str(in_file.get(key) or "").strip():
            sources[key] = "file"
        elif str(config.get(key) or "").strip():
            sources[key] = "ANTHROPIC_API_KEY"        # the only other fallback (paths.load_config)
        else:
            sources[key] = None
    return sources


def _validate_key(key: str, value, current_source):
    if not isinstance(value, str):
        raise ValueError(f"'{key}' must be text")
    value = value.strip()
    if key == "encrypt_key" and current_source:
        # Changing or removing it would leave the existing cloud backup unreadable.
        raise PermissionError("The encryption passphrase can't be changed here once it is set")
    if value and not KEYS[key].match(value):
        raise ValueError(_KEY_ERRORS[key])
    return value


def _validate(key: str, value):
    """The value to store, or raise ValueError with a message for the page."""
    kind, _, allowed, _ = SETTINGS[key]
    if kind == "switch":
        if not isinstance(value, bool):
            raise ValueError(f"'{key}' must be true or false")
        return value
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not allowed[0] <= value <= allowed[1]:
            raise ValueError(f"'{key}' must be a number from {allowed[0]} to {allowed[1]}")
        return round(float(value), 2)
    if kind == "choice":
        if value not in allowed:
            raise ValueError(f"'{key}' must be one of {list(allowed)}")
        return value
    if kind == "time":
        if not isinstance(value, str) or not _TIME.match(value):
            raise ValueError(f"'{key}' must be a time like 02:00")
        return value
    if kind == "url":
        value = value.strip().rstrip("/") if isinstance(value, str) else None
        if value is None or (value and not base_url_ok(value)) or len(value or "") > 300:
            raise ValueError("The base URL must start with https:// (http:// only for this computer, like Ollama)")
        return value
    if not isinstance(value, str) or len(value) > allowed:
        raise ValueError(f"'{key}' must be text up to {allowed} characters")
    return value.strip()


def _payload() -> dict:
    from caretaker.storage import embedder
    config = paths.load_config()
    locked = _locked()
    summary = summary_settings(config)
    values = {key: _value(config, key) for key in SETTINGS}
    # Older configs only have compression_model ("local" or an Anthropic model): show what it means.
    values.update(compression_provider=summary["provider"], compression_model=summary["model"])
    return {
        "values": values,
        "summaries": {k: summary[k] for k in ("ready", "on_device", "sent_to")},
        "applies": {key: spec[3] for key, spec in SETTINGS.items()},
        "locked": locked,
        "keys": _key_sources(config, locked),
        "search_model_ready": embedder.model_ready(config),
        "data_dir": str(paths.data_dir(config)),
        "config_file": str(paths.config_path()),
        "maintenance": _maintenance_state(config),
    }


async def get_settings(request: Request):
    return _app()._json(_payload())


async def put_settings(request: Request):
    try:
        body = await request.json()
    except Exception:
        return _app()._error("Body must be JSON", 400)
    if not isinstance(body, dict) or not body:
        return _app()._error("Send the settings to change as a JSON object", 400)
    unknown = sorted(set(body) - set(SETTINGS) - set(KEYS))
    if unknown:
        return _app()._error(f"Unknown settings: {unknown}", 400)
    locked = _locked()
    sources = _key_sources(paths.load_config(), locked) if set(body) & set(KEYS) else {}
    changes = {}
    for key, value in body.items():
        if key in locked:
            return _app()._error(f"'{key}' is set by {locked[key]}; change it there", 409)
        try:
            changes[key] = _validate_key(key, value, sources[key]) if key in KEYS else _validate(key, value)
        except PermissionError as e:
            return _app()._error(str(e), 409)
        except ValueError as e:
            return _app()._error(str(e), 400)
    try:
        paths.update_config_file(changes)
    except paths.ConfigUnreadable as e:
        return _app()._error(str(e), 409)
    payload = _payload()
    payload["saved"] = sorted(changes)
    payload["restart_needed"] = sorted(k for k in changes if k in KEYS or SETTINGS[k][3] == RESTART)
    return _app()._json(payload)


# ── Run maintenance now ────────────────────────────────────────────────────────

_run_lock = threading.Lock()
_run = {"running": False, "step": 0, "steps": 0, "label": "", "started_at": None,
        "finished_at": None, "result": None, "error": None}


def _maintenance_state(config: dict) -> dict:
    runs = _app()._parse_maintenance_log(paths.logs_dir(config) / "maintenance.log", limit=1)
    return {**_run, "last_run": runs[0] if runs else None, "next_run": _app()._next_maintenance(config)}


def _run_maintenance():
    from caretaker.dashboard.api_v05 import semantic_index
    from caretaker.scheduler.nightly_maintenance import NightlyMaintenance
    from caretaker.storage import local_db

    def progress(step, steps, label):
        _run.update(step=step, steps=steps, label=label)

    try:
        runner = NightlyMaintenance(local_db=local_db, vector_db=semantic_index(), config=paths.load_config())
        result = asyncio.run(runner.run_all(progress=progress))
        _run.update(result={k: v for k, v in result.items() if isinstance(v, (int, float, str))})
    except Exception as e:
        _run.update(error=str(e))
    finally:
        _run.update(running=False, finished_at=datetime.now(timezone.utc).isoformat())
        _run_lock.release()


async def run_maintenance(request: Request):
    if not _run_lock.acquire(blocking=False):
        return _app()._error("Maintenance is already running", 409)
    _run.update(running=True, step=0, steps=0, label="Starting", result=None, error=None,
                started_at=datetime.now(timezone.utc).isoformat(), finished_at=None)
    threading.Thread(target=_run_maintenance, name="caretaker-maintenance-now", daemon=True).start()
    return _app()._json(_maintenance_state(paths.load_config()), 202)


async def maintenance_status(request: Request):
    return _app()._json(_maintenance_state(paths.load_config()))


def routes():
    return [
        Route("/api/settings", get_settings, methods=["GET"]),
        Route("/api/settings", put_settings, methods=["PUT"]),
        Route("/api/maintenance", maintenance_status, methods=["GET"]),
        Route("/api/maintenance/run", run_maintenance, methods=["POST"]),
    ]
