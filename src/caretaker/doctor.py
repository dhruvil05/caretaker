"""
caretaker/doctor.py
Setup checks shared by `caretaker doctor` and the dashboard's Setup page.
Finding and connecting AI apps lives in caretaker/connect.py.

Every check returns {id, title, status, detail, fix}; status is ok | warn | error.
"""

import json
import os
from datetime import datetime, timezone

from caretaker import paths


def _check(id_, title, status, detail, fix=""):
    return {"id": id_, "title": title, "status": status, "detail": detail, "fix": fix}


# ── Checks ─────────────────────────────────────────────────────────────────────

def run_checks() -> list:
    from caretaker.storage import local_db
    from caretaker.storage.schema import LATEST_VERSION, current_version, has_fulltext

    checks = []
    config = paths.load_config()

    # Data folder
    data_dir = paths.data_dir(config)
    writable = os.access(data_dir, os.W_OK)
    checks.append(_check("data_dir", "Data folder", "ok" if writable else "error",
                         f"{data_dir}" + ("" if writable else " is not writable"),
                         "" if writable else "Set data_dir in config.json or CARETAKER_DATA_DIR to a writable folder."))

    # Config
    cfg_path = paths.config_path()
    if not cfg_path.exists():
        checks.append(_check("config", "Config file", "ok", f"Not created yet ({cfg_path}); using defaults.",
                             "Optional: `caretaker config set user_handle \"Your Name\"`."))
    else:
        try:
            json.loads(cfg_path.read_text(encoding="utf-8"))
            checks.append(_check("config", "Config file", "ok", str(cfg_path)))
        except Exception as e:
            checks.append(_check("config", "Config file", "error", f"{cfg_path} is not valid JSON ({e}).",
                                 "Fix the JSON syntax (a missing comma or quote is the usual cause)."))

    # Database
    try:
        local_db.run_migrations()
        with local_db.get_connection() as conn:
            version = current_version(conn)
            total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            active = conn.execute("SELECT COUNT(*) FROM memories WHERE status='ACTIVE'").fetchone()[0]
            pending = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE status='ACTIVE' AND (short IS NULL OR short='')"
            ).fetchone()[0]
            flagged = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE sensitivity='flagged' AND privacy_reviewed=0"
            ).fetchone()[0]
            fts = has_fulltext(conn)
        checks.append(_check("database", "Memory database",
                             "ok" if version == LATEST_VERSION else "warn",
                             f"{active} active of {total} memories · schema v{version}"))
        checks.append(_check("fulltext", "Keyword search index", "ok" if fts else "warn",
                             "Full-text index ready" if fts else "This SQLite build has no FTS5; using slower search."))
        checks.append(_check("summaries", "Summaries", "ok" if pending < 25 else "warn",
                             f"{pending} memories waiting for a short summary",
                             "" if pending < 25 else "Summaries are made while the MCP server runs; keep it running."))
        checks.append(_check("privacy_review", "Privacy review", "ok" if not flagged else "warn",
                             f"{flagged} memories flagged for review" if flagged else "Nothing waiting for review",
                             "Open the dashboard's Privacy page to review them." if flagged else ""))
    except Exception as e:
        checks.append(_check("database", "Memory database", "error", f"Could not open the database: {e}",
                             "Check the data folder above, then run `caretaker doctor` again."))

    # Semantic search (finding memories by meaning, not only by words)
    from caretaker.storage import embedder
    if not embedder.enabled(config):
        checks.append(_check("semantic", "Search by meaning", "warn", "Off — using keyword search only.",
                             "To turn it on: `caretaker config set semantic_search true`"))
    elif embedder.model_ready(config):
        checks.append(_check("semantic", "Search by meaning", "ok", "Ready (model on this device)"))
    else:
        checks.append(_check("semantic", "Search by meaning", "warn",
                             "Model not downloaded yet — using keyword search meanwhile.",
                             "It downloads (~90 MB, once) the next time an AI app starts Caretaker; "
                             "check your internet connection if this stays."))

    # Privacy: what leaves the device
    from caretaker.compression.compressor import summary_settings
    from caretaker.privacy import data_flow
    flow = data_flow(config)
    summary_ready = summary_settings(config)["ready"]
    if flow["compression_on_device"]:
        note = "Local summaries"
        if flow["compression_provider"] == "anthropic":
            note += f" ('{flow['compression']}' is set but there is no Anthropic API key)"
        elif flow["compression_provider"] == "openai":
            note = (f"Summaries by '{flow['compression']}' on this computer" if summary_ready
                    else "Local summaries (the OpenAI-compatible provider needs a model and an https base URL)")
        checks.append(_check("compression", "Summaries stay on device", "ok", note))
    else:
        checks.append(_check("compression", "Summaries stay on device", "warn",
                             f"'{flow['compression']}' sends memory text to {flow['compression_sent_to']}",
                             "To keep everything local: `caretaker config set compression_provider local`"))
    if flow["cloud_backup"]:
        checks.append(_check("cloud", "Cloud backup", "ok", "Encrypted backup to Supabase is configured",
                             "Make sure Row Level Security is on for the memories table."))
    elif flow["cloud_missing_key"]:
        checks.append(_check("cloud", "Cloud backup", "warn", "Supabase is set but encrypt_key is missing, so backup is off",
                             "Set encrypt_key to turn on encrypted backup, or remove the Supabase settings."))
    else:
        checks.append(_check("cloud", "Cloud backup", "ok", "Off (memories only on this device)"))

    # Server activity
    log = paths.logs_dir(config) / "caretaker.log"
    if log.exists():
        when = datetime.fromtimestamp(log.stat().st_mtime, tz=timezone.utc)
        checks.append(_check("server", "MCP server", "ok", f"Last activity {when.strftime('%Y-%m-%d %H:%M UTC')}"))
    else:
        checks.append(_check("server", "MCP server", "warn", "No server activity yet.",
                             "Connect an AI app (`caretaker connect` or the dashboard's Setup page), then restart it."))

    # AI apps
    from caretaker.connect import detect
    apps = [a for a in detect() if a["state"] != "not_installed"]
    connected = [a["name"] for a in apps if a["connected"]]
    if paths.in_container():
        checks.append(_check("clients", "Connected AI apps", "ok",
                             "Running in Docker: AI apps on your computer start this image themselves.",
                             "`caretaker doctor --setup` shows the config to add to each app."))
    elif connected:
        checks.append(_check("clients", "Connected AI apps", "ok", ", ".join(connected)))
    else:
        checks.append(_check("clients", "Connected AI apps", "warn",
                             "No AI app has Caretaker connected yet." if apps else "No supported AI app found.",
                             "Run `caretaker connect`, or use the dashboard's Setup page."))
    return checks
