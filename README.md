# Caretaker

**Persistent, local-first memory for AI agents over MCP: one memory shared by Claude, ChatGPT, Cursor and
any MCP client.**

Caretaker remembers what you tell your AI apps (who you are, what you're building, what you've decided)
and gives the relevant parts back to whichever app you talk to next. It runs on your own computer, and
nothing leaves it unless you turn that on.

## Overview

Every AI app starts a conversation knowing nothing about you, and each app has its own separate memory, if
any. Caretaker is a small MCP server that your apps share:

1. At the start of a turn, the app calls `caretaker_get_context` and gets background notes relevant to your
   message.
2. After answering, it calls `caretaker_save_message` with your own words.
3. Caretaker checks them for sensitive data, sorts them into memories and keeps them in a local SQLite
   database, ready for any connected app.

## Key features

- **One memory for every MCP app:** Claude Desktop, Claude Code, Cursor, VS Code, Windsurf and others
- **One-click connect** from the dashboard or `caretaker connect`, with no config files to edit
- **Hybrid recall:** keyword search plus on-device search by meaning, within a token budget
- **Privacy on your device:** secrets removed, ID and card numbers masked, contact details flagged, before
  anything is stored
- **Local dashboard:** browse, edit and review memories, preview what an AI will receive, see recall history
- **Projects** that keep work contexts apart
- **Self-maintaining:** facts replace outdated ones, duplicates merge, unused memories fade
- **Optional extras:** Claude Haiku summaries and encrypted Supabase backup
- **CLI** for everything, plus a Docker image (from 0.7)

## Technology stack

Python 3.12 · [FastMCP](https://github.com/jlowin/fastmcp) · SQLite (FTS5) · ONNX Runtime
(all-MiniLM-L6-v2) · Starlette + Uvicorn · Click · APScheduler · uv

## Quick start

```bash
uv tool install caretaker-mcp
```

```bash
caretaker connect
```

```bash
caretaker connect claude-desktop
```

Restart the AI app, then open the dashboard:

```bash
caretaker dashboard
```

For pip, `uvx`, Docker and source installs, see [Installation](docs/installation.md).

## Documentation

| Guide | Contents |
|---|---|
| [Installation](docs/installation.md) | Requirements, install options, extras, Docker, first run, upgrading |
| [Configuration](docs/configuration.md) | Config file and data folder, settings, environment variables, privacy rules, cloud backup |
| [Usage](docs/usage.md) | Connecting AI apps, the dashboard, projects, privacy, CLI reference |
| [Architecture](docs/architecture.md) | Components, save and recall pipelines, memory model, storage, design decisions |
| [API reference](docs/api.md) | MCP tools and prompt, the local dashboard HTTP API |
| [Development](docs/development.md) | Setup, code organization, conventions, workflow |
| [Testing](docs/testing.md) | Test suite, lint, benchmark, Docker check, CI |
| [Deployment](docs/deployment.md) | Release pipeline (PyPI, GitHub, ghcr.io), building the image, keeping an install healthy |
| [Troubleshooting](docs/troubleshooting.md) | Common problems, fixes and known limitations |

Also see the [changelog](CHANGELOG.md) and the [security policy](SECURITY.md).

## License

MIT. See [LICENSE](LICENSE).
