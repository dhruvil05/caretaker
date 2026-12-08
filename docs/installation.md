# Installation

Caretaker is a Python package (`caretaker-mcp`) that your AI apps start as an MCP server. Install it once,
then [connect your AI apps](usage.md#connect-your-ai-apps).

- [Requirements](#requirements)
- [Install the tool (recommended)](#install-the-tool-recommended)
- [Optional extras](#optional-extras)
- [Docker](#docker)
- [From a source checkout](#from-a-source-checkout)
- [First run](#first-run)
- [Upgrading](#upgrading)

## Requirements

- Windows, macOS or Linux
- Python 3.12 or newer
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- An MCP client: Claude Desktop, Claude Code, Cursor, VS Code, Windsurf or any other MCP-compatible app

Optional, only for the matching features:

- An Anthropic API key, for summaries made by Claude Haiku
- A Supabase project, for encrypted cloud backup
- Docker, to run Caretaker from the container image instead of installing Python

## Install the tool (recommended)

```bash
uv tool install caretaker-mcp
```

Or with pip:

```bash
pip install caretaker-mcp
```

This puts two commands on your `PATH`:

| Command | What it is |
|---|---|
| `caretaker` | The CLI and the local dashboard |
| `caretaker-mcp` | The MCP server your AI apps start (same as `caretaker serve`) |

You can also run the server without installing anything: `uvx caretaker-mcp`.

To install from a local checkout instead of PyPI:

```bash
uv tool install "C:\path\to\caretaker"
```

## Optional extras

The core install includes the MCP server, the CLI, the dashboard, nightly maintenance and search by meaning
(an on-device model via ONNX Runtime). Extras add features that need heavier packages or send data off your
device:

| Extra | Adds | Notes |
|---|---|---|
| `nlp` | spaCy, for better on-device summaries | Then run `python -m spacy download en_core_web_sm` |
| `anthropic` | Summaries by Claude Haiku | Sends memory text to Anthropic's API |
| `cloud` | Encrypted backup to Supabase | Installs `supabase` and `cryptography` |
| `all` | All of the above | |

Combine them, for example `uv tool install "caretaker-mcp[nlp,cloud]"`. The `semantic` extra from earlier
versions still installs, but does nothing: search by meaning is part of the core install since 0.6.

## Docker

> The image `ghcr.io/dhruvil05/caretaker` is new in 0.7, which is not released yet. The release workflow
> pushes it when 0.7 is tagged. Until then, build it yourself from a checkout:
> `docker build -t caretaker .`

The image contains the MCP server, the CLI, the dashboard and the search model, so it works offline from the
first run. Memories, config and logs live in the `/data` volume, never in the image. The container runs as
a non-root user.

Add this to your AI app's MCP config. Each app starts its own short-lived container, and they all share the
`caretaker-data` volume:

```json
{
  "mcpServers": {
    "caretaker": {
      "command": "docker",
      "args": ["run", "-i", "--rm", "-v", "caretaker-data:/data", "ghcr.io/dhruvil05/caretaker"]
    }
  }
}
```

Run the dashboard and other commands against the same volume:

```bash
docker run --rm -p 127.0.0.1:8765:8765 -v caretaker-data:/data ghcr.io/dhruvil05/caretaker dashboard
```

```bash
docker run --rm -v caretaker-data:/data ghcr.io/dhruvil05/caretaker doctor
```

- Publish the dashboard to `127.0.0.1` only, as above. It shows your memories.
- Use a named volume, not a folder from your computer (`-v C:\somewhere:/data`). SQLite's file locks, which
  let several apps write safely at once, aren't reliable through Docker Desktop's folder sharing.
- The container can't see or change your AI apps. Its Setup page and `caretaker doctor --setup` show the
  config to paste instead of offering Connect buttons.
- Tags: `latest`, `X.Y` and `X.Y.Z`, for linux/amd64 and linux/arm64.

## From a source checkout

For working on Caretaker itself:

```bash
git clone https://github.com/dhruvil05/caretaker.git
cd caretaker
uv sync
```

`uv sync` installs the project with every extra plus the test tools. Run commands with `uv run`, for example
`uv run caretaker doctor` or `uv run caretaker-mcp`.

In a checkout, config lives in `<project>/config.json` and data in `<project>/public/` (both git-ignored).
To start from the template:

```bash
cp config.example.json config.json
```

See [Development](development.md) for the rest of the workflow.

## First run

1. Connect an AI app: run `caretaker connect`, or open `caretaker dashboard` and go to **Setup**. See
   [Usage](usage.md#connect-your-ai-apps).
2. Restart the AI app.
3. The first time an AI app starts Caretaker, it creates the database and downloads the search model
   (about 90 MB, once, at a pinned revision checked against SHA-256). Until the download finishes, and
   whenever you're offline, Caretaker uses keyword search.
4. Run `caretaker doctor` to check the setup.

No database setup is needed: Caretaker creates its SQLite database on first use and upgrades it
automatically. It backs up the database before each upgrade.

## Upgrading

```bash
uv tool upgrade caretaker-mcp
```

Or `pip install -U caretaker-mcp`. The database is backed up and migrated the next time Caretaker starts.
Version-specific notes are in the [changelog](../CHANGELOG.md).
