# Development

How to work on Caretaker. For how it works inside, see [Architecture](architecture.md).

- [Set up](#set-up)
- [Run it locally](#run-it-locally)
- [Code organization](#code-organization)
- [Conventions](#conventions)
- [Workflow](#workflow)

## Set up

You need Python 3.12+ and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/dhruvil05/caretaker.git
cd caretaker
uv sync
```

`uv sync` creates `.venv` with the project, every extra (`nlp`, `anthropic`, `cloud`) and the test tools
(`pytest`, `pytest-asyncio`, `pytest-cov`), at the versions locked in `uv.lock`.

A checkout keeps its config in `<project>/config.json` and its data in `<project>/public/`, both
git-ignored, so development never touches an installed Caretaker's `~/.caretaker`. Start from the template
if you want non-default settings:

```bash
cp config.example.json config.json
```

## Run it locally

| What | Command |
|---|---|
| MCP server (stdio) | `uv run caretaker-mcp` |
| Dashboard | `uv run caretaker dashboard` |
| Any CLI command | `uv run caretaker <command>` |
| Setup check | `uv run caretaker doctor` |

To try the checkout from a real AI app, run `uv run caretaker connect <app>`. It writes an entry that runs
`uv run --project <checkout> caretaker-mcp`. The server logs to stderr and to `public/logs/caretaker.log`.

`python -m caretaker` runs the same CLI as the `caretaker` command.

## Code organization

The package uses the `src/` layout and is built with hatchling.

```text
caretaker/
├── src/caretaker/
│   ├── paths.py              Where config and data live (data_dir, db, logs, exports, cache)
│   ├── connect.py            Finds AI apps; adds or removes Caretaker's MCP entry
│   ├── doctor.py             Setup checks (CLI `doctor`, dashboard Setup page)
│   ├── projects.py           Project scopes
│   ├── mcp_server/
│   │   ├── server.py         FastMCP entry point: tools, prompt, startup (imports stdout_guard first)
│   │   ├── stdout_guard.py   Routes all output to stderr to keep JSON-RPC clean
│   │   ├── tools.py          Tool implementations (get_context, save_message, search, list, forget)
│   │   ├── injector.py       Builds the memory block
│   │   └── agent_adapter.py  Formats the block per model (agent_id)
│   ├── capture/              Save pipeline: classify, extract entities, split long messages
│   ├── retrieval/            Recall pipeline: keywords, topic level, budget, hybrid search, short/full
│   ├── memory/               Conflicts, importance, temperatures and decay
│   ├── compression/          Summaries: on-device or Claude Haiku
│   ├── privacy/              Detectors, redact/mask/flag policy, stored-data scan
│   ├── storage/
│   │   ├── local_db.py       SQLite access (source of truth)
│   │   ├── schema.py         Versioned migrations; backs up the database first
│   │   ├── embedder.py       all-MiniLM-L6-v2 via ONNX Runtime: pinned, hash-checked download
│   │   ├── vector_db.py      Vectors in SQLite, numpy search shared across processes
│   │   ├── encrypt.py        AES-256-GCM for cloud backup
│   │   └── cloud_sync.py     Supabase push and restore
│   ├── scheduler/            Background compression queue, nightly maintenance
│   ├── dashboard/
│   │   ├── app.py            Starlette app, security middleware, memory endpoints
│   │   ├── api_v05.py        Preview, privacy, review, bulk, projects, setup, apps, recall history
│   │   ├── settings_api.py   Settings allow-list and "Run maintenance now"
│   │   └── static/           index.html, app.js, app.css (no external requests)
│   └── cli/
│       ├── main.py           Click entry point (`caretaker`)
│       ├── formatters.py     Terminal formatting
│       └── commands/         One module per command
├── tests/                    pytest suite (see testing.md)
├── scripts/
│   ├── benchmark.py          Speed and recall accuracy at 1k / 10k / … memories
│   └── docker_smoke.py       End-to-end check of the Docker image
├── Dockerfile, .dockerignore The container image
├── .github/workflows/        tests.yml (CI), release.yml (tag → PyPI, GitHub release, ghcr.io)
├── config.example.json       Config template
└── pyproject.toml            Metadata, dependencies, extras, pytest and ruff settings
```

## Conventions

- **Lint.** CI runs `uvx ruff@0.14.0 check src tests scripts`. The rules (in `pyproject.toml`) catch real
  bugs and dead code only (`F`, `E9`, `B006`, `B008`), not style. Line length is 100.
- **Never write to stdout in server code.** stdout carries the MCP JSON-RPC stream. Use `logging`;
  `stdout_guard.py` routes it to stderr.
- **Privacy first.** Any new path that stores, indexes, sends or shows memory text must go through
  `caretaker.privacy.protect`.
- **Keep the core install light.** Heavy or off-device features go behind an extra in `pyproject.toml`.
  CI checks that the package imports and the CLI starts with no extras.
- **Measure changes to recall, saving or maintenance.** Run `scripts/benchmark.py` before and after, and
  put the numbers in the pull request (see [Testing](testing.md#benchmark)).
- **Tests for new behaviour.** Add or update tests under `tests/` with every change.
- **Changelog.** Add user-facing changes to the `Unreleased` section of [CHANGELOG.md](../CHANGELOG.md).
- **Schema changes** are new numbered migrations in `storage/schema.py`. Never edit a released one.

## Workflow

- Branch from `master`. Branch names in this repository follow `feature/…`, `fix/…` and `release/X.Y`.
- Open a pull request to `master`. CI ([`tests.yml`](../.github/workflows/tests.yml)) runs lint, the test
  suite on Ubuntu, Windows and macOS, the no-extras install check and the Docker image build and smoke test.
- Merge with CI green.
- Releases are cut by tagging `master`. See [Deployment](deployment.md#releasing).
- Report security issues privately, as described in [SECURITY.md](../SECURITY.md).
