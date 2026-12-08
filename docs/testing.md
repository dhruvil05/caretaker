# Testing

- [Run the tests](#run-the-tests)
- [How the suite is organized](#how-the-suite-is-organized)
- [Lint](#lint)
- [Benchmark](#benchmark)
- [Docker image check](#docker-image-check)
- [Continuous integration](#continuous-integration)

## Run the tests

The suite uses pytest with pytest-asyncio (`asyncio_mode = "auto"`). Install the test tools with `uv sync`,
then from the project root:

```bash
uv run pytest
```

```bash
uv run pytest tests/phase3/test_privacy.py -k redact
```

`pyproject.toml` sets `testpaths = ["tests"]`, `pythonpath = ["src"]` (tests import the real package from
`src/`) and `addopts = "-s -v"`. CI runs the quieter `uv run pytest -q -o addopts=""`.

With coverage (pytest-cov is in the dev dependencies):

```bash
uv run pytest --cov=caretaker
```

**Tests never touch your data.** `tests/conftest.py` points `CARETAKER_DATA_DIR` at a throwaway temporary
folder before any test imports Caretaker. It reuses the real model cache, so an already-downloaded search
model isn't fetched again.

**Optional services.** The Supabase upload and restore tests in `tests/phase3/test_cloud.py` skip themselves
unless `supabase_url`, `supabase_key` and `encrypt_key` are configured. Everything else runs offline.

At the time of writing, `pytest --collect-only` finds 474 tests.

## How the suite is organized

| Folder | Covers |
|---|---|
| `tests/phase1/` | Core pipeline: capture, type classification, entity extraction, SQLite, MCP tools, retrieval |
| `tests/phase2/` | Intelligence layer: compression, conflicts, temperatures, semantic search, budgets, long messages |
| `tests/phase3/` | Everything since: CLI, cloud, dashboard, doctor, connect, Docker, hybrid search, maintenance, multi-agent, paths, privacy, projects, recall log, scale, schema, security, settings, summaries, vector index |
| `tests/fixtures/` | Shared test data and a deterministic stand-in for the embedding model, so tests never download it |

The `phaseN` names come from the project's original roadmap. Put new tests next to the closest existing
module, usually in `tests/phase3/`.

## Lint

The same check CI runs (rules in `pyproject.toml`):

```bash
uvx ruff@0.14.0 check src tests scripts
```

## Benchmark

`scripts/benchmark.py` builds throwaway databases (it never touches your data) and measures speed, how many
tokens a recall gives the AI, and recall accuracy:

- `names`: facts found by a rare name in the question
- `meaning`: facts found by meaning only

```bash
uv run python scripts/benchmark.py 1000 10000
```

```bash
uv run python scripts/benchmark.py 1000 10000 --semantic
```

The first command measures keyword search only. The second adds search by meaning. Run it before and after
any change to recall, saving or maintenance, and put both sets of numbers in the pull request.

## Docker image check

`scripts/docker_smoke.py` tests a built image end to end:

1. An MCP session over `docker run -i` with no network saves two facts and recalls one by meaning, which
   proves the built-in model works offline.
2. A second container sees the same memories through the shared volume.
3. The dashboard container answers on `127.0.0.1` with its token and offers `docker run` config.

```bash
docker build -t caretaker:ci .
```

```bash
uv run --no-project --python 3.12 --with mcp python scripts/docker_smoke.py caretaker:ci
```

`tests/phase3/test_docker.py` covers what the code does differently inside the container, without needing
Docker.

## Continuous integration

[`.github/workflows/tests.yml`](../.github/workflows/tests.yml) runs on pushes to `master` and on every pull
request:

| Job | What it does |
|---|---|
| `lint` | Ruff |
| `test` | `uv sync --locked`, then the full suite on Ubuntu, Windows and macOS (Python 3.12) |
| `core install` | Builds the wheel, installs it with no extras, and checks the CLI and imports |
| `docker image` | Builds the image, reports its size, and runs `docker_smoke.py` |

The release workflow runs the suite again before publishing; see [Deployment](deployment.md#releasing).
