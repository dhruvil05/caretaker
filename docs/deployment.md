# Deployment

Caretaker isn't a hosted service. Each person runs it on their own computer, and their AI apps start it as
needed. "Deploying" means publishing a release (the PyPI package and the Docker image) and keeping a
personal install healthy.

- [How it runs](#how-it-runs)
- [Releasing](#releasing)
- [Building the Docker image yourself](#building-the-docker-image-yourself)
- [Keeping an install healthy](#keeping-an-install-healthy)

## How it runs

- **No server to host.** Each AI app starts `caretaker-mcp` over stdio when it needs it. Several apps can
  run at once, sharing one SQLite database.
- **Background work runs inside the MCP server**: summaries, indexing and nightly maintenance at
  `maintenance_time` (UTC). If no AI app is open at that time, run `caretaker maintenance` or use
  **Run now** in the dashboard.
- **The dashboard** is started by hand (`caretaker dashboard`) and listens on `127.0.0.1` only. Don't
  expose it on a network: it shows and edits every memory.
- **Docker:** each AI app runs a short-lived container against a shared named volume. See
  [Installation](installation.md#docker).

## Releasing

Releases are published by [`.github/workflows/release.yml`](../.github/workflows/release.yml) when a
`v*` tag is pushed.

1. Set the version in `pyproject.toml` and `src/caretaker/__init__.py`, and date the section in
   [CHANGELOG.md](../CHANGELOG.md).
2. Merge to `master` with CI green.
3. Tag and push:

   ```bash
   git tag -a v0.7.0 -m "Caretaker 0.7.0"
   ```

   ```bash
   git push origin v0.7.0
   ```

The workflow then:

| Job | What it does |
|---|---|
| `build` | Checks the tag matches the `pyproject.toml` version, runs the tests, builds the sdist and wheel, runs `twine check` |
| `publish` | Publishes to PyPI with Trusted Publishing (no token stored anywhere) |
| `github-release` | Creates the GitHub release with the built files and the matching changelog section as notes |
| `docker` | Builds `ghcr.io/dhruvil05/caretaker` for linux/amd64 and linux/arm64 and pushes tags `X.Y.Z`, `X.Y` and `latest` |

One-time setup:

- **PyPI:** on pypi.org, open the `caretaker-mcp` project → **Publishing** → add a GitHub publisher (owner
  `dhruvil05`, repository `caretaker`, workflow `release.yml`, environment `pypi`). If this is missing,
  the `publish` job fails with `invalid-publisher`. After adding it, re-run only the failed jobs
  (`gh run rerun <run-id> --failed`). The already-built files are published, and the GitHub release follows.
- **GitHub Container Registry:** after the first image push, make the package public once (your profile →
  **Packages** → `caretaker` → **Package settings** → **Change visibility**), so `docker run` works without
  logging in.

The sdist excludes local files such as databases, `public/`, `config.json` and `.env`
(`[tool.hatch.build.targets.sdist]` in `pyproject.toml`).

## Building the Docker image yourself

```bash
docker build -t caretaker .
```

How the image is built (see the [`Dockerfile`](../Dockerfile)):

- Base `python:3.12-slim-bookworm`, two stages.
- Installs exactly the locked runtime dependencies from `uv.lock`, hash-checked, with no extras.
- Downloads and SHA-256 checks the search model at build time, into `/opt/caretaker/models`.
- `.dockerignore` is an allow-list (`pyproject.toml`, `uv.lock`, `README.md`, `LICENSE`, `src/`), so no
  local memories, databases, configs or keys reach the build.
- Runs as the non-root user `caretaker` (uid 1000), with `/data` as the volume, port 8765 exposed,
  `ENTRYPOINT ["caretaker"]` and the default command `serve`.

Pass `--build-arg VERSION=…` to set the image's version label. Check a build with
[`scripts/docker_smoke.py`](testing.md#docker-image-check).

## Keeping an install healthy

| Task | How |
|---|---|
| Check the setup | `caretaker doctor`, or the dashboard's Setup page |
| Back up | `caretaker export` (JSON in `<data folder>/exports/`), or copy the data folder while no AI app is running. Optional encrypted cloud backup: [Configuration](configuration.md#cloud-backup-supabase) |
| Restore | `caretaker import <file>`, or `caretaker sync --pull` from Supabase |
| Upgrade | `uv tool upgrade caretaker-mcp`. The database is backed up to `data/backups/` and migrated on the next start |
| Logs | `<data folder>/logs/caretaker.log` (MCP server) and `maintenance.log` |
| Disk encryption | Caretaker doesn't encrypt data on disk. Use BitLocker, FileVault or LUKS |

Exports and database backups are plain files. Store or delete them accordingly.
