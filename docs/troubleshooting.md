# Troubleshooting

**Start with `caretaker doctor`**, or the dashboard's **Setup** page. It checks the data folder, config file,
database, keyword index, summaries, privacy review, search by meaning, where summaries are made, cloud
backup, recent MCP server activity and which AI apps have Caretaker configured, and says how to fix each
problem.

- [Setup and connection](#setup-and-connection)
- [Search and summaries](#search-and-summaries)
- [Cloud backup](#cloud-backup)
- [Dashboard](#dashboard)
- [Docker](#docker)
- [Known limitations](#known-limitations)

## Setup and connection

**Caretaker doesn't show up in the AI app.**

- Run `caretaker connect` to see whether it's connected, then restart the app. Most apps only read their MCP
  config at startup.
- If you edited the config by hand: Windows paths in JSON need doubled backslashes (`\\`), and the file
  must be valid JSON.
- Claude Desktop from the Microsoft Store keeps its config in `%LOCALAPPDATA%\Claude-Data\claude_*\`, not
  `%APPDATA%\Claude\`. `caretaker connect` finds both.
- Check `<data folder>/logs/caretaker.log`. Each start logs the data folder being used.

**`caretaker connect` won't change a config file.** The file isn't plain JSON (for example it has comments
or a typo). Caretaker never rewrites such a file; it prints the entry to paste instead. If a connect did go
wrong, the previous file is next to it as `<file>.caretaker-backup`.

**The AI doesn't use memory unless asked.** Turn it on per conversation with the `use_caretaker_memory`
prompt, or add the instructions from [Usage](usage.md#make-the-ai-use-memory-every-turn) to the app's custom
instructions.

**`caretaker` command not found.** After `uv tool install`, open a new terminal; run `uv tool update-shell`
if uv's tool folder isn't on your `PATH`. In a source checkout, use `uv run caretaker`.

**Memories from the wrong place.** An installed Caretaker uses `~/.caretaker`; a source checkout uses
`<project>/public/`. `CARETAKER_DATA_DIR`, `CARETAKER_CONFIG` or `data_dir` override both. `caretaker doctor`
and the dashboard's Settings page show the folder in use. See [Configuration](configuration.md#where-config-and-data-live).

## Search and summaries

**Search by meaning isn't working.** `caretaker doctor` says whether the model is on disk. It downloads
(about 90 MB) the first time an AI app starts Caretaker. If it stays missing, check your internet connection
or proxy. Until then Caretaker uses keyword search, and memories saved meanwhile are indexed automatically
once the model arrives. After upgrading from 0.5 you can delete the old `data/chromadb/` folder in your data
folder; 0.6 and later don't use it.

**Relevant memories aren't recalled.** Try the message on the dashboard's **Preview** page: it shows what an
AI would receive and why. If good matches are missed, set **How closely memories must match**
(`min_relevance`) in Settings to *Loose*. If unrelated memories appear, set it to *Strict*.

**Summaries aren't being made.** `caretaker doctor` shows how many memories are waiting. Summaries are made
in the background while an MCP server runs, and leftovers are picked up at the next start. With Haiku, check
`anthropic_api_key`. If the API fails, Caretaker falls back to the on-device summariser. Until a summary
exists, recall uses the memory's leading sentences.

**A message wasn't saved.** Questions and small talk are skipped on purpose. Secrets are removed but the rest
of the message is saved; the save confirmation says what the privacy check changed.

## Cloud backup

Run `caretaker sync` and read the error. The usual causes:

- `supabase_url` or `supabase_key` is empty or wrong.
- `encrypt_key` isn't set. Backup stays off without it.
- The `cloud` extra isn't installed: `uv tool install "caretaker-mcp[cloud]"`.

Cloud backup is optional; Caretaker works fully offline without it. Setup:
[Configuration](configuration.md#cloud-backup-supabase).

## Dashboard

**"Missing or invalid dashboard token".** Open the dashboard with the full link that `caretaker dashboard`
prints. The token changes every time the dashboard starts.

**The port is busy.** Caretaker picks a free port automatically and prints the link. Use `--port` to choose
one.

**A setting can't be changed in the dashboard.** It's set by an environment variable, which wins over the
config file. Change or remove the variable (often in the AI app's MCP `env` block).

## Docker

- **Memories don't appear in other containers.** Every container must use the same named volume
  (`-v caretaker-data:/data`). Folders from your computer (`-v C:\somewhere:/data`) aren't recommended:
  SQLite's file locks aren't reliable through Docker Desktop's folder sharing.
- **The dashboard isn't reachable.** Publish its port: `-p 127.0.0.1:8765:8765`.
- **No Connect buttons in Setup.** Expected: a container can't change your AI apps. Paste the config shown
  instead.
- **`docker pull ghcr.io/dhruvil05/caretaker` fails.** The image is published from release 0.7, which isn't
  out yet. Build it locally with `docker build -t caretaker .`.

## Known limitations

- **Sensitive-data detection is best-effort.** It uses patterns and checksums, so it misses some things and
  can't understand context.
- **Data on disk isn't encrypted** by Caretaker. Use your operating system's disk encryption. Exports and
  database backups are plain files.
- **Anything running as your user can read your memories**, including other programs and MCP servers. The
  dashboard token protects against web pages and other users, not your own processes.
- **Nightly maintenance only runs while an MCP server is running.** Otherwise run it by hand.

More on the security model in [SECURITY.md](../SECURITY.md).
