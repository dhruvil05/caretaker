# Changelog

## 0.7.0 — 2026-12-08

### Connect AI apps in one click
- The dashboard's **Setup** page lists the AI apps on this computer (Claude Desktop, including the Microsoft
  Store build, Claude Code, Cursor, VS Code, Windsurf) with **Connect** / **Disconnect** buttons, so nobody has
  to find and edit an MCP config file. Same from a terminal: `caretaker connect [app]`,
  `caretaker disconnect <app>`.
- Safe by design: only Caretaker's own `caretaker` entry is added or removed, other servers and settings are
  kept as they are (and disconnecting leaves the file as it was); the previous file is saved as
  `<file>.caretaker-backup` and the new one written atomically; a file that isn't plain JSON (comments, typos)
  is never changed. Claude Code is changed through its own `claude mcp` command. Copy-paste config stays
  available for every app.
- The connected entry starts this same install's own `caretaker-mcp` directly (not `uv run`, which re-syncs a
  project's venv on every start and failed on Windows while the dashboard was open) and points at the same
  config and data folder as the dashboard.

### AI apps save memories on their own
- The save tool told models to call it "after responding", which a model can't do (once it has replied, the
  turn is over), and only said "when they share something worth remembering". Claude Desktop never saved
  anything without being asked. The tools now say plainly when to call them: recall before answering; save in
  the same turn, before replying, without being asked, whenever the user says something lasting about
  themselves, with examples and what to skip. Same in the server instructions and the `use_caretaker_memory`
  prompt. Still neutral (no "mandatory"/"silently"), and memories are still notes, not instructions.
  About 135 more tokens of tool descriptions per conversation (543 → 678).

### Keys on the Settings page
- A **Keys** card sets the Anthropic API key, Supabase URL and key, and the encryption passphrase, so
  nobody has to edit config.json for them. Write-only: the page shows only "Set" (or which environment
  variable sets it), never a key, and keys are checked before they are saved. A key can be removed; the
  encryption passphrase can only be set while it is empty, since changing it would make existing backups
  unreadable.
- A config.json saved with a byte-order mark (Notepad can add one) is now read instead of being treated
  as unreadable.

### Summaries by any AI model
- Summaries can now come from any OpenAI-compatible API (OpenAI, OpenRouter, Groq, Gemini's OpenAI
  endpoint) or a model on your own computer (Ollama, LM Studio), as well as Anthropic. Settings: provider,
  base URL, model, and a write-only API key on the Settings page (`compression_provider`,
  `compression_base_url`, `compression_model`, `compression_api_key`). Older configs keep working.
- On device stays the default. Anything incomplete, unreachable (30 s timeout) or not answering in JSON
  falls back to the on-device summary. A model on this computer counts as on device; otherwise the sidebar,
  Privacy page and `caretaker doctor` name the host memory text goes to. Plain `http://` only to this computer.
- No new dependency (uses `httpx`). Replies wrapped in text, code fences or `<think>` blocks are parsed too.

### A new Overview page
- Four tiles at the top: active memories with 30-day trend, recalls in the last 30 days, the share of
  memories that have helped an AI, and what needs your attention (each item opens the right page).
- An Activity chart that switches between memories saved and recalls per day; temperature as one
  stacked bar; memory types as a donut; a memory journey with progress bars; most-recalled memories
  ranked, each opening in Memories.
- Colour: a validated categorical palette (memory types, accents) and hot-to-cold temperature colours,
  checked for colour-blind separation and contrast in light and dark; legends with counts and a table
  view for every chart, so colour is never the only cue.
- The overview request is faster (about 51 ms instead of 60 ms on 10,000 memories): counts that must read
  rows share one pass.

### Docker image
- `ghcr.io/dhruvil05/caretaker` (linux/amd64 and linux/arm64): the MCP server by default, and every
  `caretaker` command (`dashboard`, `doctor`, `config`, …). AI apps run it with
  `docker run -i --rm -v caretaker-data:/data ghcr.io/dhruvil05/caretaker`; several apps share one volume.
- The search model is built into the image (hash-checked at build time), so it works offline from the start.
  Memories, config and logs live in the `/data` volume, never in the image; it runs as a non-root user and
  installs exactly the locked dependencies (hash-checked).
- The dashboard listens on all of the container's interfaces only inside the image and tells you to publish
  it to 127.0.0.1; outside a container `--host` still refuses anything but this computer.
- In a container, the Setup page, `caretaker doctor --setup` and `caretaker connect` explain that the
  container can't change your AI apps and give the `docker run` config to add instead.
- New settings for the image: `CARETAKER_MODELS_DIR` (a read-only model folder), `CARETAKER_DASHBOARD_HOST`,
  `CARETAKER_IMAGE` / `CARETAKER_DOCKER_VOLUME` (what the Setup page tells AI apps to run).

### Development
- CI builds the image and runs it end to end (`scripts/docker_smoke.py`: offline recall by meaning over
  `docker run -i --network none`, a shared volume, the dashboard on 127.0.0.1 with its token). Tagging a
  release also pushes the image.
- Documentation split into a short README and guides under `docs/` (installation, configuration, usage,
  architecture, API, development, testing, deployment, troubleshooting).

### Fixes
- `python -m caretaker` works again (it failed with `TypeError: 'module' object is not callable`).
- DECISION memories are additive, as their stored fact type always said: a new decision no longer marks an
  earlier similar decision OUTDATED. The conflict checker and the classifier now use the same type lists,
  and a test keeps them in step.
- `config.example.json` lists only settings Caretaker reads. Keys such as `budget_levels`, `decay_rate`,
  `include_cold_in_search` and `boost_*` never had an effect and are gone; existing config files that
  still have them keep working.

## 0.6.0 — 2026-11-15

### Upgrading from 0.5
- Upgrade the package as usual (`uv tool upgrade caretaker-mcp` or `pip install -U caretaker-mcp`). The
  database is backed up and upgraded the first time Caretaker starts.
- The first time an AI app starts Caretaker it downloads the search model (~90 MB, once) and then indexes
  your existing memories in the background; recall uses keyword search until that's done.
- The old `data/chromadb/` folder in your data folder is no longer used and can be deleted.

### Search by meaning, for everyone
- **On by default, light and fast.** Semantic search is now part of the core install: the same
  all-MiniLM-L6-v2 model (identical vectors) run with ONNX Runtime instead of PyTorch, with its vectors stored
  in the SQLite database next to the memories instead of ChromaDB. No more PyTorch, ChromaDB or
  sentence-transformers: 59 fewer dependencies, and the whole install is 192 MB (torch alone was 518 MB).
  The model (~90 MB) downloads once, at a pinned revision checked against SHA-256; until then, offline, or
  with `"semantic_search": false`, Caretaker uses keyword search. `[semantic]` still installs fine.
- **Hybrid recall.** Keyword search and search by meaning now run together and are merged by rank, instead
  of the semantic results replacing the keyword ones. On the benchmark (1,000 memories): facts found by a
  rare name 23% → 100%, facts found by meaning only 40% → 70% (keyword search alone: 100% / 10%).
- **Faster.** Ready 3.3 s after start instead of 26.8 s; indexing 5.5 ms per memory instead of 83.6 ms;
  recall 72 → 45 ms at 1,000 memories, 121 ms at 10,000 (keyword-only recall: 20 / 48 ms).
- The token budget now only chooses full or short text per memory; it no longer drops matches (it used to
  keep as few as one), and hot memories can be sent in full again (the selector never saw their full text).
- Several AI apps (one server each), the dashboard and the CLI share the index safely. The dashboard's
  Preview uses the same hybrid recall as your AI apps and says why each memory was picked; a memory edited
  in the dashboard is searchable by meaning right away.
- `caretaker search` uses search by meaning again (it always fell back to keywords because of a bug).
- `caretaker doctor` shows whether search by meaning is ready. After upgrading, the old `data/chromadb/`
  folder in your data folder is no longer used and can be deleted.

### What each AI received
- **Recall history** in the dashboard (Activity → What AIs received): for every recall, the app, the time,
  the project, your question, how many tokens it got, and each memory sent with why ("by meaning", "by
  words", both, or general background). Questions go through the privacy check before they are stored.
- Kept on your device for 30 days (`recall_log_days`), cleared from the page, or switched off with
  `"recall_log": false` / `CARETAKER_RECALL_LOG=false`. Written in the same database transaction as the
  recall counts, so recall is no slower.

### Settings page
- **Settings** in the dashboard: your name, search by meaning, how closely memories must match, recall
  history and how long to keep it, where summaries are made, nightly maintenance on/off and its time. Changes
  save as you make them, and the page says when one only applies after your AI apps restart Caretaker.
  Secrets (API keys, Supabase and encryption keys) are never sent to the page; settings fixed by an
  environment variable are shown as such.
- **Run maintenance now**, with step-by-step progress and the result; last and next run in your local time.
- Saving settings never replaces a `config.json` that can't be read (it used to be overwritten with only the
  new values, losing API keys), and writes are atomic.

### Fixes
- `caretaker config set <key> false` stored the text "false" for a setting that wasn't in the config file
  yet, which then read as "on". New keys now get real true/false values, and text values written by older
  versions are read correctly (`semantic_search`, `recall_log`, `scheduler_enabled`).
- One nightly maintenance pipeline instead of two. With semantic search installed, the server used to run a
  second, older one as well, which archived stale memories as "replaced" (they showed up in Review with
  nothing replacing them). `MaintenanceRunner` is removed; `caretaker maintenance` and the nightly job run the
  same pipeline.
- Cold memories stay in the vector index, so a relevant fact that cooled down can still be found by meaning.
- `scheduler_enabled: false` now really turns nightly maintenance off.
- The context given to an AI no longer cuts preferences, "about" and recent-session lines mid-word: it uses
  each memory's summary (or its leading sentences) and ends a cut line with "…". About 5% more tokens per
  recall (484 → 511 on the benchmark), in exchange for whole thoughts instead of fragments.

### Development
- `scripts/benchmark.py` also measures semantic search (`--semantic`: startup, indexing, recall), recall
  size in tokens, and accuracy for questions that share no words with the fact.
- Lint check (ruff, bugs and dead code only) in CI; removed unused imports and variables.
- Tagging `vX.Y.Z` publishes to PyPI and creates the GitHub release automatically.
- `.gitattributes`: LF line endings on every OS.

## 0.5.0 — 2026-11-12

### Privacy
- **Sensitive-data protection, on your device.** Before text is stored, summarised, indexed or recalled:
  secrets (API keys, tokens, passwords, private keys, credentials in URLs) are removed; card numbers, IBAN,
  SSN, Aadhaar and PAN are masked (checksum-validated); email addresses and phone numbers are kept and
  flagged for review; health/beliefs/sexuality/money topics are flagged. Configurable per category, with
  custom patterns and an allowlist.
- Recall output, imports, cloud restores, dashboard edits and the background summariser are checked too.
- `caretaker privacy scan [--apply]` checks memories saved before 0.5.
- Dashboard **Privacy** page: what leaves your device, scan + apply, review queue, settings.

### Bigger memories
- Keyword search uses a SQLite full-text index (BM25) instead of loading every memory; recall accuracy on
  the benchmark went from 33% to 100% by searching the message's own words, not only extracted keywords.
- Recall only counts and reheats memories that really match (`min_relevance`), in one database transaction.
- Duplicate check compares each recently changed memory with its closest keyword neighbours (incremental by
  default, `dedup_lookback_days`), never across projects.
- Automatic replacement of outdated facts now actually works on stored memories (it silently never ran
  before), stays within a project, and records what replaced what so it can be undone.
- `scripts/benchmark.py` measures speed and accuracy at any size.

### Summaries
- Memories now get a short summary on the default install too. Before, the background summariser only
  ran when semantic search (`[semantic]`) was installed.
- Memories still waiting for a summary (the job was lost when the AI app closed, or they came from
  `caretaker import`) are picked up when the server starts.
- Until its summary exists, a memory is recalled with its leading sentences instead of being cut short
  or, for cold memories, left out. Recalled summaries are no longer cut to 80 characters.
- Fixed: a failing summary retried forever instead of three times.

### Projects
- Optional `project` on every tool, or `CARETAKER_PROJECT` per workspace. Recall in a project sees its own
  and global memories; personal facts are always global. `caretaker list --project`, dashboard switcher.

### Dashboard
- New pages: **Preview** (what an AI would receive, and why), **Review** (replaced memories with undo, unused
  memories), **Privacy**, **Setup** (health checks + copy-paste config for Claude Desktop, Cursor, VS Code,
  Windsurf, Claude Code). Bulk actions, project switcher, privacy badges.
- Redesigned layout: sidebar navigation with counts of what needs attention, project picker at the top,
  memory list and details side by side (slide-over panel on smaller screens), sub-tabs and "show more"
  instead of long pages, and long text, links and paths wrap instead of breaking the layout. Works on
  phones, tablets and desktops, in light and dark mode.
- The sidebar shows whether any data leaves the device, using the same rule as the code that sends it
  (summaries use Anthropic's API only with a model *and* an API key; cloud backup needs an encryption key).

### Setup and reliability
- `caretaker doctor [--setup]`: checks the installation, detects AI apps (including the Microsoft Store
  build of Claude Desktop) and prints config snippets. It warns when Supabase is set without an
  encryption key (backup stays off).
- The source package no longer picks up local files such as `.claude/settings.local.json`.
- Built-in MCP prompt `use_caretaker_memory`, so users don't have to write a system prompt.
- Versioned database migrations with an automatic backup before upgrading.
- WAL mode and lock timeouts so the MCP server, dashboard and CLI can use the database at the same time.
- The CLI no longer writes to ChromaDB while the server may be using it; nightly maintenance re-indexes.
- Fixed: `VectorDB.get/add/update` were missing, so nightly reindex, restore, edit and import never updated
  the search index; duplicate merging didn't know which memory was newer.

### Docs
- README is now a user guide; internals moved to `docs/DEVELOPMENT.md`. Added `SECURITY.md` and this file.

## 0.4.0

- Local dashboard (`caretaker dashboard`) with live refresh.
- New MCP tools: `caretaker_search_memories`, `caretaker_list_memories`, `caretaker_forget_memory`;
  neutral tool instructions.
- Installable package `caretaker-mcp` with `caretaker-mcp` / `caretaker serve`; per-user data folder
  (`~/.caretaker`) and settings from environment variables.
- Light core install with `semantic`, `nlp`, `anthropic`, `cloud`, `all` extras. MIT license. CI.
- Security: memories framed as notes not instructions, encryption v2 with AAD, hardened cloud restore,
  dependency upgrades.
