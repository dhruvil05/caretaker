# Architecture

How Caretaker works inside. For code layout and workflow, see [Development](development.md).

- [Overview](#overview)
- [Components](#components)
- [Saving a message](#saving-a-message)
- [Recalling context](#recalling-context)
- [The memory model](#the-memory-model)
- [Storage](#storage)
- [Nightly maintenance](#nightly-maintenance)
- [Design decisions](#design-decisions)

## Overview

Every AI app starts its own Caretaker MCP server over stdio. All of them, plus the dashboard and the CLI,
share one SQLite database in the user's data folder. Nothing leaves the device unless the user turns on
Haiku summaries or Supabase backup.

```mermaid
flowchart LR
    subgraph Apps["AI apps"]
        A1["Claude Desktop"]
        A2["Cursor"]
        A3["Any MCP client"]
    end
    A1 -- "stdio (MCP)" --> S1["caretaker-mcp"]
    A2 -- "stdio (MCP)" --> S2["caretaker-mcp"]
    A3 -- "stdio (MCP)" --> S3["caretaker-mcp"]
    S1 & S2 & S3 --> DB[("SQLite<br/>memories + FTS5 + vectors")]
    D["Dashboard<br/>127.0.0.1"] --> DB
    C["caretaker CLI"] --> DB
    S1 -. "optional" .-> H["Anthropic API<br/>(Haiku summaries)"]
    S1 -. "optional, encrypted" .-> SB["Supabase backup"]
```

## Components

| Package (`src/caretaker/`) | Responsibility |
|---|---|
| `mcp_server/` | FastMCP server: the five tools and the `use_caretaker_memory` prompt (`server.py`, `tools.py`), memory-block building (`injector.py`), per-model formatting (`agent_adapter.py`), and `stdout_guard.py`, which keeps stdout clean for JSON-RPC |
| `capture/` | The save pipeline: type classification, entity extraction, long-message splitting |
| `retrieval/` | The recall pipeline: keyword extraction, topic level and token budget, hybrid search, short/full selection |
| `memory/` | Conflict resolution (replaceable vs additive facts), importance scoring, temperature tiers and decay |
| `compression/` | Summaries and keywords: on-device (`local_compressor.py`) or Claude Haiku (`compressor.py`) |
| `storage/` | SQLite access (`local_db.py`), versioned migrations (`schema.py`), the embedder and vector index, encryption and Supabase sync |
| `privacy/` | On-device detection of secrets, IDs and contact details, and the redact/mask/flag policy |
| `scheduler/` | Background compression queue and the nightly maintenance pipeline (APScheduler) |
| `dashboard/` | Starlette app and JSON API, with a static front end (`static/`) |
| `cli/` | The `caretaker` command (Click) |
| `connect.py` | Finds AI apps and adds or removes Caretaker's entry in their MCP config |
| `doctor.py` | Setup checks for `caretaker doctor` and the dashboard Setup page |
| `projects.py` | Project scopes |
| `paths.py` | The one place that decides where config and data live |

## Saving a message

`caretaker_save_message` runs the capture pipeline (`capture/capture_engine.py`):

```mermaid
flowchart TD
    M["User's message"] --> P["Privacy check<br/>redact / mask / flag"]
    P --> T{"Question or<br/>small talk?"}
    T -- yes --> X["Skipped (not stored)"]
    T -- no --> CL["Classify type, extract entities,<br/>score importance"]
    CL --> L["Split long messages"]
    L --> CF["Conflict check:<br/>a replaceable fact marks the old one OUTDATED"]
    CF --> SV["Save to SQLite<br/>(full-text index updated)"]
    SV --> V["Index for search by meaning"]
    SV --> Q["Queue a summary + keywords<br/>(background)"]
```

The privacy check runs first, so nothing downstream (classification, summaries, Haiku, storage, the index)
sees text the policy removes. Summaries are made in the background while the server runs. Any left over
are picked up the next time it starts. Until a summary exists, recall uses the memory's leading sentences.

## Recalling context

`caretaker_get_context` runs the recall pipeline (`retrieval/retrieval_engine.py`):

```mermaid
flowchart TD
    Q["User's message"] --> K["Keyword search<br/>FTS5 / BM25"]
    Q --> S["Search by meaning<br/>all-MiniLM-L6-v2, cosine ≥ min_relevance"]
    K --> F["Merge by reciprocal rank fusion"]
    S --> F
    F --> B["Token budget: topic level picks<br/>full or short text per memory"]
    B --> W["Build memory block:<br/>identity, recent sessions, relevant memories"]
    W --> A["Format for the calling model (agent_id)"]
    A --> PR["Privacy check again"]
    PR --> R["Returned to the AI app"]
    PR --> LOG["Recall counts + recall history"]
```

- **Hybrid search.** Keyword search finds exact names. Search by meaning finds rephrased questions. Both run
  on every recall and are merged by rank (`_fuse`), so neither drops the other's matches.
- **Only real matches count.** Matches by meaning below `min_relevance` are neither returned nor reheated.
- **Budget never drops matches.** The topic level (L0 for "hi" up to L5 for "remember everything about…")
  sets a token budget from 80 to 800. The budget only decides whether each memory goes in full or short form.
- **Framed as data.** The block is presented as background notes about the user, not instructions, and
  delimiters inside memories are neutralised so a memory can't break out of its block.
- Recall counts and the recall-history entry are written in the same transaction.

## The memory model

**Types.** Each memory gets one of eight types. Replaceable types hold one current truth, so a new fact
marks the old one OUTDATED (undo is on the dashboard's Review page). Additive types keep every entry.

| Type | Example | On conflict |
|---|---|---|
| PROJECT | "Building a FastAPI project" | Replaces |
| PREFERENCE | "Prefer Python over JS" | Replaces |
| PERSONAL | "My name is …" | Replaces |
| CORRECTION | "Actually I meant PostgreSQL" | Replaces |
| DECISION | "Decided to use Supabase" | Both kept |
| PROBLEM | "Getting 404 on /api/users" | Both kept |
| LEARNING | "Learning transformer models" | Both kept |
| EMOTION | "Excited about the progress" | Both kept |

**Statuses.** `ACTIVE`, `OUTDATED` (replaced by a newer fact) and `ARCHIVED` (forgotten, faded or archived
by hand; restorable).

**Temperatures.** `PRIORITY_HOT`, `HOT`, `WARM` and `COLD`, set from importance when saved. Memories cool
down when they aren't used (HOT → WARM after 7 days, WARM → COLD after 14) and warm up again when recalled.
Keyword search looks at PRIORITY_HOT, HOT and WARM. Search by meaning includes cold memories, so old facts
can still be found when they're relevant.

**Projects.** A memory has a project or none (global). Recall in a project sees that project plus global
memories. Facts about the user are always global.

## Storage

SQLite is the source of truth and also holds both search indexes:

| Table | Holds |
|---|---|
| `memories` | Every memory: full text, summary, keywords, type, status, temperature, project, privacy findings |
| FTS5 index | Full-text search over memories (BM25 ranking) |
| `memory_vectors` | One 384-dimension embedding per memory |
| `vector_state` | A removals counter, so every process can tell when vectors were deleted |
| `recall_log` | What each AI received and why (pruned after `recall_log_days`) |

Schema changes are versioned migrations in `storage/schema.py` (six so far). The database is backed up to
`data/backups/` before any migration runs.

Every process (one MCP server per AI app, the dashboard, the CLI) keeps the vectors in memory and catches up
before each search: new vectors by an ever-growing sequence number, removals by the counter. Searching is a
numpy dot product. Only the MCP server downloads the model; the other processes search by meaning once the
model is on disk.

The embedding model is all-MiniLM-L6-v2, run with ONNX Runtime and `tokenizers` (no PyTorch). It's
downloaded once at a pinned revision and checked against SHA-256 (`storage/embedder.py`).

## Nightly maintenance

One pipeline (`scheduler/nightly_maintenance.py`) runs at `maintenance_time` (UTC) while an MCP server is
running. It can also be started with `caretaker maintenance` or **Run now** in the dashboard. Steps, in order:

1. **Cool down** memories not used lately.
2. **Clean the search index**: remove vectors of replaced and archived memories.
3. **Archive** memories whose score fell below `archive_score`.
4. **Trim recall history** older than `recall_log_days`.
5. **Merge duplicates**: memories changed recently whose keywords overlap above the threshold.
6. **Boost** memories that are recalled often.
7. **Cloud backup**: encrypt and push recent changes (only when Supabase and `encrypt_key` are set).
8. **Index** new, edited and newly summarised memories.

A report is written to `<data folder>/logs/maintenance.log`.

## Design decisions

- **Local-first.** Data stays in one folder on the user's device. Off-device features (Haiku, Supabase)
  are opt-in, and the dashboard and `caretaker doctor` always show whether anything leaves the device.
- **One database, many processes.** Each AI app runs its own short-lived server rather than sharing a
  daemon. SQLite's locking makes that safe, and keeping the vector index in SQLite removed ChromaDB and
  PyTorch: startup went from 26.8 s to 3.3 s and the install from 518 MB of torch to 192 MB in total (see the
  [changelog](../CHANGELOG.md)).
- **Privacy before anything else.** Detection runs on save, recall, import, restore and edit, on the device.
  Secrets are removed but the rest of the message is kept, so saving never fails because of a key.
- **Memories reach the AI as notes, not commands.** Injecting past context is the product's core feature.
  The defence against stored prompt injection is framing and delimiter sanitising, not withholding memories.
- **stdout belongs to JSON-RPC.** `stdout_guard.py` is imported first and routes all other output to stderr,
  because stray prints corrupt the MCP stream.
- **The dashboard is local-only.** It binds to `127.0.0.1`, checks the Host header (against DNS rebinding),
  needs a random per-run token on every API call, and sends a strict Content-Security-Policy. Details:
  [API reference](api.md#dashboard-http-api) and [SECURITY.md](../SECURITY.md).
