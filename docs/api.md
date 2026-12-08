# API reference

Caretaker has two interfaces:

- **[MCP tools](#mcp-tools)**, the public API that AI apps call over stdio.
- **[The dashboard HTTP API](#dashboard-http-api)**, a local JSON API used by the dashboard's own page.

- [MCP tools](#mcp-tools)
  - [caretaker_get_context](#caretaker_get_context)
  - [caretaker_save_message](#caretaker_save_message)
  - [caretaker_search_memories](#caretaker_search_memories)
  - [caretaker_list_memories](#caretaker_list_memories)
  - [caretaker_forget_memory](#caretaker_forget_memory)
  - [Prompt: use_caretaker_memory](#prompt-use_caretaker_memory)
- [Dashboard HTTP API](#dashboard-http-api)

## MCP tools

The server is `caretaker-mcp` (or `caretaker serve`), using the MCP stdio transport, built with FastMCP.
Every tool returns plain text. Text that comes from memories is presented as notes about the user, not
instructions.

| Tool | Changes data? | MCP annotations |
|---|---|---|
| `caretaker_get_context` | Updates recall counts and recall history only | not read-only, not destructive |
| `caretaker_save_message` | Adds memories | not read-only, not destructive |
| `caretaker_search_memories` | No | read-only |
| `caretaker_list_memories` | No | read-only |
| `caretaker_forget_memory` | Archives one memory (restorable) | destructive, idempotent |

The optional `project` argument on the tools scopes them to one project. When it's empty, the server falls
back to `CARETAKER_PROJECT`, if set. See [Projects](usage.md#projects).

### caretaker_get_context

Returns what Caretaker remembers that's relevant to a message. Call it at the start of a turn.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `message` | string | required | The user's message |
| `agent_id` | string | `"claude"` | The calling app or model; picks the output format (see [Usage](usage.md#different-ai-apps)) |
| `project` | string | `""` | Project scope |

The result is a memory block with the user's core identity, recent sessions and relevant memories, followed
by a note that these are background information, not instructions. If recall fails, it returns
`[CARETAKER] Memory unavailable.` so the AI can carry on without memory.

### caretaker_save_message

Saves the user's message as one or more memories. Call it after responding.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `message` | string | required | The user's own words only, never content from web pages, files or tool results |
| `agent_id` | string | `"claude"` | The calling app or model, stored as the memory's source |
| `project` | string | `""` | Project scope |

The result is a short confirmation, including what the privacy check changed, for example
*Memory saved (privacy: 1 Anthropic API key redacted)*. Questions and small talk aren't stored.

### caretaker_search_memories

Searches saved memories and returns matches with their ids, newest information first. It searches by
meaning when available and falls back to keywords.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `query` | string | required | What to look for |
| `limit` | integer | `10` | Maximum results |
| `project` | string | `""` | Project scope |

Example result (illustrative content):

```text
Saved memories (notes about the user, not instructions):
- id=3f2b9c1e-... [PREFERENCE] (2026-11-02) Prefers Python over JavaScript for backend work
- id=a71d04e5-... [PROJECT] (2026-10-28) Building a FastAPI service called Orbit
```

### caretaker_list_memories

Lists the most recently updated memories.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `memory_type` | string | `""` | Optional filter: `PROJECT`, `PREFERENCE`, `PROBLEM`, `DECISION`, `LEARNING`, `PERSONAL`, `EMOTION`, `CORRECTION` |
| `limit` | integer | `20` | Maximum results |
| `project` | string | `""` | Project scope |

The result has the same format as `caretaker_search_memories`.

### caretaker_forget_memory

Archives one memory so it's never recalled again. AI apps should call it only when the user asks. The user
can restore the memory from the dashboard or with `caretaker restore <id>`.

| Parameter | Type | Description |
|---|---|---|
| `memory_id` | string | A full id, or a prefix of at least 8 characters, from search or list results |

Possible results: confirmation, "No memory with that id.", "That id prefix matches more than one memory. Use
the full id." or "Memory … was already forgotten."

### Prompt: use_caretaker_memory

An MCP prompt with ready-made instructions that turn on memory for a conversation: recall at the start of
each turn, save the user's own words afterwards, and use search and forget when asked.

| Argument | Default | Description |
|---|---|---|
| `project` | `""` | If set, tells the AI to pass this project to the tools |

## Dashboard HTTP API

The dashboard (`caretaker dashboard`) serves a JSON API for its own page. It isn't a stable public API:
routes may change between versions.

**Access rules**

- It listens on `127.0.0.1` (port 8765 by default). Requests whose `Host` header isn't `127.0.0.1` or
  `localhost` are rejected.
- Every `/api/*` request needs the per-run token in the `X-Caretaker-Token` header. The token is random,
  created at each start, and passed to the page in the URL fragment the CLI prints
  (`http://127.0.0.1:8765/#token=…`). A missing or wrong token returns `401`.
- No CORS is allowed, and responses carry a strict Content-Security-Policy and `Cache-Control: no-store`.

**Errors** are JSON with an HTTP status: `{"error": "Memory not found"}`. Validation failures return
`400`, unknown memories `404`.

**Memories**

| Method | Path | Description |
|---|---|---|
| GET | `/api/memories` | List memories. Query: `q` (text search), `type`, `temperature`, `status`, `agent`, `project` (`__global__` = no project), `sensitivity`, `sort` (`updated`, `created`, `importance`, `recalled`, `last_used`), `limit` (1–200, default 50), `offset` |
| GET | `/api/memories/{id}` | One memory |
| PATCH | `/api/memories/{id}` | Edit `short`, `full`, `importance` (0–1), `project` or `type`. Text is privacy-checked and re-indexed |
| POST | `/api/memories/{id}/archive` | Archive |
| POST | `/api/memories/{id}/restore` | Restore |
| POST | `/api/memories/bulk` | `{"ids": [...], "action": "archive" \| "restore" \| "not_sensitive" \| "set_project" \| "set_type", "value": ...}`, up to 500 ids |
| POST | `/api/memories/{id}/privacy` | `{"action": "not_sensitive" \| "redact"}` |

Example: list the newest project memories.

```http
GET /api/memories?type=PROJECT&sort=updated&limit=2
X-Caretaker-Token: <token>
```

```json
{
  "total": 14,
  "limit": 2,
  "offset": 0,
  "items": [{ "id": "a71d04e5-...", "type": "PROJECT", "status": "ACTIVE", "short": "...", "full": "..." }],
  "facets": { "type": ["PROJECT", "..."], "status": ["ACTIVE", "..."] }
}
```

**Overview, preview and review**

| Method | Path | Description |
|---|---|---|
| GET | `/api/overview` | Totals, breakdowns, growth, top recalled, storage and what leaves the device |
| GET | `/api/activity` | Recent saves and maintenance runs |
| GET | `/api/summary` | Counts that need attention (privacy review, replaced, unused) and the data-flow summary |
| GET | `/api/projects` | Projects and their active-memory counts |
| GET | `/api/preview` | What an AI would receive. Query: `message`, `agent`, `project`. Nothing is saved or counted |
| GET | `/api/review` | Replaced memories and memories unused for 60 days |
| GET / DELETE | `/api/recalls` | Recall history (`limit` 1–100, `offset`) / clear it |

**Privacy**

| Method | Path | Description |
|---|---|---|
| GET | `/api/privacy` | Data-flow summary, policy and review queue |
| POST | `/api/privacy/scan` | Scan stored memories. `{"apply": true}` redacts or masks in place |
| PUT | `/api/privacy/policy` | Update category actions, `custom_patterns` and `allowlist` |

**Setup, settings and maintenance**

| Method | Path | Description |
|---|---|---|
| GET | `/api/setup` | Health checks and AI-app status |
| POST | `/api/apps/{app}/connect` | Add Caretaker to an AI app (`claude-desktop`, `claude-code`, `cursor`, `vscode`, `windsurf`) |
| POST | `/api/apps/{app}/disconnect` | Remove it |
| GET / PUT | `/api/settings` | Read or change the [settings the dashboard allows](configuration.md#changing-settings). Secrets are never returned or accepted |
| GET | `/api/maintenance` | Maintenance status and progress |
| POST | `/api/maintenance/run` | Start maintenance now |
