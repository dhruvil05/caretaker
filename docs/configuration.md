# Configuration

Caretaker works without any configuration. Everything below is optional.

- [Where config and data live](#where-config-and-data-live)
- [Changing settings](#changing-settings)
- [Settings](#settings)
- [Environment variables](#environment-variables)
- [Privacy rules](#privacy-rules)
- [Cloud backup (Supabase)](#cloud-backup-supabase)
- [Summaries by an AI model](#summaries-by-an-ai-model)

## Where config and data live

| How you run Caretaker | Config file | Data folder |
|---|---|---|
| Installed (`uv tool install`, `uvx`, `pip`) | `~/.caretaker/config.json` | `~/.caretaker/` |
| From a source checkout | `<project>/config.json` | `<project>/public/` |
| Docker image | `/data/config.json` | `/data` (the volume) |

The data folder holds everything Caretaker stores:

```text
<data folder>/
  data/caretaker.db   SQLite: memories and their search index
  data/backups/       database copies made before each upgrade
  logs/               caretaker.log (MCP server), maintenance.log
  exports/            default location for `caretaker export`
  cache/models/       the search-by-meaning model (~90 MB, downloaded once)
```

To use other locations:

- `CARETAKER_CONFIG` points to a different config file.
- `CARETAKER_DATA_DIR` sets the data folder. It takes priority over `data_dir` in the config file.
- `data_dir` in the config file can be absolute, or relative to the config file's folder.

Changing the location doesn't move existing data. Copy the old folder over if you want to keep it.

## Changing settings

Pick whichever is easiest. All three write the same config file.

- **Dashboard:** `caretaker dashboard` → **Settings** covers the everyday settings. It never shows or
  changes secrets such as API keys. A setting fixed by an environment variable is shown but locked.
- **CLI:**

  ```bash
  caretaker config set user_handle "Your Name"
  ```

  `caretaker config show` lists every value and `caretaker config get <key>` shows one. `set` creates the
  config file if needed and converts values to the right type.
- **By hand:** edit `config.json`. `config.example.json` in the repository is a starting template.

Environment variables override the file. They're handy in an AI app's MCP config `env` block.

The dashboard's **Settings** page changes the everyday settings and sets the keys (`anthropic_api_key`,
`compression_api_key`, `supabase_url`, `supabase_key`, `encrypt_key`). Keys are write-only there: the page shows only whether each
is set. It sets `encrypt_key` only while it is empty; to change it, edit the file.

## Settings

Settings the code reads, with their defaults:

| Key | Default | What it does |
|---|---|---|
| `user_handle` | `""` | Your name, shown to AI apps as part of your identity |
| `semantic_search` | `true` | Find memories by meaning as well as by words. `false` = keywords only |
| `min_relevance` | `0.6` | How close a match by meaning must be to be recalled (dashboard range 0.5–0.9) |
| `recall_log` | `true` | Keep a history of what each AI received (dashboard → Activity) |
| `recall_log_days` | `30` | Days to keep that history (dashboard choices: 7, 30, 90, 365) |
| `compression_provider` | `"local"` | Where summaries are made: `local` (on this device), `anthropic` or `openai` (any OpenAI-compatible API); see [below](#summaries-by-an-ai-model) |
| `compression_model` | `""` | The model for that provider (`anthropic`: empty means Claude Haiku) |
| `compression_base_url` | `""` | For `openai`: the API's base URL, e.g. `https://api.openai.com/v1` or `http://localhost:11434/v1` |
| `compression_api_key` | `""` | For `openai`; not needed for Ollama or LM Studio |
| `anthropic_api_key` | `""` | For `anthropic` |
| `scheduler_enabled` | `true` | Run nightly maintenance while the MCP server is running |
| `maintenance_time` | `"02:00"` | Time of the nightly run, `HH:MM` in UTC |
| `supabase_url`, `supabase_key`, `encrypt_key` | `""` | Encrypted cloud backup; see [below](#cloud-backup-supabase) |
| `data_dir` | `""` | Data folder; empty means the default above |
| `privacy` | built-in rules | Sensitive-data rules; see [below](#privacy-rules) |
| `archive_score` | `0.2` | Nightly maintenance archives memories whose score falls below this |
| `dedup_keyword_overlap_threshold` | `0.70` | Keyword overlap above which two memories count as duplicates |
| `dedup_lookback_days` | `2` | Deduplication only looks at memories changed in this many days |

Token budgets, decay timings and boost amounts are built in and can't be configured. Config files from
older versions may still list keys for them (`budget_levels`, `decay_rate`, `boost_*` and others). Caretaker
ignores those keys, and they're safe to delete.

## Environment variables

Each of these overrides the matching setting in the config file:

| Variable | Setting |
|---|---|
| `CARETAKER_USER_HANDLE` | `user_handle` |
| `CARETAKER_SEMANTIC_SEARCH` | `semantic_search` |
| `CARETAKER_RECALL_LOG` | `recall_log` |
| `CARETAKER_COMPRESSION_PROVIDER`, `CARETAKER_COMPRESSION_MODEL`, `CARETAKER_COMPRESSION_BASE_URL`, `CARETAKER_COMPRESSION_API_KEY` | Summaries |
| `CARETAKER_ANTHROPIC_API_KEY` | `anthropic_api_key` (`ANTHROPIC_API_KEY` is used if neither is set) |
| `CARETAKER_SUPABASE_URL`, `CARETAKER_SUPABASE_KEY`, `CARETAKER_ENCRYPT_KEY` | Cloud backup |
| `CARETAKER_MAINTENANCE_TIME`, `CARETAKER_SCHEDULER_ENABLED` | Nightly maintenance |

Other variables:

| Variable | What it does |
|---|---|
| `CARETAKER_CONFIG` | Path to the config file |
| `CARETAKER_DATA_DIR` | Path to the data folder |
| `CARETAKER_PROJECT` | Default project for this MCP server; see [Projects](usage.md#projects) |
| `CARETAKER_DASHBOARD_HOST` | Address the dashboard listens on (same as `--host`) |
| `CARETAKER_MODELS_DIR` | A read-only folder that already holds the search model |
| `CARETAKER_IMAGE`, `CARETAKER_DOCKER_VOLUME` | Image and volume the Setup page tells AI apps to run in Docker (defaults `ghcr.io/dhruvil05/caretaker`, `caretaker-data`) |

The Docker image presets `CARETAKER_IN_CONTAINER=1`, `CARETAKER_DATA_DIR=/data`,
`CARETAKER_CONFIG=/data/config.json`, `CARETAKER_MODELS_DIR` and `CARETAKER_DASHBOARD_HOST=0.0.0.0`. Outside
the image, the dashboard refuses any host except `127.0.0.1`.

Example: setting your name for one AI app only.

```json
{
  "mcpServers": {
    "caretaker": {
      "command": "caretaker-mcp",
      "env": { "CARETAKER_USER_HANDLE": "Your Name" }
    }
  }
}
```

## Privacy rules

Caretaker checks text on your device before it's stored, summarised, indexed or recalled. Each category
has an action:

| Category | Default action | Covers |
|---|---|---|
| `secret` | `redact` | API keys, tokens, passwords, private keys |
| `financial` | `mask` | Card numbers, IBAN, SSN, Aadhaar, PAN (checksum-validated) |
| `contact` | `flag` | Email addresses, phone numbers |
| `personal` | `flag` | Health, beliefs, sexuality, money topics |
| `custom` | `redact` | Your own patterns |

Actions are `redact`, `mask`, `flag` (keep the text and list it for review) and `allow`. Change them in the
dashboard (**Privacy**) or under `privacy` in `config.json`:

```json
{
  "privacy": {
    "contact": "redact",
    "custom_patterns": [{ "pattern": "ACME-\\d+", "label": "client id" }],
    "allowlist": ["team@example.com"]
  }
}
```

What the protection does in practice is described in [Usage](usage.md#privacy). What it doesn't do is in
[SECURITY.md](../SECURITY.md).

## Cloud backup (Supabase)

Off unless you configure it. Install the `cloud` extra, then set:

```json
{
  "supabase_url": "https://your-project.supabase.co",
  "supabase_key": "your-service-role-key",
  "encrypt_key": "a-long-passphrase-you-choose"
}
```

- Backup stays off while `encrypt_key` is empty. Everything is encrypted on your device (AES-256-GCM) before
  upload, and restores reject unencrypted or tampered rows.
- Use an `encrypt_key` of at least 12 characters; four or more random words is good. Anyone who can read
  the table could try to guess it offline.
- Lock down the table: in the Supabase SQL editor run `ALTER TABLE memories ENABLE ROW LEVEL SECURITY;` and
  add no policies. Use the project's `service_role` key (Settings → API) as `supabase_key`, and keep it only
  on your machine.

Nightly maintenance pushes changes from the last 24 hours. Run `caretaker sync` to push now; see
[Usage](usage.md#cli-reference) for `--pull` and `--full`.

## Summaries by an AI model

Summaries are made on your device by default: the leading sentences, or spaCy + TextRank with the `nlp`
extra. An AI model writes better ones. Choose it on the dashboard's Settings page, or in the config file:

**Anthropic (Claude).** Install the `anthropic` extra and set:

```json
{
  "compression_provider": "anthropic",
  "anthropic_api_key": "sk-ant-..."
}
```

`compression_model` picks another Claude model; empty means Claude Haiku. Config files from before 0.7 that
set only `"compression_model": "claude-haiku-4-5-20251001"` keep working.

**Any OpenAI-compatible API**: OpenAI, OpenRouter, Groq, Together, Gemini's OpenAI endpoint, or a model on
your own computer with Ollama or LM Studio:

```json
{
  "compression_provider": "openai",
  "compression_base_url": "https://api.openai.com/v1",
  "compression_model": "gpt-4o-mini",
  "compression_api_key": "sk-..."
}
```

For Ollama use `"compression_base_url": "http://localhost:11434/v1"` and a model you have pulled (e.g.
`llama3.2`); no key is needed and nothing leaves your computer. The base URL must start with `https://`;
plain `http://` works only for this computer.

With any API, memory text (with secrets removed first) goes to that API. If a call fails, times out (30 s)
or doesn't return the expected JSON, Caretaker uses the on-device summariser for that memory. The dashboard
sidebar, the Privacy page and `caretaker doctor` always say where summaries are made.
