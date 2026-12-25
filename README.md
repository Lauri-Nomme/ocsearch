# ocsearch

Local hybrid search over OpenCode session transcripts, backed by PostgreSQL
(`pgvector` + full-text search) with session classification into workspaces.
Models/embeddings run on a remote Ollama service, not locally.

## Requirements

- Python 3.11+ (`pyproject.toml` / `requirements.txt`: `psycopg2-binary`, `requests`)
- Local PostgreSQL database `ocsearch` (owner `$USER`) with extensions:
  ```bash
  sudo -u postgres createdb -O "$USER" ocsearch
  sudo -u postgres psql -d ocsearch -c 'create extension vector;'
  sudo -u postgres psql -d ocsearch -c 'create extension pg_trgm;'
  sudo -u postgres psql -d ocsearch -c 'create extension unaccent;'
  ```
- Ollama endpoint (configured via `embedding.base_url`, default `http://127.0.0.1:11434`)
  with an embedding model pulled, currently `nomic-embed-text` (768-d):
  ```bash
  curl -s http://127.0.0.1:11434/api/pull \
    -H 'Content-Type: application/json' \
    -d '{"name":"nomic-embed-text","stream":false}'
  ```

## Configuration

Copy `config.example.toml` to `~/.config/ocsearch/config.toml`.

Workspaces classify sessions; unmatched sessions go to the implicit `default`
workspace:

- Path match first: session `directory` is under a workspace `paths` prefix.
  The longest matching prefix wins.
- Title regex fallback: if no path matches, workspace `title_regex` patterns are
  tried in config order against the session title.
- Otherwise `default`.

Queries default to the workspace inferred from the current shell directory;
use `--workspace NAME`, `--all-workspaces`, or `--exclude-workspace NAME` to
override.

## Usage

The CLI is available as `ocsearch` (symlinked into `~/.local/bin`) or via
`./bin/ocsearch` / `python3 -m ocsearch` from this repo.

### Ingest sessions

```bash
ocsearch ingest                 # incremental: new/updated sessions only
ocsearch ingest --workspace dev # only ingest one workspace
ocsearch ingest --since 30d
ocsearch ingest --session ses_...
ocsearch ingest --reindex       # force reindex
ocsearch ingest --embed         # also embed new user/assistant chunks
```

Ingestion reads `~/.local/share/opencode/opencode.db` read-only, extracts
user/assistant text and tool calls (capped tool output, no reasoning), redacts
common secret patterns, and stores chunks + metadata in PostgreSQL.

### Backfill embeddings

```bash
ocsearch embed                   # pending chunks for configured roles (user, assistant)
ocsearch embed --workspace dev
ocsearch embed --exclude-workspace research
ocsearch embed --all-roles       # include tool chunks too
ocsearch embed --limit 500
ocsearch embed --exclude-workspace research --rebuild-index  # bulk: skip per-row HNSW maintenance
```

Semantic search degrades gracefully to lexical-only if Ollama is unavailable.

Remote Ollama is configured with `OLLAMA_NUM_PARALLEL=8`: Qwen3-30B uses
~23.4 GiB model+KV memory at 8 slots vs the pod's 26 GiB limit (verified
loads and generates without OOM; higher values are expected to exceed the
limit). Embedding throughput plateaus around ~9.2 chunks/s on CPU; `ocsearch`
uses `concurrency = 4` by default to leave Ollama slots free for Home
Assistant. For large backfills use `--rebuild-index` to drop/recreate the
pgvector HNSW index once at the end; vector search uses a slower sequential
scan of embedded rows while the index is dropped, but lexical search is
unaffected.

### Search

```bash
ocsearch "phone vpn tor onion"
ocsearch "config client1" --since 2026-11-01
ocsearch ip:10.0.0.1 --workspace research
ocsearch "notification message size limit" --all-workspaces --limit 5
ocsearch "authentication token" --role user --json
```

Search options include `--workspace`, `--all-workspaces`,
`--exclude-workspace`, `--dir`, `--since`, `--until`, `--session`, `--role`,
`--tool`, `--title-regex`, `--limit`, `--no-semantic`, `--json`.

### Context / listing / status

```bash
ocsearch show <session-id> --around <message-id-or-seq> -C 2
ocsearch show <session-id> --around msg_... --full
ocsearch list --recent 20 --all-workspaces
ocsearch workspaces
ocsearch status
ocsearch init-db
```

## Notes

- PostgreSQL runs locally; schema is created with `ocsearch init-db`
  (or automatically on ingest).
- Secrets are redacted before indexing; the raw OpenCode DB stays untouched and
  is read-only.
- Embeddings are optional and incremental; `ocsearch status` shows
  indexed/embedded counts per workspace.
- Design background is in [DESIGN.md](DESIGN.md).
