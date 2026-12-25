# ocsearch — Problem Statement & Design

Status: implemented — see `README.md` for usage  
Implementation: PostgreSQL `ocsearch` DB (`pgvector` + FTS), Ollama `nomic-embed-text` on remote host  
Date: 2026-12-25

## Problem statement

Finding information from past OpenCode sessions is currently slow and unreliable.
We have a local SQLite transcript store with years of work, but the only built-in
interface is ad-hoc SQL (the `opencode-transcripts` skill). When trying to recover
the OpenVPN → server → Tor phone setup, that failed in practice:

- `LIKE '%openvpn%'` / `'%onion%'` scans over the message store took 30s+ and had
  to be left running in the background.
- Session titles are weak search handles. The relevant setup was not titled
  "OpenVPN" or "Tor", and title substring searches produced false positives
  (`%tor%` matching "detector", etc.).
- Useful facts are buried in nested JSON blobs: user/assistant text, tool calls,
  tool output, reasoning. Older rows also use legacy `message`/`part` tables.
- The answer was partly in live system state (`/etc/openvpn`, client config dir, `torrc`,
  iptables, phone `tun0`), which was faster to inspect than recovering the old
  session.
- There is no semantic search, no ranking, no snippets, no project/workspace
  filters, and no fast path to read context around a hit.
- Forked sessions duplicate history, and noisy projects dominate the corpus.

### Measured baseline (`~/.local/share/opencode/opencode.db`, 2026-12-25)

| Metric | Value |
|---|---|
| DB size (apparent / on disk) | ~6.9 GB / ~2.4 GB |
| SQLite version | 3.55.0, FTS5 available |
| Sessions | 2,727 |
| `session_message` rows | 428,380 |
| `session_part` rows | 399,619 |
| Message JSON (`data` column) | ~2.9 GB |
| Legacy `message` / `part` rows | 83,727 / 332,663 |
| Distinct session directories | 43 |
| Sessions in `/srv/research` | 1,778 |
| Sessions in `~/dev` | 513 |
| `opencode-local.db` / `opencode-dev.db` | tiny (mostly legacy/dev) |

Installed tooling relevant to the design:
- `qmd` (`~/.local/bin/qmd`) with local GPU-backed embedding, reranking, query
  expansion and an MCP server; its index currently has 0 collections/docs.
- Python 3.14 + stdlib `sqlite3` with FTS5. No vector/embedding Python packages
  were found; `ollama` is installed but no server is running.
- `mnemonics`/`.mnemonics` has only a few notes; not a reliable runbook store.

## Goals

1. **Fast local search** over all OpenCode sessions: exact identifiers and
   natural-language queries, with ranking and compact snippets.
2. **Workspaces** to scope sessions by project/context without hard-coded
   excludes (`/srv/research` should be out of scope in dev work, in scope when
   working on research/security analysis).
3. **Answer recovery**, not just file search: given a hit, jump to a compact
   context window around the message/tool call that contains the evidence.
4. **Durable runbooks**: capture important setup/operations facts as Markdown
   (with source session links) and index them alongside sessions.
5. **Local-only privacy**: no transcript content or embeddings leave the machine;
   secrets are redacted before indexing.
6. **Incremental and non-invasive**: never write to OpenCode's DB; index new
   sessions quickly while OpenCode is running.

## Non-goals

- Replacing OpenCode or its session UI.
- Modifying/deleting transcripts.
- Sharing or uploading transcripts to remote services.
- Indexing full raw blobs (reasoning traces, base64, giant diffs) verbatim into
  the semantic index — raw access stays available on demand.
- Full-text search over random repository files (separate concern; qmd can index
  Markdown/runbooks).

## Design

### 1. Extraction and incremental indexing

Read sources read-only (`file:...?mode=ro`):
- `opencode.db` (current schema: `session_v2`, `session_message`,
  `session_part`)
- `opencode-local.db`, `opencode-dev.db` (if present)
- legacy `storage/` JSON files and `message`/`part` tables as a fallback

Normalize into searchable records (local index DB, outside the repo):
- **Session metadata**: `session_id`, parent/fork ids, root session id, title,
  directory, project, timestamps, model, agent.
- **Message/part records**: message id, seq, timestamp, role, part type
  (`text`, `tool`, reasoning), tool name, command/path, content text.
- **Context preservation**: every chunk keeps a pointer to
  `(session_id, message_id, seq, part_ordinal)` so the original row can be read
  for full context.

Indexing rules:
- Extract user/assistant visible text and tool call name + input (command/path).
- Include tool results/outputs in a capped form (e.g. first/last 4–8 KB or
  selected lines); drop or drastically downweight reasoning blocks, system
  prompts, base64/binary blobs, huge diffs, and codemode REPL blobs.
- Chunk long messages/outputs (e.g. ~1–2 KB / 300–500 tokens with overlap),
  prepending lightweight context (`directory`, `title`, tool name).
- Add lightweight entities to metadata for exact filters: paths, IPv4 addresses,
  domains, ports, hostnames, commands.
- **Deduplicate forks**: group sessions by root/parent and hash chunk text so
  repeated history doesn't flood results; show the canonical session or group.
- **Incremental updates**: track last indexed session `time_updated` / message
  seq; background indexer via systemd timer or on-demand `--refresh`.

### 2. Workspaces (generalizing the research exclusion)

A workspace is a named classification for sessions. Each session is assigned
exactly one workspace at index time; unmatched sessions go to `default`.
Workspace configuration lives in `~/.config/ocsearch/config.toml` (TOML draft):

```toml
[workspaces.research]
paths = ["/srv/research"]
title_regex = ['(?i)\b(research|analysis|fuzz|finding)\b']

[workspaces.dev]
paths = ["~/dev", "~/dev"]
title_regex = []

[workspaces.docs]
paths = ["~/dev/ocsearch"]
# optional: title_regex only, if a workspace is identified mainly by topic
```

**Session classification rule (proposed):**
1. Normalize paths (expand `~`, canonical real path; treat `~/dev` and
   `~/dev` as the same path).
2. **CWD match first**: if session `directory` equals or is under a workspace
   path prefix, pick the **longest matching prefix** (path-segment boundary).
   This prevents title regexes from stealing a clear project session.
3. If no path matched, evaluate `title_regex` rules in config order
   (`re.search` on the session title); first match wins.
4. If neither matched → `default`.

Why this precedence: cwd is a strong signal; title regex is a fallback for
sessions with generic/vague cwd or auto-generated titles. If later needed we can
add a per-workspace `title_before_cwd` / `priority` option without changing the
base model.

**Query scope:**
- Determine the active workspace from the current shell directory using the
  same path rules (`--workspace NAME` overrides).
- Search defaults to the active workspace; `--workspace NAME` selects another;
  `--all-workspaces` searches everything (with optional `--exclude-workspace`).
- This replaces hard-coded excludes: running from `~/dev` searches `dev` (no
  research noise); running from `/srv/research` searches `research`.

### 3. Search and retrieval

Recommended first architecture: **normalized extractor + qmd as hybrid search
backend**, because qmd already provides local embeddings, reranking, query
expansion, GPU acceleration and MCP. Keep a small metadata store (SQLite/JSON)
for filters, workspace classification, fork dedupe and session/message mapping.

- **Exact/identifier queries**: SQLite FTS5 or qmd's lexical/BM25 side must
  reliably match `10.0.0.1`, `config/client1`, `vpn-host`, `API_TOKEN`, `alerts.example.com`,
  onion addresses, package names, file paths, error strings.
- **Semantic queries**: "phone vpn tor onion setup", "where did I configure the
  tunnel?" — vector + rerank.
- **Hybrid**: combine/rerank results; boost recent sessions lightly; group
  chunks by session; show best matching chunks.
- **Filters**: `--workspace`, `--all-workspaces`, `--dir PATH`, `--since`,
  `--until`, `--session ID`, `--role user|assistant|tool`, `--tool shell`,
  `--title-regex RE`, `--limit N`, `--json`.

Proposed UX:

```bash
ocsearch "phone vpn tor onion"
ocsearch "config client1" --since 2026-11-01
ocsearch ip:10.0.0.1 --workspace research
ocsearch show <session-id> --around <message-id-or-seq> -C 5
ocsearch list --recent 20
```

Result display:
- session title + first-user-message excerpt (titles are unreliable), date,
  directory, workspace, fork/root marker
- snippet(s) with role/tool and message seq
- command to open compact context around the best hit

**Fallback/custom option:** If qmd's markdown chunking/update lifecycle is too
limiting, build a custom SQLite FTS5 + local-embedding index (`sqlite-vec` or
similar) behind the same CLI/MCP API. Start with qmd to avoid re-building local
ML plumbing; benchmark on the corpus first.

### 4. Context reader

`ocsearch show` should render a compact transcript window around a hit without
flooding output:
- include user/assistant text and tool call summaries
- truncate large tool outputs with `--full` option to see raw
- exclude reasoning/system noise by default
- show source session metadata and fork relationship

### 5. Agent integration

- CLI first.
- Add an OpenCode skill and/or MCP server exposing:
  - `search_sessions(query, filters...)`
  - `get_session_context(session_id, around, context)`
  - `list_recent_sessions(workspace?)`
- Update `opencode-transcripts` skill to use `ocsearch` first and fall back to
  raw SQL only for edge cases.
- Schedule/trigger incremental refresh (systemd user timer or on each query with
  debounce).

### 6. Runbook capture

Searching transcripts should not be the only memory. Add a convention for
durable, human-readable facts:
- `~/dev/<project>/RUNBOOK.md` capturing hosts/roles/IPs, ports/services, key
  config paths, commands, firewall/Tor/OpenVPN details, verification steps, and
  source session links.
- Optionally a helper/OpenCode skill to create/update runbook entries at the
  end of infra work.
- Index `~/dev` Markdown/runbooks via qmd as a separate collection so queries
  match both transcripts and curated docs.
- Optional infra snapshot helper for selected hosts (e.g., OpenVPN status/ccd,
  routes, firewall, torrc) to preserve live configuration state.

### 7. Privacy and security

- All indexing and embeddings are local; never send transcript text to remote
  models/services.
- Redact secrets before indexing/embedding: tokens, Bearer headers, passwords,
  private keys, `TOKEN_TINDER`, credential dumps. Sensitive raw content should
  only be reachable by explicit raw-session lookup.
- Index/config files permissions `0700`/`0600`, stored outside the repo.
- Default exclusions by workspace (not hard-coded paths in code).

## Milestones

1. **M1 — Prototype extractor + qmd subset benchmark**: extract recent/dev
   sessions, export chunks, index with qmd, test known queries:
   - `"phone vpn tor onion"`
   - `"notification message size limit"`
   - `"profile auth token"`
   - `"key mapper ai button"`
2. **M2 — `ocsearch` CLI**: workspace config, filters, ranked snippets, context
   reader (`show`).
3. **M3 — Full incremental indexing**: all workspaces, fork dedupe, redaction,
   background refresh.
4. **M4 — Agent integration**: MCP server / new skill + update transcripts skill.
5. **M5 — Runbook collection**: index `~/dev` docs and add runbook capture helper.

## Open questions

- Default query scope when cwd is outside any configured workspace: search
  `default` only, or all workspaces? (Current draft: active/default workspace;
  `--all-workspaces` available.)
- Should title regex matching also examine the first user message, or title
  only? (Current draft: title only as requested; can add optional field later.)
- Preferred backend after benchmark: qmd markdown export vs custom
  SQLite FTS5+vector?
- Should secrets be stripped from the search index entirely, with only original
  session IDs kept for controlled lookup?
- Index `~/dev` runbook docs in the same index or a separate qmd collection?
