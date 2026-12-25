from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import psycopg2
import requests

from . import db as dbmod
from .config import Config, ConfigError, load_config
from .embed import embed_pending
from .ingest import IngestError, ingest_sessions
from .search import (
    SearchError,
    format_search_human,
    format_show_human,
    list_sessions,
    search_chunks,
    show_session,
    status as index_status,
    workspace_counts,
)
from .timeparse import TimeParseError, parse_time_bound

log = logging.getLogger("ocsearch")


def _split_multi(values: Sequence[str] | None) -> list[str]:
    out: list[str] = []
    for value in values or []:
        for item in value.split(","):
            item = item.strip()
            if item and item not in out:
                out.append(item)
    return out


def _json_dump(obj: Any) -> str:
    def default(value: Any) -> Any:
        if isinstance(value, datetime):
            return value.isoformat()
        return str(value)

    return json.dumps(obj, ensure_ascii=False, indent=2, default=default)


def _workspace_scope(args: argparse.Namespace, config: Config) -> tuple[list[str] | None, list[str]]:
    excludes = _split_multi(getattr(args, "exclude_workspace", None))
    requested = _split_multi(getattr(args, "workspace", None))
    if getattr(args, "all_workspaces", False) or "all" in requested:
        return None, excludes
    if requested:
        return requested, excludes
    active = config.workspace_for_cwd()
    return [active], excludes


def _connect_and_init(config: Config):
    conn = dbmod.connect(config)
    dbmod.init_schema(conn, config.embedding.dim)
    return conn


def _cmd_search(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="ocsearch", description="Hybrid search over OpenCode sessions.")
    p.add_argument("query", nargs="+", help="search query")
    p.add_argument("--config", help="config file path (default: ~/.config/ocsearch/config.toml)")
    p.add_argument("--workspace", action="append", help="workspace name(s), comma-separated; default: active cwd workspace")
    p.add_argument("--all-workspaces", action="store_true", help="search all workspaces")
    p.add_argument("--exclude-workspace", action="append", help="workspace name(s) to exclude")
    p.add_argument("--dir", dest="directory", help="filter session directory (prefix)")
    p.add_argument("--since", help="only messages since ISO date/time or relative duration (e.g. 30d)")
    p.add_argument("--until", help="only messages until ISO date/time")
    p.add_argument("--session", dest="session_id", help="restrict to one session id")
    p.add_argument("--role", action="append", help="filter role(s): user,assistant,tool")
    p.add_argument("--tool", action="append", help="filter tool name(s)")
    p.add_argument("--title-regex", help="filter by session title regex (PostgreSQL ~*)")
    p.add_argument("--limit", "-n", type=int, default=None, help="max results")
    p.add_argument("--no-semantic", action="store_true", help="lexical search only (skip query embedding)")
    p.add_argument("--json", action="store_true", help="JSON output")
    args = p.parse_args(argv)
    config = load_config(args.config)
    query = " ".join(args.query).strip()
    workspaces, excludes = _workspace_scope(args, config)
    since = parse_time_bound(args.since)
    until = parse_time_bound(args.until)
    roles = _split_multi(args.role) or None
    tools = _split_multi(args.tool) or None
    conn = dbmod.connect(config)
    try:
        results = search_chunks(
            conn,
            config,
            query,
            workspaces=workspaces,
            exclude_workspaces=excludes,
            directory=args.directory,
            since=since,
            until=until,
            session_id=args.session_id,
            roles=roles,
            tools=tools,
            title_regex=args.title_regex,
            limit=args.limit,
            semantic=not args.no_semantic,
            log_fn=lambda msg: print(f"warning: {msg}", file=sys.stderr),
        )
    finally:
        conn.close()
    if args.json:
        print(_json_dump(results))
    else:
        print(format_search_human(results))
    return 0


def _cmd_ingest(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="ocsearch ingest", description="Ingest OpenCode sessions into PostgreSQL.")
    p.add_argument("--config", help="config file path")
    p.add_argument("--opencode-db", help="OpenCode sqlite path (default: ~/.local/share/opencode/opencode.db)")
    p.add_argument("--reindex", action="store_true", help="reindex even if session is unchanged")
    p.add_argument("--session", help="ingest only this session id")
    p.add_argument("--workspace", help="ingest only sessions classified in this workspace")
    p.add_argument("--limit", type=int, help="max dirty sessions to ingest this run")
    p.add_argument("--since", help="only sessions updated since date/time or duration (e.g. 30d)")
    p.add_argument("--max-chars", type=int, default=1800, help="chunk size in characters")
    p.add_argument("--overlap", type=int, default=200, help="chunk overlap in characters")
    p.add_argument("--tool-output-limit", type=int, default=6000, help="max tool output chars indexed per call (0 = no limit)")
    p.add_argument("--embed", action="store_true", help="also embed pending chunks after ingestion")
    p.add_argument("--embed-roles", action="append", help="roles to embed with --embed (default: config embedding.roles)")
    args = p.parse_args(argv)
    config = load_config(args.config)
    since = parse_time_bound(args.since)
    limit_chars = args.tool_output_limit if args.tool_output_limit > 0 else None
    embed_roles = _split_multi(args.embed_roles) or None
    stats = ingest_sessions(
        config,
        reindex=args.reindex,
        session_id=args.session,
        workspace=args.workspace,
        limit=args.limit,
        since=since,
        opencode_db=args.opencode_db,
        max_chars=args.max_chars,
        overlap=args.overlap,
        tool_output_limit=limit_chars,
        embed=args.embed,
        embed_roles=embed_roles,
        log_fn=lambda msg: print(msg, flush=True),
    )
    print(_json_dump(stats))
    return 1 if stats.get("errors") else 0


def _cmd_embed(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="ocsearch embed", description="Backfill embeddings for pending chunks via Ollama.")
    p.add_argument("--config", help="config file path")
    p.add_argument("--limit", type=int, default=None, help="max chunks to embed this run")
    p.add_argument("--batch-size", type=int, default=None, help="embedding batch size")
    p.add_argument("--roles", action="append", help="comma-separated roles to embed (default: config embedding.roles)")
    p.add_argument("--all-roles", action="store_true", help="embed all roles including tool chunks")
    p.add_argument("--workspace", action="append", help="only embed chunks in workspace(s)")
    p.add_argument("--exclude-workspace", action="append", help="exclude workspace(s)")
    p.add_argument("--concurrency", type=int, default=None, help="parallel embedding requests (default: config)")
    p.add_argument(
        "--rebuild-index",
        action="store_true",
        help="drop HNSW vector index during bulk backfill and rebuild after",
    )
    args = p.parse_args(argv)
    config = load_config(args.config)
    roles = [] if args.all_roles else (_split_multi(args.roles) or None)
    workspaces = _split_multi(args.workspace) or None
    excludes = _split_multi(args.exclude_workspace) or None
    conn = dbmod.connect(config)
    dropped_index = False
    try:
        if args.rebuild_index:
            dbmod.init_schema(conn, config.embedding.dim, create_vector_index=False)
            dbmod.drop_vector_index(conn)
            dropped_index = True
            print("dropped HNSW index for bulk embedding", flush=True)
        else:
            dbmod.init_schema(conn, config.embedding.dim)
        try:
            done = embed_pending(
                conn,
                config,
                roles=roles,
                limit=args.limit,
                batch_size=args.batch_size,
                concurrency=args.concurrency,
                workspaces=workspaces,
                exclude_workspaces=excludes,
                progress=lambda d, t: print(f"embedded {d}/{t}", flush=True)
                if d == t
                or d
                % (
                    max(1, int(args.concurrency or config.embedding.concurrency))
                    * 10
                    * max(1, args.batch_size or config.embedding.batch_size)
                )
                == 0
                else None,
            )
        finally:
            if dropped_index:
                print("rebuilding HNSW index...", flush=True)
                dbmod.create_vector_index(conn)
                print("HNSW index rebuilt", flush=True)
    finally:
        conn.close()
    print(f"embedded {done} chunk(s)")
    return 0


def _cmd_show(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="ocsearch show", description="Show compact context from a session.")
    p.add_argument("session_id")
    p.add_argument("--config", help="config file path")
    p.add_argument("--around", help="message id or seq to center on")
    p.add_argument("-C", "--context", type=int, default=2, help="messages before/after around (default: 2)")
    p.add_argument("--limit", type=int, default=60, help="max units to print")
    p.add_argument("--full", action="store_true", help="do not truncate tool output/messages")
    p.add_argument("--opencode-db", help="OpenCode sqlite path")
    p.add_argument("--json", action="store_true", help="JSON output")
    args = p.parse_args(argv)
    config = load_config(args.config)
    data = show_session(
        config,
        args.session_id,
        around=args.around,
        context=args.context,
        limit=args.limit,
        full=args.full,
        opencode_db=args.opencode_db,
        as_json=args.json,
    )
    if args.json:
        print(_json_dump(data))
    else:
        print(format_show_human(data), end="")
    return 0


def _cmd_list(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="ocsearch list", description="List recent indexed sessions.")
    p.add_argument("--config", help="config file path")
    p.add_argument("--workspace", action="append", help="workspace name(s)")
    p.add_argument("--all-workspaces", action="store_true")
    p.add_argument("--exclude-workspace", action="append")
    p.add_argument("--recent", "-n", type=int, default=20, help="number of sessions")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    config = load_config(args.config)
    workspaces, excludes = _workspace_scope(args, config)
    conn = dbmod.connect(config)
    try:
        rows = list_sessions(
            conn,
            config,
            workspaces=workspaces,
            exclude_workspaces=excludes,
            recent=args.recent,
        )
    finally:
        conn.close()
    if args.json:
        print(_json_dump(rows))
        return 0
    for row in rows:
        dt = row.get("source_updated_at")
        dt_s = dt.astimezone().strftime("%Y-%m-%d %H:%M") if dt else "?"
        print(
            f"{dt_s}  [{row.get('workspace')}]  {row.get('session_id')}  "
            f"{row.get('title') or '(untitled)'}  ({row.get('chunk_count')} chunks)"
        )
    return 0


def _cmd_workspaces(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="ocsearch workspaces", description="Show workspace rules and counts.")
    p.add_argument("--config", help="config file path")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    config = load_config(args.config)
    conn = dbmod.connect(config)
    try:
        counts = workspace_counts(conn)
    finally:
        conn.close()
    data = {
        "active": config.workspace_for_cwd(),
        "config_path": str(config.source_path) if config.source_path else None,
        "workspaces": {
            "default": {
                "paths": [],
                "title_regex": [],
                "counts": counts.get("default", {}),
            },
            **{
                name: {
                    "paths": rule.paths,
                    "title_regex": rule.title_regex,
                    "counts": counts.get(name, {}),
                }
                for name, rule in config.workspaces.items()
            },
        },
    }
    if args.json:
        print(_json_dump(data))
        return 0
    print(f"active: {data['active']}  config: {data['config_path'] or '(none)'}")
    for name, info in data["workspaces"].items():
        c = info.get("counts") or {}
        print(
            f"- {name}: sessions={c.get('sessions', 0)} chunks={c.get('chunks_rows', c.get('chunks', 0))} "
            f"embedded={c.get('embedded', 0)}  paths={info['paths']}  title_regex={info['title_regex']}"
        )
    return 0


def _cmd_status(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="ocsearch status", description="Show index status.")
    p.add_argument("--config", help="config file path")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    config = load_config(args.config)
    conn = dbmod.connect(config)
    try:
        data = index_status(conn, config)
    finally:
        conn.close()
    if args.json:
        print(_json_dump(data))
        return 0
    print(f"database: {data['database']}")
    print(f"sessions: {data['sessions']}  chunks: {data['chunk_rows']}  embedded: {data['embedded_chunks']}")
    print(f"embedding: {config.embedding.model} @ {config.embedding.base_url} (dim {config.embedding.dim})")
    for ws, info in sorted(data["workspaces"].items()):
        print(
            f"  {ws}: sessions={info['sessions']} chunks={info.get('chunks_rows', info.get('chunks', 0))} "
            f"embedded={info.get('embedded', 0)}"
        )
    return 0


def _cmd_init_db(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="ocsearch init-db", description="Create/upgrade ocsearch schema in PostgreSQL.")
    p.add_argument("--config", help="config file path")
    args = p.parse_args(argv)
    config = load_config(args.config)
    conn = dbmod.connect(config)
    try:
        dbmod.init_schema(conn, config.embedding.dim)
    finally:
        conn.close()
    print(f"schema ready in {config.dsn}")
    return 0


COMMANDS = {
    "search": _cmd_search,
    "ingest": _cmd_ingest,
    "embed": _cmd_embed,
    "show": _cmd_show,
    "list": _cmd_list,
    "workspaces": _cmd_workspaces,
    "status": _cmd_status,
    "init-db": _cmd_init_db,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s %(message)s",
        stream=sys.stderr,
    )
    try:
        if not args or args[0] in ("-h", "--help"):
            print(
                "usage: ocsearch <query> [options]\n"
                "       ocsearch search <query> [options]\n"
                f"       ocsearch <{'|'.join(k for k in COMMANDS if k != 'search')}> [options]\n"
            )
            return 0
        if args[0] in COMMANDS:
            cmd = args.pop(0)
            return COMMANDS[cmd](args)
        return _cmd_search(args)
    except (
        ConfigError,
        dbmod.DatabaseError,
        IngestError,
        SearchError,
        TimeParseError,
        psycopg2.Error,
        requests.RequestException,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
