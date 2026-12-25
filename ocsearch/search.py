from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import psycopg2
import psycopg2.extras

from . import db as dbmod
from .config import Config, canonical_path
from .embed import OllamaEmbedder
from .extract import (
    DEFAULT_OPENCODE_DB,
    SessionMeta,
    Unit,
    extract_units,
    fetch_all_session_meta,
    fetch_session_meta,
    open_opencode_db,
    truncate_middle,
)

log = logging.getLogger("ocsearch.search")


class SearchError(RuntimeError):
    pass


def _fts_terms(query: str) -> list[str]:
    terms = re.findall(r"[A-Za-z0-9_./:@+#-]{2,}", query.lower())
    out: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if term not in seen:
            seen.add(term)
            out.append(term)
    return out[:16]


def _or_tsquery(query: str) -> str | None:
    terms = _fts_terms(query)
    if not terms:
        return None
    return " | ".join("'" + t.replace("'", "''") + "'" for t in terms)


def _build_filters(
    config: Config,
    *,
    workspaces: Sequence[str] | None = None,
    exclude_workspaces: Sequence[str] | None = None,
    directory: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    session_id: str | None = None,
    roles: Sequence[str] | None = None,
    tools: Sequence[str] | None = None,
    title_regex: str | None = None,
    alias: str = "c",
) -> tuple[list[str], list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []

    if workspaces is not None:
        if not workspaces:
            clauses.append("false")
        else:
            clauses.append(f"{alias}.workspace = ANY(%s)")
            params.append(list(workspaces))
    if exclude_workspaces:
        clauses.append(f"NOT ({alias}.workspace = ANY(%s))")
        params.append(list(exclude_workspaces))
    if directory:
        root = canonical_path(directory)
        clauses.append(f"({alias}.directory = %s OR starts_with({alias}.directory, %s))")
        params.extend([root, root.rstrip("/") + "/"])
    if since is not None:
        clauses.append(f"{alias}.created_at >= %s")
        params.append(since)
    if until is not None:
        clauses.append(f"{alias}.created_at <= %s")
        params.append(until)
    if session_id:
        clauses.append(f"{alias}.session_id = %s")
        params.append(session_id)
    if roles:
        clauses.append(f"{alias}.role = ANY(%s)")
        params.append(list(roles))
    if tools:
        clauses.append(f"{alias}.tool_name = ANY(%s)")
        params.append(list(tools))
    if title_regex:
        try:
            re.compile(title_regex)
        except re.error as exc:
            raise SearchError(f"invalid --title-regex: {exc}") from exc
        clauses.append(f"coalesce({alias}.title, '') ~* %s")
        params.append(title_regex)
    return clauses, params


_COLUMNS = """
    c.id, c.chunk_key, c.session_id, c.message_id, c.seq, c.part_ordinal,
    c.chunk_index, c.role, c.part_type, c.tool_name, c.title, c.directory,
    c.workspace, c.root_session_id, c.created_at, c.content, c.content_hash
"""


def _lexical_rows(
    conn,
    *,
    tsq_sql: str,
    tsq_param: str,
    filter_clauses: list[str],
    filter_params: list[Any],
    limit: int,
) -> list[dict[str, Any]]:
    where = " AND ".join(["c.search_vector @@ q.tsq"] + filter_clauses)
    sql = f"""
        WITH q AS (SELECT {tsq_sql} AS tsq)
        SELECT {_COLUMNS}, ts_rank_cd(c.search_vector, q.tsq) AS lex_rank
        FROM chunks c CROSS JOIN q
        WHERE {where}
        ORDER BY lex_rank DESC, c.created_at DESC NULLS LAST, c.id DESC
        LIMIT %s
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, [tsq_param, *filter_params, int(limit)])
        return [dict(r) for r in cur.fetchall()]


def _vector_rows(
    conn,
    *,
    query_vec: Sequence[float],
    filter_clauses: list[str],
    filter_params: list[Any],
    limit: int,
) -> list[dict[str, Any]]:
    vec = dbmod.vector_literal(query_vec)
    where = " AND ".join(["c.embedding IS NOT NULL"] + filter_clauses)
    sql = f"""
        SELECT {_COLUMNS}, 1 - (c.embedding <=> %s::vector) AS similarity
        FROM chunks c
        WHERE {where}
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, [vec, *filter_params, vec, int(limit)])
        return [dict(r) for r in cur.fetchall()]


def make_snippet(content: str, query: str, max_chars: int = 360) -> str:
    norm = re.sub(r"\s+", " ", content or "").strip()
    if len(norm) <= max_chars:
        return norm
    terms = _fts_terms(query)
    low = norm.lower()
    pos = -1
    for term in terms:
        p = low.find(term.lower())
        if p >= 0 and (pos < 0 or p < pos):
            pos = p
    if pos < 0:
        return norm[:max_chars].rstrip() + "…"
    start = max(0, pos - max_chars // 3)
    end = min(len(norm), start + max_chars)
    start = max(0, end - max_chars)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(norm) else ""
    return prefix + norm[start:end].strip() + suffix


def search_chunks(
    conn,
    config: Config,
    query: str,
    *,
    workspaces: Sequence[str] | None = None,
    exclude_workspaces: Sequence[str] | None = None,
    directory: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    session_id: str | None = None,
    roles: Sequence[str] | None = None,
    tools: Sequence[str] | None = None,
    title_regex: str | None = None,
    limit: int | None = None,
    semantic: bool = True,
    max_per_session: int = 2,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    query = (query or "").strip()
    if not query:
        raise SearchError("search query is empty")
    limit = int(limit or config.search.limit)
    candidate_limit = max(limit * 6, 40)
    filter_clauses, filter_params = _build_filters(
        config,
        workspaces=workspaces,
        exclude_workspaces=exclude_workspaces,
        directory=directory,
        since=since,
        until=until,
        session_id=session_id,
        roles=roles,
        tools=tools,
        title_regex=title_regex,
    )

    rows_by_id: dict[int, dict[str, Any]] = {}
    signals: dict[int, set[str]] = {}
    scores: dict[int, float] = {}
    rrf_k = 60.0

    def add_rank_list(rows: list[dict[str, Any]], weight: float, signal: str) -> None:
        seen_ids: set[int] = set()
        rank = 0
        for row in rows:
            cid = int(row["id"])
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            rank += 1
            rows_by_id[cid] = row
            signals.setdefault(cid, set()).add(signal)
            scores[cid] = scores.get(cid, 0.0) + weight / (rrf_k + rank)

    # Primary lexical match (websearch semantics: phrases/minus, AND of terms).
    lex_primary = _lexical_rows(
        conn,
        tsq_sql="websearch_to_tsquery('simple', %s)",
        tsq_param=query,
        filter_clauses=filter_clauses,
        filter_params=filter_params,
        limit=candidate_limit,
    )
    add_rank_list(lex_primary, 1.0, "lex")

    # OR fallback for natural-language queries when AND is too strict.
    if len(lex_primary) < min(candidate_limit, max(limit * 2, 8)):
        or_q = _or_tsquery(query)
        if or_q:
            try:
                lex_or = _lexical_rows(
                    conn,
                    tsq_sql="to_tsquery('simple', %s)",
                    tsq_param=or_q,
                    filter_clauses=filter_clauses,
                    filter_params=filter_params,
                    limit=candidate_limit,
                )
                add_rank_list(lex_or, 0.5, "lex")
            except psycopg2.Error:
                conn.rollback()
                log.exception("OR lexical fallback failed")

    # Semantic retrieval (Ollama on remote). Fail open to lexical search.
    if semantic:
        try:
            embedder = OllamaEmbedder(config)
            qvec = embedder.embed([query])[0]
            vec_rows = _vector_rows(
                conn,
                query_vec=qvec,
                filter_clauses=filter_clauses,
                filter_params=filter_params,
                limit=candidate_limit,
            )
            add_rank_list(vec_rows, 1.0, "vec")
        except Exception as exc:
            if log_fn:
                log_fn(f"semantic search unavailable ({exc}); using lexical results only")
            else:
                log.warning("semantic search unavailable (%s); lexical only", exc)

    if not scores:
        return []

    # Diversify results: drop duplicate content hashes and cap per session.
    min_dt = datetime.min.replace(tzinfo=timezone.utc)
    ordered_ids = sorted(
        scores.keys(),
        key=lambda cid: (
            scores[cid],
            rows_by_id[cid].get("created_at") or min_dt,
            cid,
        ),
        reverse=True,
    )
    results: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    session_counts: dict[str, int] = {}
    for cid in ordered_ids:
        row = rows_by_id[cid]
        chash = row.get("content_hash") or ""
        if chash and chash in seen_hashes:
            continue
        sid = row["session_id"]
        if session_counts.get(sid, 0) >= max_per_session:
            continue
        seen_hashes.add(chash)
        session_counts[sid] = session_counts.get(sid, 0) + 1
        item = dict(row)
        item["score"] = float(scores[cid])
        item["signals"] = sorted(signals.get(cid, set()))
        item["snippet"] = make_snippet(str(row.get("content") or ""), query)
        results.append(item)
        if len(results) >= limit:
            break
    return results


def _fmt_dt(dt: datetime | None) -> str:
    if not dt:
        return "?"
    return dt.astimezone().strftime("%Y-%m-%d %H:%M")


def format_search_human(results: Sequence[dict[str, Any]]) -> str:
    if not results:
        return "No matches."
    out: list[str] = []
    for i, r in enumerate(results, start=1):
        title = r.get("title") or "(untitled)"
        out.append(
            f"{i}. [{r.get('workspace')}] {title}  ({_fmt_dt(r.get('created_at'))})"
        )
        out.append(
            f"   session={r.get('session_id')}  seq={r.get('seq')}  "
            f"role={r.get('role')}"
            + (f"  tool={r.get('tool_name')}" if r.get("tool_name") else "")
            + f"  signals={','.join(r.get('signals') or [])}  score={r.get('score'):.4f}"
        )
        out.append(f"   dir={r.get('directory')}")
        out.append(f"   {r.get('snippet')}")
        out.append(
            f"   context: ocsearch show {r.get('session_id')} --around {r.get('message_id')} -C 2"
        )
    return "\n".join(out)


def _unit_to_dict(u: Unit) -> dict[str, Any]:
    return {
        "message_id": u.message_id,
        "seq": u.seq,
        "part_ordinal": u.part_ordinal,
        "timestamp_ms": u.timestamp_ms,
        "role": u.role,
        "part_type": u.part_type,
        "tool_name": u.tool_name,
        "content": u.content,
    }


def show_session(
    config: Config,
    session_id: str,
    *,
    around: str | None = None,
    context: int = 2,
    limit: int = 60,
    full: bool = False,
    opencode_db: str | Path | None = None,
    pg_conn=None,
    as_json: bool = False,
) -> dict[str, Any]:
    sqlite = open_opencode_db(opencode_db or DEFAULT_OPENCODE_DB)
    try:
        meta = fetch_session_meta(sqlite, session_id)
        if not meta:
            raise SearchError(f"session not found: {session_id}")
        workspace = config.workspace_for_session(meta.directory, meta.title)
        seq_min = seq_max = None
        if around:
            target = str(around).strip()
            if target.isdigit():
                target_seq = int(target)
            else:
                row = sqlite.execute(
                    "select seq from session_message where session_id = ? and id = ?",
                    (session_id, target),
                ).fetchone()
                if not row:
                    raise SearchError(
                        f"message {around!r} not found in session {session_id}"
                    )
                target_seq = int(row[0] or 0)
            seq_min = max(0, target_seq - max(0, int(context)))
            seq_max = target_seq + max(0, int(context))
        units = extract_units(
            sqlite,
            session_id,
            seq_min=seq_min,
            seq_max=seq_max,
            tool_output_limit=None if full else 6000,
        )
        if not full:
            trimmed: list[Unit] = []
            for u in units:
                u.content = truncate_middle(u.content, 4000)
                trimmed.append(u)
            units = trimmed
        if seq_min is None:
            units = units[: max(0, int(limit))]
        else:
            units = units[: max(0, int(limit))]
        result = {
            "session_id": session_id,
            "title": meta.title,
            "directory": meta.directory,
            "workspace": workspace,
            "root_session_id": meta.root_session_id,
            "around": around,
            "seq_min": seq_min,
            "seq_max": seq_max,
            "units": [_unit_to_dict(u) for u in units],
        }
        if as_json:
            return result
        return result
    finally:
        sqlite.close()


def format_show_human(data: dict[str, Any]) -> str:
    lines = [
        f"Session: {data['session_id']}",
        f"Title: {data.get('title') or '(untitled)'}",
        f"Workspace: {data.get('workspace')}",
        f"Directory: {data.get('directory')}",
    ]
    if data.get("root_session_id") and data["root_session_id"] != data["session_id"]:
        lines.append(f"Root: {data['root_session_id']}")
    if data.get("around"):
        lines.append(
            f"Window: seq {data.get('seq_min')}..{data.get('seq_max')} around {data['around']}"
        )
    lines.append("")
    for u in data.get("units") or []:
        role = str(u.get("role") or "").upper()
        header = f"--- [seq {u.get('seq')}] {role}"
        if u.get("tool_name"):
            header += f" ({u['tool_name']})"
        lines.append(header)
        lines.append(str(u.get("content") or ""))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _session_where(
    config: Config,
    *,
    workspaces: Sequence[str] | None,
    exclude_workspaces: Sequence[str] | None,
) -> tuple[list[str], list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if workspaces is not None:
        if not workspaces:
            clauses.append("false")
        else:
            clauses.append("workspace = ANY(%s)")
            params.append(list(workspaces))
    if exclude_workspaces:
        clauses.append("NOT (workspace = ANY(%s))")
        params.append(list(exclude_workspaces))
    return clauses, params


def list_sessions(
    conn,
    config: Config,
    *,
    workspaces: Sequence[str] | None = None,
    exclude_workspaces: Sequence[str] | None = None,
    recent: int = 20,
) -> list[dict[str, Any]]:
    clauses, params = _session_where(
        config,
        workspaces=workspaces,
        exclude_workspaces=exclude_workspaces,
    )
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"""
        SELECT session_id, title, directory, workspace, root_session_id,
               source_created_at, source_updated_at, message_count, chunk_count
        FROM sessions
        {where}
        ORDER BY source_updated_at DESC NULLS LAST, session_id DESC
        LIMIT %s
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, [*params, int(recent)])
        return [dict(r) for r in cur.fetchall()]


def workspace_counts(conn) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT workspace,
                   count(*) AS sessions,
                   coalesce(sum(chunk_count), 0) AS chunks
            FROM sessions
            GROUP BY workspace
            ORDER BY workspace
            """
        )
        for ws, sessions, chunks in cur.fetchall():
            out[ws] = {"sessions": int(sessions), "chunks": int(chunks)}
        cur.execute(
            """
            SELECT s.workspace, count(c.id), count(c.embedding)
            FROM sessions s
            LEFT JOIN chunks c ON c.session_id = s.session_id
            GROUP BY s.workspace
            """
        )
        for ws, total_chunks, embedded in cur.fetchall():
            info = out.setdefault(ws, {"sessions": 0, "chunks": 0})
            info["chunks_rows"] = int(total_chunks)
            info["embedded"] = int(embedded)
    return out


def status(conn, config: Config) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute("select count(*), coalesce(sum(chunk_count),0) from sessions")
        sessions, chunks = cur.fetchone()
        cur.execute("select count(*), count(embedding) from chunks")
        chunk_rows, embedded = cur.fetchone()
        cur.execute("select key, value from meta order by key")
        meta = dict(cur.fetchall())
    return {
        "database": config.dsn,
        "config_path": str(config.source_path) if config.source_path else None,
        "sessions": int(sessions),
        "chunks_indexed": int(chunks),
        "chunk_rows": int(chunk_rows),
        "embedded_chunks": int(embedded),
        "meta": meta,
        "workspaces": workspace_counts(conn),
    }
