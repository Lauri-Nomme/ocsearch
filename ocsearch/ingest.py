from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Callable

import psycopg2.extras

from . import db as dbmod
from .config import Config
from .embed import embed_pending
from .extract import (
    DEFAULT_OPENCODE_DB,
    chunk_text,
    extract_units,
    fetch_all_session_meta,
    fetch_session_meta,
    open_opencode_db,
)

log = logging.getLogger("ocsearch.ingest")


class IngestError(RuntimeError):
    pass


def _chunk_rows(
    config: Config,
    meta,
    units,
    workspace: str,
    *,
    max_chars: int,
    overlap: int,
):
    rows = []
    for unit in units:
        pieces = chunk_text(unit.content, max_chars=max_chars, overlap=overlap)
        for idx, content in enumerate(pieces):
            chunk_key = (
                f"{unit.session_id}:{unit.message_id}:{unit.part_ordinal}:{idx}"
            )
            created = dbmod.ms_to_datetime(unit.timestamp_ms or meta.time_created_ms)
            rows.append(
                (
                    chunk_key,
                    unit.session_id,
                    unit.message_id,
                    unit.seq,
                    unit.part_ordinal,
                    idx,
                    unit.role,
                    unit.part_type,
                    unit.tool_name,
                    meta.title,
                    meta.directory,
                    workspace,
                    meta.root_session_id,
                    created,
                    content,
                    hashlib.sha256(content.encode("utf-8")).hexdigest(),
                )
            )
    return rows


def _upsert_session(cur, meta, workspace: str, message_count: int, chunk_count: int) -> None:
    cur.execute(
        """
        INSERT INTO sessions (
            session_id, parent_id, fork_session_id, root_session_id,
            title, directory, workspace,
            source_created_at, source_updated_at,
            source_created_ms, source_updated_ms,
            model, agent, message_count, chunk_count, indexed_at
        ) VALUES (
            %s, %s, %s, %s,
            %s, %s, %s,
            %s, %s,
            %s, %s,
            %s, %s, %s, %s, now()
        )
        ON CONFLICT (session_id) DO UPDATE SET
            parent_id = EXCLUDED.parent_id,
            fork_session_id = EXCLUDED.fork_session_id,
            root_session_id = EXCLUDED.root_session_id,
            title = EXCLUDED.title,
            directory = EXCLUDED.directory,
            workspace = EXCLUDED.workspace,
            source_created_at = EXCLUDED.source_created_at,
            source_updated_at = EXCLUDED.source_updated_at,
            source_created_ms = EXCLUDED.source_created_ms,
            source_updated_ms = EXCLUDED.source_updated_ms,
            model = EXCLUDED.model,
            agent = EXCLUDED.agent,
            message_count = EXCLUDED.message_count,
            chunk_count = EXCLUDED.chunk_count,
            indexed_at = now()
        """,
        (
            meta.session_id,
            meta.parent_id,
            meta.fork_session_id,
            meta.root_session_id,
            meta.title,
            meta.directory,
            workspace,
            dbmod.ms_to_datetime(meta.time_created_ms),
            dbmod.ms_to_datetime(meta.time_updated_ms),
            meta.time_created_ms,
            meta.time_updated_ms,
            meta.model,
            meta.agent,
            message_count,
            chunk_count,
        ),
    )


def ingest_sessions(
    config: Config,
    *,
    reindex: bool = False,
    session_id: str | None = None,
    workspace: str | None = None,
    limit: int | None = None,
    since: datetime | None = None,
    opencode_db: str | Path | None = None,
    max_chars: int = 1800,
    overlap: int = 200,
    tool_output_limit: int | None = 6000,
    embed: bool = False,
    embed_roles: list[str] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, int]:
    def emit(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            log.info("%s", msg)

    pg = dbmod.connect(config)
    try:
        dbmod.init_schema(pg, config.embedding.dim)
    except Exception:
        pg.close()
        raise

    sqlite = open_opencode_db(opencode_db or DEFAULT_OPENCODE_DB)
    try:
        if session_id:
            meta = fetch_session_meta(sqlite, session_id)
            if not meta:
                raise IngestError(f"session not found in OpenCode DB: {session_id}")
            metas = [meta]
        else:
            metas = list(fetch_all_session_meta(sqlite).values())

        # Compute workspace for every session; workspace config changes should trigger reindex.
        targets = []
        for meta in metas:
            ws = config.workspace_for_session(meta.directory, meta.title)
            if workspace and ws != workspace:
                continue
            if since is not None:
                updated = dbmod.ms_to_datetime(meta.time_updated_ms)
                if updated is None or updated < since:
                    continue
            targets.append((meta, ws))
        # Recent sessions first so incremental usage becomes useful immediately.
        targets.sort(key=lambda item: item[0].time_updated_ms or 0, reverse=True)

        existing: dict[str, tuple[int | None, str | None]] = {}
        with pg.cursor() as cur:
            cur.execute("SELECT session_id, source_updated_ms, workspace FROM sessions")
            for sid, updated_ms, ws in cur.fetchall():
                existing[sid] = (updated_ms, ws)

        dirty = []
        for meta, ws in targets:
            old = existing.get(meta.session_id)
            if reindex or old is None or old[0] != meta.time_updated_ms or old[1] != ws:
                dirty.append((meta, ws))
        if limit is not None:
            dirty = dirty[: max(0, int(limit))]

        emit(
            f"{len(metas)} sessions scanned; {len(targets)} in scope; "
            f"{len(dirty)} to index; {len(targets) - len(dirty)} up to date"
        )
        stats = {"sessions": 0, "chunks": 0, "errors": 0}
        total = len(dirty)
        for idx, (meta, ws) in enumerate(dirty, start=1):
            try:
                units = extract_units(
                    sqlite,
                    meta.session_id,
                    tool_output_limit=tool_output_limit,
                )
                rows = _chunk_rows(
                    config,
                    meta,
                    units,
                    ws,
                    max_chars=max_chars,
                    overlap=overlap,
                )
                msg_count = len({u.message_id for u in units})
                with pg.cursor() as cur:
                    _upsert_session(cur, meta, ws, msg_count, len(rows))
                    cur.execute("DELETE FROM chunks WHERE session_id = %s", (meta.session_id,))
                    if rows:
                        psycopg2.extras.execute_values(
                            cur,
                            """
                            INSERT INTO chunks (
                                chunk_key, session_id, message_id, seq, part_ordinal,
                                chunk_index, role, part_type, tool_name, title,
                                directory, workspace, root_session_id, created_at,
                                content, content_hash
                            ) VALUES %s
                            """,
                            rows,
                            page_size=500,
                        )
                pg.commit()
                stats["sessions"] += 1
                stats["chunks"] += len(rows)
                if total <= 20 or idx % 25 == 0 or idx == total:
                    emit(
                        f"[{idx}/{total}] {meta.session_id} [{ws}] "
                        f"{len(units)} units -> {len(rows)} chunks "
                        f"({meta.title[:60]!r})"
                    )
            except Exception as exc:
                pg.rollback()
                stats["errors"] += 1
                log.exception("failed to ingest session %s", meta.session_id)
                if total <= 20:
                    emit(f"[{idx}/{total}] FAILED {meta.session_id}: {exc}")
        emit(
            f"ingested {stats['sessions']} session(s), {stats['chunks']} chunk(s), "
            f"{stats['errors']} error(s)"
        )
        if embed:
            embedded = embed_pending(
                pg,
                config,
                roles=embed_roles,
                progress=lambda done, tot: emit(f"embedded {done}/{tot} chunks")
                if done % (config.embedding.batch_size * 10) == 0 or done == tot
                else None,
            )
            stats["embedded"] = embedded
            emit(f"embedded {embedded} new chunk(s)")
        return stats
    finally:
        sqlite.close()
        pg.close()
