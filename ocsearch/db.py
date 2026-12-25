from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

import psycopg2
import psycopg2.extras

from . import __version__
from .config import Config


class DatabaseError(RuntimeError):
    pass


def connect(config: Config):
    try:
        conn = psycopg2.connect(config.dsn, application_name="ocsearch")
    except psycopg2.Error as exc:
        raise DatabaseError(
            f"could not connect to PostgreSQL using dsn={config.dsn!r}: {exc}"
        ) from exc
    conn.autocommit = False
    return conn


def vector_literal(vec: Sequence[float]) -> str:
    return json.dumps([float(x) for x in vec], separators=(",", ":"))


def ms_to_datetime(ms: int | None) -> datetime | None:
    if ms is None:
        return None
    try:
        return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def require_extensions(cur) -> None:
    cur.execute(
        "select extname from pg_extension where extname in ('vector','pg_trgm','unaccent')"
    )
    present = {row[0] for row in cur.fetchall()}
    missing = {"vector", "pg_trgm", "unaccent"} - present
    if missing:
        raise DatabaseError(
            f"missing PostgreSQL extensions: {sorted(missing)}. "
            "Create them as superuser in the ocsearch DB, e.g. "
            "sudo -u postgres psql -d ocsearch -c 'create extension vector;'"
        )


def init_schema(conn, dim: int = 768, *, create_vector_index: bool = True) -> None:
    dim = int(dim)
    if not (1 <= dim <= 16000):
        raise DatabaseError(f"unreasonable embedding dimension: {dim}")
    with conn.cursor() as cur:
        require_extensions(cur)
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id text PRIMARY KEY,
                parent_id text,
                fork_session_id text,
                root_session_id text,
                title text,
                directory text,
                workspace text NOT NULL DEFAULT 'default',
                source_created_at timestamptz,
                source_updated_at timestamptz,
                source_created_ms bigint,
                source_updated_ms bigint,
                model text,
                agent text,
                message_count integer NOT NULL DEFAULT 0,
                chunk_count integer NOT NULL DEFAULT 0,
                indexed_at timestamptz NOT NULL DEFAULT now()
            );
            """
        )
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id bigserial PRIMARY KEY,
                chunk_key text NOT NULL UNIQUE,
                session_id text NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                message_id text NOT NULL,
                seq integer,
                part_ordinal integer NOT NULL DEFAULT 0,
                chunk_index integer NOT NULL DEFAULT 0,
                role text NOT NULL,
                part_type text NOT NULL,
                tool_name text,
                title text,
                directory text,
                workspace text NOT NULL,
                root_session_id text,
                created_at timestamptz,
                content text NOT NULL,
                content_hash text NOT NULL,
                search_vector tsvector GENERATED ALWAYS AS (
                    setweight(to_tsvector('simple', coalesce(title, '')), 'B') ||
                    setweight(to_tsvector('simple', coalesce(content, '')), 'A')
                ) STORED,
                embedding vector({dim}),
                embedded_at timestamptz
            );
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS sessions_workspace_idx ON sessions(workspace);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS sessions_updated_idx ON sessions(source_updated_at DESC);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS chunks_search_idx ON chunks USING gin(search_vector);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS chunks_workspace_idx ON chunks(workspace);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS chunks_session_seq_idx ON chunks(session_id, seq, part_ordinal, chunk_index);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS chunks_created_at_idx ON chunks(created_at DESC);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS chunks_content_hash_idx ON chunks(content_hash);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS chunks_unembedded_idx ON chunks(id) WHERE embedding IS NULL;"
        )
        if create_vector_index:
            cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx ON chunks "
                "USING hnsw (embedding vector_cosine_ops);"
            )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key text PRIMARY KEY,
                value text NOT NULL
            );
            """
        )
        cur.execute(
            "INSERT INTO meta(key, value) VALUES ('schema_version', '1') "
            "ON CONFLICT (key) DO NOTHING;"
        )
        cur.execute(
            "INSERT INTO meta(key, value) VALUES ('app_version', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = excluded.value;",
            (__version__,),
        )
    conn.commit()


def drop_vector_index(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw_idx")
    conn.commit()


def create_vector_index(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("SET LOCAL maintenance_work_mem = '1GB'")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx ON chunks "
            "USING hnsw (embedding vector_cosine_ops)"
        )
    conn.commit()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def epoch_ms() -> int:
    return int(time.time() * 1000)
