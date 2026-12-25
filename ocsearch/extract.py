from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .config import canonical_path

DEFAULT_OPENCODE_DB = Path.home() / ".local/share/opencode/opencode.db"

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._~+/=-]+"),
        r"\1<redacted>",
    ),
    (
        re.compile(
            r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token|"
            r"refresh[_-]?token|auth[_-]?token|TOKEN_TINDER|MYSQL_PASSWORD|"
            r"MYSQL_ROOT_PASSWORD|ADMIN_TOKEN|DATABASE_URL)\b"
            r"(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;&]+)"
        ),
        r"\1\2<redacted>",
    ),
    (
        re.compile(r'(<string name="TOKEN_TINDER">)[^<]+(</string>)'),
        r"\1<redacted>\2",
    ),
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?"
            r"-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
        "<redacted-private-key>",
    ),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "<redacted-jwt>",
    ),
    (
        re.compile(r"(?P<scheme>https?://)(?P<user>[^/\s:@]+):(?P<pass>[^/\s@]+)@"),
        r"\g<scheme><redacted>@",
    ),
    (
        re.compile(r"(?i)([?&](?:token|key|secret|auth|access_token)=)[^&\s]+"),
        r"\1<redacted>",
    ),
]


def redact_secrets(text: str) -> str:
    if not text:
        return text
    for pattern, repl in _SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def truncate_middle(text: str, max_chars: int | None) -> str:
    if max_chars is None or max_chars <= 0 or len(text) <= max_chars:
        return text
    head = max(1, int(max_chars * 2 / 3))
    tail = max(0, max_chars - head)
    omitted = len(text) - head - tail
    marker = f"\n... [truncated {omitted} chars] ...\n"
    return text[:head] + marker + (text[-tail:] if tail else "")


@dataclass
class SessionMeta:
    session_id: str
    title: str
    directory: str
    parent_id: str | None
    fork_session_id: str | None
    root_session_id: str
    time_created_ms: int | None
    time_updated_ms: int | None
    model: str | None
    agent: str | None


@dataclass
class Unit:
    session_id: str
    message_id: str
    seq: int
    part_ordinal: int
    timestamp_ms: int | None
    role: str
    part_type: str
    content: str
    tool_name: str | None = None
    content_hash: str = ""

    def __post_init__(self) -> None:
        # PostgreSQL text columns cannot store NUL bytes.
        self.content = self.content.replace("\x00", "")
        if not self.content_hash:
            self.content_hash = hashlib.sha256(self.content.encode("utf-8")).hexdigest()


def open_opencode_db(path: str | os.PathLike[str] | None = None) -> sqlite3.Connection:
    db_path = Path(path).expanduser() if path else DEFAULT_OPENCODE_DB
    if not db_path.exists():
        raise FileNotFoundError(f"OpenCode database not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _json_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return obj if isinstance(obj, dict) else {}


def _render_input(inp: Any, limit: int = 2000) -> str:
    if inp is None:
        return ""
    if isinstance(inp, str):
        return truncate_middle(inp, limit)
    if isinstance(inp, dict):
        lines: list[str] = []
        for key, value in inp.items():
            if value is None:
                continue
            if isinstance(value, str):
                rendered = truncate_middle(value, limit)
            elif isinstance(value, (int, float, bool)):
                rendered = str(value)
            else:
                try:
                    rendered = json.dumps(value, ensure_ascii=False)
                except (TypeError, ValueError):
                    rendered = str(value)
                rendered = truncate_middle(rendered, limit)
            lines.append(f"{key}: {rendered}")
        return truncate_middle("\n".join(lines), limit)
    try:
        return truncate_middle(json.dumps(inp, ensure_ascii=False), limit)
    except (TypeError, ValueError):
        return truncate_middle(str(inp), limit)


def _collect_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") == "file":
                    name = item.get("filename") or item.get("path") or "attachment"
                    parts.append(f"[file: {name}]")
                elif item.get("type") == "image":
                    parts.append("[image]")
        return "\n".join(parts)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        try:
            return json.dumps(content, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(content)
    return str(content)


def _format_tool(
    name: str,
    state: dict[str, Any],
    *,
    output_limit: int | None,
) -> tuple[str, str]:
    inp = state.get("input")
    if inp is None:
        inp = state.get("args")
    output = state.get("content")
    if output is None:
        output = state.get("output")
    if output is None:
        output = state.get("result")
    input_text = _render_input(inp)
    output_text = _collect_text(output).strip()
    output_text = truncate_middle(output_text, output_limit)
    metadata = state.get("metadata") if isinstance(state.get("metadata"), dict) else {}
    status = state.get("status") or metadata.get("status")
    exit_code = metadata.get("exit")
    lines = [f"Tool: {name or 'tool'}"]
    if status or exit_code is not None:
        status_line = f"Status: {status or 'unknown'}"
        if exit_code is not None:
            status_line += f" (exit {exit_code})"
        lines.append(status_line)
    if input_text:
        lines.append("Input:\n" + input_text)
    if output_text:
        lines.append("Output:\n" + output_text)
    return "\n".join(lines), (name or "tool")


def _extract_from_content_items(
    items: Any,
    *,
    output_limit: int | None,
) -> Iterable[tuple[str, str, str, str | None]]:
    """Yield (role, part_type, content, tool_name) from inline content arrays."""
    if not isinstance(items, list):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind in ("text", "output_text"):
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                yield ("assistant", "text", text, None)
        elif kind in ("tool", "tool_use", "tool_call"):
            name = item.get("name") or item.get("tool") or "tool"
            state = item.get("state")
            if not isinstance(state, dict):
                state = {
                    "input": item.get("input") or item.get("args"),
                    "content": item.get("content") or item.get("output") or item.get("result"),
                    "metadata": item.get("metadata") or {},
                    "status": item.get("status"),
                }
            text, tool_name = _format_tool(str(name), state, output_limit=output_limit)
            yield ("tool", "tool", text, tool_name)
        elif kind in ("reasoning", "thinking"):
            continue


def _extract_tool_part(
    data: dict[str, Any], output_limit: int | None
) -> tuple[str, str] | None:
    name = str(data.get("name") or data.get("tool") or "tool")
    state = data.get("state")
    if not isinstance(state, dict):
        state = {
            "input": data.get("input") or data.get("args"),
            "content": data.get("content") or data.get("output") or data.get("result"),
            "metadata": data.get("metadata") or {},
            "status": data.get("status"),
        }
    text, tool_name = _format_tool(name, state, output_limit=output_limit)
    return text, tool_name


def _part_timestamp(part_data: dict[str, Any], column_ts: int | None) -> int | None:
    t = part_data.get("time")
    if isinstance(t, dict):
        created = t.get("created")
        if isinstance(created, (int, float)):
            return int(created)
    return int(column_ts) if isinstance(column_ts, (int, float)) else None


def fetch_all_session_meta(conn: sqlite3.Connection) -> dict[str, SessionMeta]:
    rows = conn.execute(
        """
        select id, title, directory, parent_id, fork_session_id,
               time_created, time_updated, model, agent
        from session_v2
        """
    ).fetchall()
    raw: dict[str, dict[str, Any]] = {}
    for row in rows:
        (
            sid,
            title,
            directory,
            parent_id,
            fork_id,
            created,
            updated,
            model,
            agent,
        ) = row
        raw[sid] = {
            "title": title or "",
            "directory": canonical_path(directory) if directory else "",
            "parent_id": parent_id,
            "fork_session_id": fork_id,
            "time_created": created,
            "time_updated": updated,
            "model": model,
            "agent": agent,
        }

    roots: dict[str, str] = {}

    def root_of(sid: str) -> str:
        if sid in roots:
            return roots[sid]
        cur = sid
        seen: set[str] = set()
        while cur not in seen:
            seen.add(cur)
            info = raw.get(cur)
            if not info:
                break
            parent = info.get("fork_session_id") or info.get("parent_id")
            if not parent or parent not in raw:
                break
            cur = parent
        for item in seen:
            roots[item] = cur
        return cur

    result: dict[str, SessionMeta] = {}
    for sid, info in raw.items():
        result[sid] = SessionMeta(
            session_id=sid,
            title=info["title"],
            directory=info["directory"],
            parent_id=info["parent_id"],
            fork_session_id=info["fork_session_id"],
            root_session_id=root_of(sid),
            time_created_ms=info["time_created"],
            time_updated_ms=info["time_updated"],
            model=info["model"],
            agent=info["agent"],
        )
    return result


def fetch_session_meta(conn: sqlite3.Connection, session_id: str) -> SessionMeta | None:
    row = conn.execute(
        """
        select id, title, directory, parent_id, fork_session_id,
               time_created, time_updated, model, agent
        from session_v2 where id = ?
        """,
        (session_id,),
    ).fetchone()
    if not row:
        return None
    (
        sid,
        title,
        directory,
        parent_id,
        fork_id,
        created,
        updated,
        model,
        agent,
    ) = row
    return SessionMeta(
        session_id=sid,
        title=title or "",
        directory=canonical_path(directory) if directory else "",
        parent_id=parent_id,
        fork_session_id=fork_id,
        root_session_id=fork_id or parent_id or sid,
        time_created_ms=created,
        time_updated_ms=updated,
        model=model,
        agent=agent,
    )


def extract_units(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    seq_min: int | None = None,
    seq_max: int | None = None,
    tool_output_limit: int | None = 6000,
) -> list[Unit]:
    msg_sql = """
        select id, type, seq, time_created, data
        from session_message
        where session_id = ?
    """
    params: list[Any] = [session_id]
    if seq_min is not None:
        msg_sql += " and seq >= ?"
        params.append(seq_min)
    if seq_max is not None:
        msg_sql += " and seq <= ?"
        params.append(seq_max)
    msg_sql += " order by seq, id"
    try:
        messages = conn.execute(msg_sql, params).fetchall()
    except sqlite3.Error:
        messages = conn.execute(
            "select id, type, seq, time_created, data from session_message "
            "where session_id = ? order by seq, id",
            (session_id,),
        ).fetchall()

    if not messages:
        return []

    message_ids = [row[0] for row in messages]
    parts_by_message: dict[str, list[tuple[int, str, int, Any]]] = {}
    if len(message_ids) <= 500:
        placeholders = ",".join("?" for _ in message_ids)
        part_rows = conn.execute(
            f"""
            select message_id, ordinal, type, time_created, data
            from session_part
            where session_id = ? and type in ('text','tool')
              and message_id in ({placeholders})
            order by message_id, ordinal
            """,
            [session_id, *message_ids],
        ).fetchall()
    else:
        part_rows = conn.execute(
            """
            select message_id, ordinal, type, time_created, data
            from session_part
            where session_id = ? and type in ('text','tool')
            order by message_id, ordinal
            """,
            (session_id,),
        ).fetchall()
    for row in part_rows:
        message_id, ordinal, ptype, col_ts, raw = row
        parts_by_message.setdefault(message_id, []).append(
            (int(ordinal), str(ptype), col_ts, raw)
        )

    units: list[Unit] = []
    for (msg_id, msg_type, seq, col_ts, raw_msg) in messages:
        msg_data = _json_obj(raw_msg)
        msg_time = msg_data.get("time")
        msg_ts = (
            int(msg_time.get("created"))
            if isinstance(msg_time, dict) and isinstance(msg_time.get("created"), (int, float))
            else int(col_ts) if isinstance(col_ts, (int, float)) else None
        )

        if msg_type == "user":
            text = msg_data.get("text")
            if not isinstance(text, str):
                text = _collect_text(msg_data.get("content"))
            text = redact_secrets(text.strip())
            if text:
                units.append(
                    Unit(
                        session_id=session_id,
                        message_id=msg_id,
                        seq=int(seq or 0),
                        part_ordinal=0,
                        timestamp_ms=msg_ts,
                        role="user",
                        part_type="text",
                        content=text,
                    )
                )
            continue

        if msg_type != "assistant":
            continue

        parts = parts_by_message.get(msg_id)
        if parts:
            for ordinal, ptype, part_col_ts, raw_part in parts:
                part_data = _json_obj(raw_part)
                p_ts = _part_timestamp(part_data, part_col_ts)
                if ptype == "text":
                    text = part_data.get("text")
                    if isinstance(text, str):
                        text = redact_secrets(text.strip())
                        if text:
                            units.append(
                                Unit(
                                    session_id=session_id,
                                    message_id=msg_id,
                                    seq=int(seq or 0),
                                    part_ordinal=ordinal,
                                    timestamp_ms=p_ts,
                                    role="assistant",
                                    part_type="text",
                                    content=text,
                                )
                            )
                elif ptype == "tool":
                    tool = _extract_tool_part(part_data, tool_output_limit)
                    if tool:
                        text, tool_name = tool
                        text = redact_secrets(text.strip())
                        if text:
                            units.append(
                                Unit(
                                    session_id=session_id,
                                    message_id=msg_id,
                                    seq=int(seq or 0),
                                    part_ordinal=ordinal,
                                    timestamp_ms=p_ts,
                                    role="tool",
                                    part_type="tool",
                                    content=text,
                                    tool_name=tool_name,
                                )
                            )
            continue

        # Fallback for older rows whose assistant content lives in message.data.content
        for index, (role, ptype, text, tool_name) in enumerate(
            _extract_from_content_items(
                msg_data.get("content"), output_limit=tool_output_limit
            )
        ):
            text = redact_secrets(text.strip())
            if not text:
                continue
            units.append(
                Unit(
                    session_id=session_id,
                    message_id=msg_id,
                    seq=int(seq or 0),
                    part_ordinal=index,
                    timestamp_ms=msg_ts,
                    role=role,
                    part_type=ptype,
                    content=text,
                    tool_name=tool_name,
                )
            )
    return units


def chunk_text(text: str, *, max_chars: int = 1800, overlap: int = 200) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            window_start = start + max_chars // 2
            cut = text.rfind("\n", window_start, end)
            if cut < window_start:
                cut = text.rfind(" ", window_start, end)
            if cut > window_start:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks
