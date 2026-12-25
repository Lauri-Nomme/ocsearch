from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone


class TimeParseError(ValueError):
    pass


_REL_RE = re.compile(r"^(\d+)([smhdw])$", re.IGNORECASE)


def parse_time_bound(value: str | None) -> datetime | None:
    """Parse an ISO date/time, epoch seconds/ms, or relative duration like 30d/12h."""
    if value is None:
        return None
    raw = value.strip()
    if not raw or raw.lower() == "now":
        return datetime.now(timezone.utc)
    m = _REL_RE.match(raw)
    if m:
        n = int(m.group(1))
        unit = m.group(2).lower()
        delta = {
            "s": timedelta(seconds=n),
            "m": timedelta(minutes=n),
            "h": timedelta(hours=n),
            "d": timedelta(days=n),
            "w": timedelta(weeks=n),
        }[unit]
        return datetime.now(timezone.utc) - delta
    if re.fullmatch(r"\d{10,13}", raw):
        n = int(raw)
        if len(raw) >= 13:
            n = n / 1000.0
        return datetime.fromtimestamp(n, tz=timezone.utc)
    iso = raw
    if iso.endswith("Z"):
        iso = iso[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError as exc:
        raise TimeParseError(
            f"invalid time {value!r}; use ISO date/time, epoch, or relative like 30d/12h"
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
