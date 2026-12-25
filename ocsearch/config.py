from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = (
    Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    / "ocsearch"
    / "config.toml"
)
DEFAULT_DSN = os.environ.get("OCSEARCH_DSN", "dbname=ocsearch")


class ConfigError(RuntimeError):
    pass


def canonical_path(path: str | os.PathLike[str] | None) -> str:
    if not path:
        return ""
    p = os.path.expanduser(str(path))
    return os.path.realpath(p).rstrip("/") or "/"


def _is_under_dir(path: str, root: str) -> bool:
    if not path or not root:
        return False
    if root == "/":
        return path.startswith("/")
    return path == root or path.startswith(root + os.sep)


@dataclass
class WorkspaceRule:
    name: str
    paths: list[str] = field(default_factory=list)
    title_regex: list[str] = field(default_factory=list)
    compiled_title_regex: list[re.Pattern[str]] = field(default_factory=list, init=False, repr=False)
    resolved_paths: list[str] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.paths = [str(p) for p in (self.paths or [])]
        self.title_regex = [str(p) for p in (self.title_regex or [])]
        self.resolved_paths = [canonical_path(p) for p in self.paths if str(p).strip()]
        compiled: list[re.Pattern[str]] = []
        for pattern in self.title_regex:
            try:
                compiled.append(re.compile(pattern))
            except re.error as exc:
                raise ConfigError(
                    f"workspace {self.name!r}: invalid title regex {pattern!r}: {exc}"
                ) from exc
        self.compiled_title_regex = compiled

    def longest_path_match(self, canonical_dir: str) -> int:
        best = -1
        for root in self.resolved_paths:
            if _is_under_dir(canonical_dir, root):
                best = max(best, len(root))
        return best

    def title_matches(self, title: str) -> bool:
        if not title:
            return False
        return any(rx.search(title) for rx in self.compiled_title_regex)


@dataclass
class EmbeddingConfig:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "nomic-embed-text"
    dim: int = 768
    batch_size: int = 32
    concurrency: int = 1
    timeout: float = 120.0
    roles: list[str] = field(default_factory=lambda: ["user", "assistant"])


@dataclass
class SearchConfig:
    limit: int = 10


@dataclass
class Config:
    dsn: str = DEFAULT_DSN
    workspaces: dict[str, WorkspaceRule] = field(default_factory=dict)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    source_path: Path | None = None

    @property
    def workspace_names(self) -> list[str]:
        return list(self.workspaces.keys()) + ["default"]

    def workspace_for_session(self, directory: str | None, title: str | None) -> str:
        """Classify a session: cwd path match (longest prefix) first, then title regex, else default."""
        canon = canonical_path(directory) if directory else ""
        best_name: str | None = None
        best_len = -1
        if canon:
            for rule in self.workspaces.values():
                plen = rule.longest_path_match(canon)
                if plen > best_len:
                    best_len = plen
                    best_name = rule.name
        if best_len >= 0 and best_name:
            return best_name
        for rule in self.workspaces.values():
            if rule.title_matches(title or ""):
                return rule.name
        return "default"

    def workspace_for_cwd(self, cwd: str | os.PathLike[str] | None = None) -> str:
        """Determine the active workspace from a shell cwd using path rules only."""
        canon = canonical_path(cwd or os.getcwd())
        best_name: str | None = None
        best_len = -1
        for rule in self.workspaces.values():
            plen = rule.longest_path_match(canon)
            if plen > best_len:
                best_len = plen
                best_name = rule.name
        if best_len >= 0 and best_name:
            return best_name
        return "default"


def _as_str_list(value: Any, key: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return list(value)
    raise ConfigError(f"{key} must be a string or list of strings")


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    cfg_path = Path(path).expanduser() if path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            with cfg_path.open("rb") as f:
                raw = tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"invalid TOML in {cfg_path}: {exc}") from exc

    db_section = raw.get("database") if isinstance(raw.get("database"), dict) else {}
    dsn = str(raw.get("dsn") or db_section.get("dsn") or DEFAULT_DSN)

    emb_raw = raw.get("embedding") if isinstance(raw.get("embedding"), dict) else {}
    roles = _as_str_list(emb_raw.get("roles", ["user", "assistant"]), "embedding.roles")
    embedding = EmbeddingConfig(
        base_url=str(emb_raw.get("base_url", "http://127.0.0.1:11434")).rstrip("/"),
        model=str(emb_raw.get("model", "nomic-embed-text")),
        dim=int(emb_raw.get("dim", 768)),
        batch_size=int(emb_raw.get("batch_size", 32)),
        concurrency=int(emb_raw.get("concurrency", 1)),
        timeout=float(emb_raw.get("timeout", 120.0)),
        roles=roles,
    )

    search_raw = raw.get("search") if isinstance(raw.get("search"), dict) else {}
    search = SearchConfig(limit=int(search_raw.get("limit", 10)))

    workspaces: dict[str, WorkspaceRule] = {}
    ws_raw = raw.get("workspaces") if isinstance(raw.get("workspaces"), dict) else {}
    for name, value in ws_raw.items():
        if name == "default":
            raise ConfigError("'default' is an implicit workspace and must not be configured")
        if not isinstance(value, dict):
            raise ConfigError(f"workspaces.{name} must be a table")
        workspaces[name] = WorkspaceRule(
            name=name,
            paths=_as_str_list(value.get("paths"), f"workspaces.{name}.paths"),
            title_regex=_as_str_list(
                value.get("title_regex"), f"workspaces.{name}.title_regex"
            ),
        )

    return Config(
        dsn=dsn,
        workspaces=workspaces,
        embedding=embedding,
        search=search,
        source_path=cfg_path if cfg_path.exists() else None,
    )
