from __future__ import annotations

import logging
import time
from typing import Callable, Sequence

import requests

from .config import Config
from .db import vector_literal

log = logging.getLogger("ocsearch.embed")


class EmbeddingError(RuntimeError):
    pass


class OllamaEmbedder:
    def __init__(self, config: Config):
        self.base_url = config.embedding.base_url.rstrip("/")
        self.model = config.embedding.model
        self.dim = int(config.embedding.dim)
        self.timeout = float(config.embedding.timeout)
        self._session = requests.Session()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/api/embed"
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                res = self._session.post(
                    url,
                    json={"model": self.model, "input": list(texts)},
                    timeout=self.timeout,
                )
                if res.status_code >= 400:
                    raise EmbeddingError(
                        f"Ollama returned HTTP {res.status_code}: {res.text[:300]}"
                    )
                data = res.json()
                vectors = data.get("embeddings")
                if not isinstance(vectors, list) or len(vectors) != len(texts):
                    raise EmbeddingError(
                        f"unexpected embedding response shape (wanted {len(texts)} vectors)"
                    )
                for vec in vectors:
                    if not isinstance(vec, list) or len(vec) != self.dim:
                        got = len(vec) if isinstance(vec, list) else type(vec).__name__
                        raise EmbeddingError(
                            f"embedding dimension mismatch: got {got}, expected {self.dim} "
                            f"(check embedding.dim / model in config)"
                        )
                return [[float(x) for x in vec] for vec in vectors]
            except (requests.RequestException, ValueError, EmbeddingError) as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(attempt)
        raise EmbeddingError(f"embedding request failed: {last_exc}")


def embed_pending(
    conn,
    config: Config,
    *,
    roles: Sequence[str] | None = None,
    limit: int | None = None,
    batch_size: int | None = None,
    workspace: str | None = None,
    progress: Callable[[int, int | None], None] | None = None,
) -> int:
    embed_roles = list(roles) if roles is not None else list(config.embedding.roles)
    batch_size = int(batch_size or config.embedding.batch_size)
    batch_size = max(1, min(batch_size, 256))
    embedder = OllamaEmbedder(config)

    base_where = ["embedding IS NULL"]
    base_params: list[object] = []
    if embed_roles:
        base_where.append("role = ANY(%s)")
        base_params.append(embed_roles)
    if workspace:
        base_where.append("workspace = %s")
        base_params.append(workspace)
    where_sql = " AND ".join(base_where)

    with conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM chunks WHERE {where_sql}", base_params)
        total = int(cur.fetchone()[0])
        if limit is not None:
            total = min(total, int(limit))
        log.info(
            "embedding %s chunk(s) with %s (%s)...",
            total,
            config.embedding.model,
            ", ".join(embed_roles) if embed_roles else "all roles",
        )

    done = 0
    while done < total:
        take = min(batch_size, total - done)
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id, title, content
                FROM chunks
                WHERE {where_sql}
                ORDER BY id
                LIMIT %s
                """,
                [*base_params, take],
            )
            rows = cur.fetchall()
        if not rows:
            break
        texts = []
        for _chunk_id, title, content in rows:
            text = content
            if title:
                text = f"{title}\n{content}"
            texts.append(text[:6000])
        vectors = embedder.embed(texts)
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE chunks SET embedding = %s::vector, embedded_at = now() WHERE id = %s",
                [(vector_literal(vec), chunk_id) for (chunk_id, _t, _c), vec in zip(rows, vectors)],
            )
        conn.commit()
        done += len(rows)
        if progress:
            progress(done, total)
        else:
            log.info("embedded %s/%s chunks", done, total)
    return done
