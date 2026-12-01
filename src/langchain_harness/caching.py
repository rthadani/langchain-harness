"""Workspace-scoped answer cache for the harness.

Repeating a question in the same workspace should skip rediscovery and
planning by injecting the earlier turn's full work (question, tool calls with
arguments, tool results, and final answer) into the prompt as a bootstrap
reference. The agent always runs normally and re-executes tools against
current state, so cached material is context, never a verbatim result. Cached
answers are TTL-bounded and scoped per workspace (or per server user).

Nothing in this module may break a turn: lookups, stores, embedding, migration,
and close all log a warning and return/fall through instead of raising.
"""

from __future__ import annotations

import array
import asyncio
import json
import logging
import re
import sqlite3
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import aiosqlite

logger = logging.getLogger(__name__)

_BOOTSTRAP_PREFIX = (
    "[Bootstrap reference: an earlier near-identical question in this workspace was "
    "answered as below. Reuse the approach and query/tool shapes, substitute the "
    "parameters that differ, RE-EXECUTE every tool call against current data, and "
    "derive a fresh answer. The cached material is context, not a result to copy.]"
)
_MAX_BOOTSTRAP_ANSWER_CHARS = 4000
_MAX_TOOL_RESULT_CHARS = 2000
_MAX_TOOL_TRACE_ENTRIES = 8
_MAX_TOOL_TRACE_CHARS = 6000
_EMBED_INPUT_CHARS = 8000
_EMBED_COOLDOWN_SECONDS = 300
_RECENT_ROWS = 200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answer_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    question TEXT NOT NULL,
    question_norm TEXT NOT NULL,
    answer TEXT NOT NULL,
    model TEXT,
    tool_trace TEXT,
    embedding_model TEXT,
    embedding BLOB,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_answer_cache_scope_norm
    ON answer_cache(scope, question_norm);
"""

_MIGRATE_SQL = "ALTER TABLE answer_cache ADD COLUMN tool_trace TEXT"

_EXACT_SQL = (
    "SELECT question, answer, tool_trace FROM answer_cache "
    "WHERE scope = ? AND question_norm = ? AND created_at >= ? "
    "ORDER BY created_at DESC LIMIT 1"
)
_EMBEDDING_SQL = (
    "SELECT question, answer, tool_trace, embedding FROM answer_cache "
    "WHERE scope = ? AND embedding_model = ? AND embedding IS NOT NULL "
    "AND created_at >= ? ORDER BY created_at DESC"
)
_RECENT_SQL = (
    "SELECT question, answer, question_norm, tool_trace FROM answer_cache "
    "WHERE scope = ? AND created_at >= ? ORDER BY created_at DESC LIMIT ?"
)
_INSERT_SQL = (
    "INSERT INTO answer_cache "
    "(scope, question, question_norm, answer, model, tool_trace, embedding_model, embedding, created_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def normalize_question(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


@dataclass(frozen=True)
class CacheHit:
    """A cached turn matched to the current question.

    ``score`` is ``1.0`` for an exact normalized match and the similarity score
    for a near match. ``tool_trace`` is the earlier turn's tool calls and
    results (each ``{"name", "args", "result"}``), used as a bootstrap
    reference.
    """

    question: str
    answer: str
    score: float = 1.0
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


def bootstrap_prompt(prompt: str, hit: CacheHit) -> str:
    """Prepend a terse bootstrap reference to *prompt*.

    The reference carries the earlier question, its tool calls (name and args
    verbatim, results truncated), and its answer (truncated), so the agent can
    reuse the approach without redoing discovery. Every cap exists so a long
    cached turn cannot blow up the next model call's context.
    """
    answer = (
        hit.answer
        if len(hit.answer) <= _MAX_BOOTSTRAP_ANSWER_CHARS
        else hit.answer[:_MAX_BOOTSTRAP_ANSWER_CHARS]
    )
    trace = _format_tool_trace(hit.tool_trace)
    if trace:
        reference = (
            f"{_BOOTSTRAP_PREFIX}\n\n"
            f"Earlier question: {hit.question}\n\n"
            f"Earlier tool calls:\n{trace}\n\n"
            f"Earlier answer: {answer}"
        )
    else:
        reference = (
            f"{_BOOTSTRAP_PREFIX}\n\n"
            f"Earlier question: {hit.question}\n\n"
            f"Earlier answer: {answer}"
        )
    return f"{reference}\n\nCurrent question: {prompt}"


def _format_tool_trace(trace: list[dict[str, Any]]) -> str:
    """Render a tool trace as a terse text block, capped per entry and in total."""
    lines: list[str] = []
    total = 0
    for entry in trace[:_MAX_TOOL_TRACE_ENTRIES]:
        name = str(entry.get("name", "unknown"))
        result = entry.get("result")
        result_text = "" if result is None else str(result)
        if len(result_text) > _MAX_TOOL_RESULT_CHARS:
            result_text = result_text[:_MAX_TOOL_RESULT_CHARS]
        line = f"- {name}({json.dumps(entry.get('args'), default=str)})\n  result: {result_text}"
        if total + len(line) > _MAX_TOOL_TRACE_CHARS:
            break
        lines.append(line)
        total += len(line)
    return "\n".join(lines)


def _parse_tool_trace(raw: Any) -> list[dict[str, Any]]:
    """Parse a stored JSON tool trace into a list of dicts. Never raises."""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [entry for entry in parsed if isinstance(entry, dict)]


class Embedder:
    """Lazy ``OpenAIEmbeddings`` wrapper with a failure cooldown.

    The client is only built on first use so importing the cache does not
    require OpenAI credentials. After a failure, ``embed`` returns ``None``
    for a cooldown window (logging once) so a broken endpoint cannot stall
    every turn.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._api_key = api_key
        self._client: Any | None = None
        self._failed_at = 0.0

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self) -> Any:
        if self._client is None:
            from langchain_openai import OpenAIEmbeddings

            kwargs: dict[str, Any] = {"model": self._model}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            if self._api_key:
                kwargs["api_key"] = self._api_key
            self._client = OpenAIEmbeddings(**kwargs)
        return self._client

    async def embed(self, text: str) -> list[float] | None:
        """Embed *text*, or return ``None`` after a failure cooldown. Never raises."""
        if time.monotonic() - self._failed_at < _EMBED_COOLDOWN_SECONDS:
            return None
        try:
            client = self._get_client()
            vector = await asyncio.to_thread(client.embed_query, text[:_EMBED_INPUT_CHARS])
            return list(vector)
        except Exception as exc:  # noqa: BLE001
            self._failed_at = time.monotonic()
            logger.warning(
                "Answer-cache embedding failed; retrying after %ss: %s",
                _EMBED_COOLDOWN_SECONDS,
                exc,
            )
            return None


class AnswerCache:
    """TTL-bounded, scope-keyed cache of question/answer pairs in SQLite.

    Lookup order: exact normalized match (score 1.0, so it wins ordering), then
    cosine similarity over embeddings when an embedder is configured, then
    lexical similarity over the most recent rows. Any failure logs a warning
    and returns ``None``.
    """

    def __init__(
        self,
        db_path: Path,
        *,
        ttl_seconds: int = 3600,
        threshold: float = 0.9,
        embedder: Embedder | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds
        self.threshold = threshold
        self.embedder = embedder
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def _connect(self) -> aiosqlite.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(str(self.db_path))
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.executescript(_SCHEMA)
            await self._migrate(conn)
            await conn.commit()
            self._conn = conn
        return self._conn

    async def _migrate(self, conn: aiosqlite.Connection) -> None:
        """Add columns introduced after the original schema. Never raises."""
        try:
            await conn.execute(_MIGRATE_SQL)
        except sqlite3.OperationalError as exc:
            if "duplicate column" not in str(exc):
                logger.warning("Answer cache migration failed: %s", exc)

    async def lookup(self, scope: str, question: str) -> CacheHit | None:
        """Return a matching cached answer for *scope*/*question*, or ``None``."""
        norm = normalize_question(question)
        try:
            async with self._lock:
                conn = await self._connect()
                cutoff = time.time() - self.ttl_seconds
                row = await (await conn.execute(_EXACT_SQL, (scope, norm, cutoff))).fetchone()
                if row is not None:
                    return CacheHit(
                        str(row[0]),
                        str(row[1]),
                        score=1.0,
                        tool_trace=_parse_tool_trace(row[2]),
                    )

            if self.embedder is not None:
                vector = await self.embedder.embed(question)
                if vector is not None:
                    async with self._lock:
                        conn = await self._connect()
                        hit = await self._embedding_hit(conn, scope, cutoff, vector)
                        if hit is not None:
                            return hit

            async with self._lock:
                conn = await self._connect()
                return await self._lexical_hit(conn, scope, norm, cutoff)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Answer cache lookup failed: %s", exc)
            return None

    async def _embedding_hit(
        self,
        conn: aiosqlite.Connection,
        scope: str,
        cutoff: float,
        vector: list[float],
    ) -> CacheHit | None:
        rows = await (
            await conn.execute(
                _EMBEDDING_SQL, (scope, self.embedder.model_name, cutoff)
            )
        ).fetchall()
        best: tuple[float, str, str, Any] | None = None
        for question, answer, tool_trace, blob in rows:
            other = _unpack_vector(blob)
            score = _cosine(vector, other) if other is not None else None
            if score is not None and (best is None or score > best[0]):
                best = (score, str(question), str(answer), tool_trace)
        if best is not None and best[0] >= self.threshold:
            return CacheHit(
                best[1],
                best[2],
                score=best[0],
                tool_trace=_parse_tool_trace(best[3]),
            )
        return None

    async def _lexical_hit(
        self,
        conn: aiosqlite.Connection,
        scope: str,
        norm: str,
        cutoff: float,
    ) -> CacheHit | None:
        rows = await (
            await conn.execute(_RECENT_SQL, (scope, cutoff, _RECENT_ROWS))
        ).fetchall()
        best: tuple[float, str, str, Any] | None = None
        for question, answer, question_norm, tool_trace in rows:
            score = SequenceMatcher(None, norm, str(question_norm)).ratio()
            if best is None or score > best[0]:
                best = (score, str(question), str(answer), tool_trace)
        if best is not None and best[0] >= self.threshold:
            return CacheHit(
                best[1],
                best[2],
                score=best[0],
                tool_trace=_parse_tool_trace(best[3]),
            )
        return None

    async def store(
        self,
        scope: str,
        question: str,
        answer: str,
        *,
        model: str | None = None,
        tool_trace: list[dict[str, Any]] | None = None,
    ) -> None:
        """Persist a question/answer pair. Empty inputs are skipped. Never raises."""
        if not scope or not question or not answer:
            return
        norm = normalize_question(question)
        try:
            vector: list[float] | None = None
            embedding_model: str | None = None
            if self.embedder is not None:
                vector = await self.embedder.embed(question)
                if vector is not None:
                    embedding_model = self.embedder.model_name
            tool_trace_json = json.dumps(tool_trace) if tool_trace else None

            async with self._lock:
                conn = await self._connect()
                await conn.execute(
                    _INSERT_SQL,
                    (
                        scope,
                        question,
                        norm,
                        answer,
                        model,
                        tool_trace_json,
                        embedding_model,
                        _pack_vector(vector) if vector is not None else None,
                        time.time(),
                    ),
                )
                await conn.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Answer cache store failed: %s", exc)

    async def close(self) -> None:
        """Close the underlying connection, if any. Never raises."""
        async with self._lock:
            if self._conn is not None:
                try:
                    await self._conn.close()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Answer cache close failed: %s", exc)
                finally:
                    self._conn = None


def _pack_vector(vector: list[float]) -> bytes:
    """Pack a float vector as little-endian 32-bit floats."""
    return array.array("f", vector).tobytes()


def _unpack_vector(blob: bytes) -> list[float] | None:
    """Unpack float bytes; ``None`` when the blob is not a valid vector."""
    try:
        return list(array.array("f", blob))
    except (TypeError, ValueError):
        return None


def _cosine(a: list[float], b: list[float]) -> float | None:
    """Cosine similarity of two equal-length vectors, or ``None`` if degenerate."""
    if not a or not b or len(a) != len(b):
        return None
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return None
    return dot / (norm_a * norm_b)


def answer_cache_from_config(
    cache_config: Any,
    db_path: Path,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    provider: str = "anthropic",
) -> AnswerCache | None:
    """Build an :class:`AnswerCache` from a ``CacheConfig``, or ``None`` if disabled.

    The embedding client is only built when ``embeddings_model`` is set. API
    keys are only forwarded for the OpenAI provider (Anthropic embeddings are
    not used here).
    """
    if not cache_config.response_cache:
        return None
    embedder = None
    if cache_config.embeddings_model:
        embedder = Embedder(
            cache_config.embeddings_model,
            base_url=base_url,
            api_key=api_key if provider == "openai" else None,
        )
    return AnswerCache(
        db_path,
        ttl_seconds=cache_config.response_cache_ttl_seconds,
        threshold=cache_config.response_cache_threshold,
        embedder=embedder,
    )
