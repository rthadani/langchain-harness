"""Tests for the workspace-scoped answer cache.

All tests run offline: SQLite is in-process and the embedding path uses a stub
embedder instead of a real ``OpenAIEmbeddings`` client.
"""

from __future__ import annotations

from pathlib import Path

import aiosqlite
import pytest

from langchain_harness.caching import (
    AnswerCache,
    CacheHit,
    Embedder,
    answer_cache_from_config,
    bootstrap_prompt,
    normalize_question,
)
from langchain_harness.config import CacheConfig


def test_normalize_question() -> None:
    assert normalize_question("  Hello, World!  ") == "hello world"
    assert normalize_question("What's up?") == "whats up"
    assert normalize_question("Mixed\t  Case\n\nText!") == "mixed case text"


def test_bootstrap_prompt_includes_tool_calls_and_reexecute_instruction() -> None:
    hit = CacheHit(
        question="earlier q",
        answer="x" * 5000,
        tool_trace=[
            {"name": "run_sql", "args": {"sql": "SELECT 1"}, "result": "42"},
        ],
    )

    text = bootstrap_prompt("current q", hit)

    assert "current q" in text
    assert "earlier q" in text
    assert "run_sql" in text
    assert "SELECT 1" in text
    assert "42" in text
    assert "RE-EXECUTE" in text
    assert "context, not a result to copy" in text
    # The cached answer is truncated, not spliced into the prompt wholesale.
    assert "x" * 4000 in text
    assert "x" * 5000 not in text


def test_bootstrap_prompt_caps_tool_trace_entries() -> None:
    hit = CacheHit(
        question="q",
        answer="a",
        tool_trace=[
            {"name": f"tool-{i}", "args": {"n": i}, "result": f"result-{i}"}
            for i in range(9)
        ],
    )

    text = bootstrap_prompt("current", hit)

    for i in range(8):
        assert f"tool-{i}" in text
    assert "tool-8" not in text


def test_bootstrap_prompt_truncates_long_tool_result() -> None:
    hit = CacheHit(
        question="q",
        answer="a",
        tool_trace=[{"name": "search", "args": {"q": "x"}, "result": "r" * 2500}],
    )

    text = bootstrap_prompt("current", hit)

    assert "r" * 2000 in text
    assert "r" * 2500 not in text


@pytest.mark.asyncio
async def test_store_and_lookup_returns_tool_trace(tmp_path: Path) -> None:
    cache = AnswerCache(tmp_path / "cache.db")
    trace = [{"name": "run_sql", "args": {"sql": "SELECT 1"}, "result": "42"}]
    try:
        await cache.store("scope-a", "What is 2+2?", "It is four.", tool_trace=trace)

        hit = await cache.lookup("scope-a", "What is 2+2?")

        assert hit is not None
        assert hit.score == 1.0
        assert hit.question == "What is 2+2?"
        assert hit.answer == "It is four."
        assert hit.tool_trace == trace
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_lookup_tool_trace_defaults_to_empty(tmp_path: Path) -> None:
    cache = AnswerCache(tmp_path / "cache.db")
    try:
        await cache.store("scope-a", "What is 2+2?", "It is four.")

        hit = await cache.lookup("scope-a", "What is 2+2?")

        assert hit is not None
        assert hit.tool_trace == []
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_lookup_miss_returns_none(tmp_path: Path) -> None:
    cache = AnswerCache(tmp_path / "cache.db")
    try:
        assert await cache.lookup("scope-a", "never asked") is None
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_ttl_expiry_returns_none(tmp_path: Path) -> None:
    cache = AnswerCache(tmp_path / "cache.db", ttl_seconds=3600)
    try:
        await cache.store("scope", "old question", "old answer")

        # Age the row past the TTL from a separate connection.
        async with aiosqlite.connect(str(tmp_path / "cache.db")) as conn:
            await conn.execute(
                "UPDATE answer_cache SET created_at = created_at - 7200"
            )
            await conn.commit()

        assert await cache.lookup("scope", "old question") is None
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_lexical_near_match(tmp_path: Path) -> None:
    cache = AnswerCache(tmp_path / "cache.db")
    try:
        await cache.store(
            "scope", "How do I fix the build pipeline?", "Run make clean."
        )

        hit = await cache.lookup("scope", "How can I fix the build pipeline?")

        assert hit is not None
        assert hit.score >= 0.9
        assert "Run make clean." in hit.answer
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_migration_adds_tool_trace_to_existing_table(tmp_path: Path) -> None:
    # Simulate a database created by the prior schema (no ``tool_trace`` column).
    async with aiosqlite.connect(str(tmp_path / "cache.db")) as conn:
        await conn.executescript(
            """
            CREATE TABLE answer_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope TEXT NOT NULL,
                question TEXT NOT NULL,
                question_norm TEXT NOT NULL,
                answer TEXT NOT NULL,
                model TEXT,
                embedding_model TEXT,
                embedding BLOB,
                created_at REAL NOT NULL
            );
            """
        )
        await conn.commit()

    cache = AnswerCache(tmp_path / "cache.db")
    trace = [{"name": "run_sql", "args": {"sql": "SELECT 1"}, "result": "42"}]
    try:
        await cache.store("scope", "question", "answer", tool_trace=trace)

        hit = await cache.lookup("scope", "question")

        assert hit is not None
        assert hit.tool_trace == trace
    finally:
        await cache.close()


class _StubEmbedder:
    """Deterministic embedder that returns whatever vector it is told to."""

    model_name = "stub-embedder"

    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    async def embed(self, text: str) -> list[float]:
        return self.vector


@pytest.mark.asyncio
async def test_embedding_near_match_above_threshold(tmp_path: Path) -> None:
    embedder = _StubEmbedder([1.0, 0.0])
    cache = AnswerCache(tmp_path / "cache.db", threshold=0.9, embedder=embedder)
    try:
        await cache.store("scope", "original question", "answer")
        # Lexically distant, but embedding-similar: only the vector can match.
        embedder.vector = [0.999, 0.001]

        hit = await cache.lookup("scope", "completely different words")

        assert hit is not None
        assert hit.score >= 0.9
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_embedding_near_match_below_threshold_misses(tmp_path: Path) -> None:
    embedder = _StubEmbedder([1.0, 0.0])
    cache = AnswerCache(tmp_path / "cache.db", threshold=0.9, embedder=embedder)
    try:
        await cache.store("scope", "original question", "answer")
        # Orthogonal to the stored vector, and lexically distant too.
        embedder.vector = [0.0, 1.0]

        assert await cache.lookup("scope", "totally unrelated") is None
    finally:
        await cache.close()


def test_answer_cache_from_config_disabled_when_off(tmp_path: Path) -> None:
    config = CacheConfig(response_cache=False)

    assert answer_cache_from_config(config, tmp_path / "cache.db") is None


def test_answer_cache_from_config_no_embedder_by_default(tmp_path: Path) -> None:
    cache = answer_cache_from_config(CacheConfig(), tmp_path / "cache.db")

    assert cache is not None
    assert cache.embedder is None


def test_answer_cache_from_config_provider_key_rule(tmp_path: Path) -> None:
    config = CacheConfig(embeddings_model="text-embedding-3-small")

    openai_cache = answer_cache_from_config(
        config, tmp_path / "cache.db", api_key="secret", provider="openai"
    )
    anthropic_cache = answer_cache_from_config(
        config, tmp_path / "cache.db", api_key="secret", provider="anthropic"
    )

    assert openai_cache is not None and openai_cache.embedder is not None
    assert openai_cache.embedder._api_key == "secret"
    assert anthropic_cache is not None and anthropic_cache.embedder is not None
    assert anthropic_cache.embedder._api_key is None


@pytest.mark.asyncio
async def test_embedder_cooldown_returns_none_after_failure(monkeypatch) -> None:
    embedder = Embedder("text-embedding-3-small")

    def _boom(_text: str) -> list[float]:
        raise RuntimeError("embedding down")

    monkeypatch.setattr(embedder, "_get_client", lambda: type("C", (), {"embed_query": _boom})())

    assert await embedder.embed("hello") is None
    # Inside the cooldown window: still None, and it does not call out again.
    assert await embedder.embed("hello") is None
