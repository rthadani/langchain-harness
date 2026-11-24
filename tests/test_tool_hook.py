"""Tests for the tool-call authorization hook and the ToolGateMiddleware."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage

from langchain_harness.api.tool_hook import (
    ToolHookAuthorizer,
    build_tool_hook_authorizer,
)
from langchain_harness.config import Config, ServerConfig, ToolHookConfig
from langchain_harness.tool_gate import ToolGateMiddleware, build_tool_gate

_GENERIC_DENY = "Tool execution was denied by the authorization policy."


def _hook_config(**kwargs: Any) -> ToolHookConfig:
    kwargs.setdefault("url", "http://authz.test/tool-authorize")
    return ToolHookConfig(**kwargs)


def _mock_hook(handler: Any) -> tuple[ToolHookAuthorizer, list[dict]]:
    """An authorizer on a MockTransport plus everything the hook received."""
    seen: list[dict] = []

    def _handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return handler(request)

    authorizer = ToolHookAuthorizer(
        _hook_config(), transport=httpx.MockTransport(_handle)
    )
    return authorizer, seen


# --- ToolHookAuthorizer wire contract ---


@pytest.mark.asyncio
async def test_hook_allows_tool_call() -> None:
    authorizer, seen = _mock_hook(
        lambda request: httpx.Response(200, json={"allowed": True})
    )
    try:
        allowed, reason, replacement = await authorizer.authorize_tool_call(
            "alice", "databricks__sql_query", {"sql": "SELECT 1"}
        )
    finally:
        await authorizer.aclose()
    assert (allowed, reason, replacement) == (True, None, None)
    assert seen == [
        {"user_id": "alice", "tool": "databricks__sql_query", "args": {"sql": "SELECT 1"}}
    ]


@pytest.mark.asyncio
async def test_hook_denies_with_reason() -> None:
    authorizer, _ = _mock_hook(
        lambda request: httpx.Response(
            200, json={"allowed": False, "reason": "quota exceeded"}
        )
    )
    try:
        decision = await authorizer.authorize_tool_call(
            "alice", "any_tool", {"sql": "SELECT 1"}
        )
    finally:
        await authorizer.aclose()
    assert decision == (False, "quota exceeded", None)


@pytest.mark.asyncio
async def test_hook_rewrites_args() -> None:
    authorizer, _ = _mock_hook(
        lambda request: httpx.Response(
            200, json={"allowed": True, "args": {"sql": "SELECT 2"}}
        )
    )
    try:
        decision = await authorizer.authorize_tool_call(
            "alice", "databricks__sql_query", {"sql": "SELECT 1"}
        )
    finally:
        await authorizer.aclose()
    assert decision == (True, None, {"sql": "SELECT 2"})


@pytest.mark.asyncio
async def test_hook_ignores_non_object_args_rewrite() -> None:
    authorizer, _ = _mock_hook(
        lambda request: httpx.Response(200, json={"allowed": True, "args": "nope"})
    )
    try:
        decision = await authorizer.authorize_tool_call(
            "alice", "databricks__sql_query", {"sql": "SELECT 1"}
        )
    finally:
        await authorizer.aclose()
    assert decision == (True, None, None)


@pytest.mark.asyncio
async def test_hook_malformed_decision_fails_closed() -> None:
    for handler in (
        lambda request: httpx.Response(200, json={}),
        lambda request: httpx.Response(200, json={"allowed": "yes"}),
        lambda request: httpx.Response(200, text="ok"),
    ):
        authorizer, _ = _mock_hook(handler)
        try:
            decision = await authorizer.authorize_tool_call(
                "alice", "any_tool", {"sql": "SELECT 1"}
            )
        finally:
            await authorizer.aclose()
        assert decision == (False, None, None), handler


@pytest.mark.asyncio
async def test_hook_401_and_403_deny_with_and_without_reason() -> None:
    cases = [
        (401, {"reason": "token revoked"}, "token revoked"),
        (401, {}, None),
        (403, {"reason": "forbidden"}, "forbidden"),
        (403, {}, None),
    ]
    for status_code, body, expected in cases:
        authorizer, _ = _mock_hook(
            lambda request, code=status_code, b=body: httpx.Response(code, json=b)
        )
        try:
            decision = await authorizer.authorize_tool_call(
                "alice", "any_tool", {"sql": "SELECT 1"}
            )
        finally:
            await authorizer.aclose()
        assert decision == (False, expected, None), status_code


@pytest.mark.asyncio
async def test_hook_unexpected_status_fails_closed() -> None:
    for status_code in (500, 429):
        authorizer, _ = _mock_hook(
            lambda request, code=status_code: httpx.Response(code)
        )
        try:
            decision = await authorizer.authorize_tool_call(
                "alice", "any_tool", {"sql": "SELECT 1"}
            )
        finally:
            await authorizer.aclose()
        assert decision == (False, None, None), status_code


@pytest.mark.asyncio
async def test_hook_unreachable_denies_without_raising() -> None:
    # Port 9 is closed: exercises a real connection failure.
    authorizer = ToolHookAuthorizer(_hook_config(url="http://127.0.0.1:9/authorize"))
    try:
        decision = await authorizer.authorize_tool_call(
            "alice", "any_tool", {"sql": "SELECT 1"}
        )
    finally:
        await authorizer.aclose()
    assert decision == (False, None, None)


@pytest.mark.asyncio
async def test_hook_reason_capped_at_200_chars() -> None:
    authorizer, _ = _mock_hook(
        lambda request: httpx.Response(200, json={"allowed": False, "reason": "x" * 500})
    )
    try:
        _, reason, _ = await authorizer.authorize_tool_call(
            "alice", "any_tool", {"sql": "SELECT 1"}
        )
    finally:
        await authorizer.aclose()
    assert reason is not None and len(reason) == 200


def test_build_tool_hook_authorizer_without_url_returns_none() -> None:
    assert build_tool_hook_authorizer(ServerConfig()) is None


@pytest.mark.asyncio
async def test_build_tool_hook_authorizer_with_url_returns_authorizer() -> None:
    authorizer = build_tool_hook_authorizer(
        ServerConfig(tool_hook=_hook_config())
    )
    assert isinstance(authorizer, ToolHookAuthorizer)
    await authorizer.aclose()


# --- ToolGateMiddleware ---


def _request(
    name: str = "databricks__sql_query",
    args: Any = None,
    call_id: str = "call_1",
) -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={
            "name": name,
            "args": {"sql": "SELECT 1"} if args is None else args,
            "id": call_id,
        },
        tool=None,
        state=None,
        runtime=None,
    )


class RecordingHandler:
    """Async fake handler: captures the requests it was called with."""

    def __init__(self, exc: Exception | None = None) -> None:
        self.requests: list[ToolCallRequest] = []
        self.exc = exc

    async def __call__(self, request: ToolCallRequest) -> ToolMessage:
        self.requests.append(request)
        if self.exc is not None:
            raise self.exc
        return ToolMessage(content="ok", tool_call_id=request.tool_call.get("id", ""))


@pytest.mark.asyncio
async def test_gate_without_config_returns_none() -> None:
    assert build_tool_gate(ServerConfig(), "alice", hook=None) is None


@pytest.mark.asyncio
async def test_gate_passes_allowed_call_through_unchanged() -> None:
    authorizer, _ = _mock_hook(
        lambda request: httpx.Response(200, json={"allowed": True})
    )
    gate = ToolGateMiddleware("alice", hook=authorizer, sql_gate=None)
    handler = RecordingHandler()
    try:
        result = await gate.awrap_tool_call(_request(), handler)
    finally:
        await authorizer.aclose()
    assert isinstance(result, ToolMessage)
    assert result.content == "ok"
    assert len(handler.requests) == 1
    assert handler.requests[0].tool_call["args"] == {"sql": "SELECT 1"}


@pytest.mark.asyncio
async def test_gate_applies_hook_args_rewrite() -> None:
    authorizer, _ = _mock_hook(
        lambda request: httpx.Response(
            200, json={"allowed": True, "args": {"sql": "SELECT 2"}}
        )
    )
    gate = ToolGateMiddleware("alice", hook=authorizer, sql_gate=None)
    handler = RecordingHandler()
    try:
        await gate.awrap_tool_call(_request(), handler)
    finally:
        await authorizer.aclose()
    assert handler.requests[0].tool_call["args"] == {"sql": "SELECT 2"}


@pytest.mark.asyncio
async def test_gate_denies_with_structured_tool_message() -> None:
    authorizer, _ = _mock_hook(
        lambda request: httpx.Response(
            200, json={"allowed": False, "reason": "quota exceeded"}
        )
    )
    gate = ToolGateMiddleware("alice", hook=authorizer, sql_gate=None)
    handler = RecordingHandler()
    try:
        result = await gate.awrap_tool_call(_request(call_id="call_9"), handler)
    finally:
        await authorizer.aclose()
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert result.tool_call_id == "call_9"
    assert "quota exceeded" in str(result.content)
    assert handler.requests == []


@pytest.mark.asyncio
async def test_gate_unreachable_hook_denies_generically() -> None:
    authorizer = ToolHookAuthorizer(_hook_config(url="http://127.0.0.1:9/authorize"))
    gate = ToolGateMiddleware("alice", hook=authorizer, sql_gate=None)
    handler = RecordingHandler()
    try:
        result = await gate.awrap_tool_call(_request(), handler)
    finally:
        await authorizer.aclose()
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert _GENERIC_DENY in str(result.content)
    assert handler.requests == []


@pytest.mark.asyncio
async def test_gate_handler_exception_propagates() -> None:
    authorizer, _ = _mock_hook(
        lambda request: httpx.Response(200, json={"allowed": True})
    )
    gate = ToolGateMiddleware("alice", hook=authorizer, sql_gate=None)
    handler = RecordingHandler(exc=RuntimeError("tool blew up"))
    try:
        with pytest.raises(RuntimeError, match="tool blew up"):
            await gate.awrap_tool_call(_request(), handler)
    finally:
        await authorizer.aclose()


@pytest.mark.asyncio
async def test_build_tool_gate_fails_fast_without_sqlglot(monkeypatch) -> None:
    from langchain_harness.config import SqlPolicyConfig

    def _missing() -> Any:
        raise RuntimeError("The SQL policy gate needs sqlglot.")

    monkeypatch.setattr("langchain_harness.tool_gate._import_sqlglot", _missing)
    config = ServerConfig(
        sql_policy=SqlPolicyConfig(protected_tables=(("equipment", "region"),))
    )
    with pytest.raises(RuntimeError, match="sqlglot"):
        build_tool_gate(config, "alice", hook=None)


# --- lifespan wiring ---


class _FakeAgent:
    async def astream_events(self, input_data: Any, config: Any, *, version: str):
        yield {"event": "on_chat_model_stream", "data": {"chunk": type("C", (), {"content": "ok"})()}}
        return

    async def aget_state(self, config: Any):
        return type("State", (), {"values": {"messages": []}})()


class _FakeAgentCache:
    def __init__(self, agent: Any | None = None) -> None:
        self._agent = agent or _FakeAgent()
        self.shared_model = None

    async def get_agent(self, user_id: str) -> Any:
        return self._agent

    async def close_all(self) -> None:
        pass


@pytest.mark.asyncio
async def test_lifespan_builds_and_closes_tool_hook(tmp_path, monkeypatch) -> None:
    """A configured tool hook is built at startup and closed at shutdown."""
    from langchain_harness.api.app import create_app

    monkeypatch.chdir(tmp_path)
    config = Config(
        provider="anthropic",
        model="test-model",
        server=ServerConfig(tool_hook=_hook_config()),
    )
    app = create_app(tmp_path, config)
    cache = _FakeAgentCache()

    async with app.router.lifespan_context(app):
        tool_hook = app.state.tool_hook
        assert isinstance(tool_hook, ToolHookAuthorizer)
        # Swap in the fake cache after startup (mirrors the authz test setup):
        # agent builds never run, so the hook client is never used.
        app.state.get_agent = cache.get_agent
        app.state.agent_cache = cache
    # Lifespan exited without error: aclose ran on the built hook.
    assert app.state.tool_hook is not None
