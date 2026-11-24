"""Tests for transient per-request context injection into every model call."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from deepagents import create_deep_agent

from langchain_harness.agent_builder import build_agent
from langchain_harness.config import Config, ServerConfig
from langchain_harness.context_middleware import (
    HARNESS_REQUEST_CONTEXT_KEY,
    _MAX_CONTEXT_CHARS,
    _CONTEXT_HEADER,
    ContextInjectionMiddleware,
    _append_context,
    _read_invocation_context,
    _render_preamble,
)
from langchain_harness.events import stream_turn_events
from langchain_harness.guardrails import GuardrailMiddleware

CONTEXT_HEADER = (
    "## Application context (declared by the calling application)"
)
DENY_SENTENCE = "It does not grant any permission"
TRUNCATION_MARKER = "… (truncated)"


class _RecordingModel(BaseChatModel):
    """Fake chat model capturing the system messages it is called with."""

    seen_system: list[SystemMessage] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_RecordingModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        for message in messages:
            if isinstance(message, SystemMessage):
                self.seen_system.append(message)
        return ChatResult(generations=[ChatGeneration(message=AIMessage("done"))])


def _build_agent(model: _RecordingModel) -> Any:
    return create_deep_agent(
        model=model,
        middleware=[ContextInjectionMiddleware()],
        checkpointer=InMemorySaver(),
    )


# --- end-to-end: real deep agent, context travels via configurable ---


@pytest.mark.asyncio
async def test_preamble_injected_when_context_present() -> None:
    model = _RecordingModel()
    agent = _build_agent(model)
    config = {
        "configurable": {
            "thread_id": "t1",
            "harness_request_context": {"tenant": "acme", "flow": "retail"},
        }
    }
    await agent.ainvoke({"messages": [("user", "hello")]}, config)

    assert model.seen_system, "model should have been called with a system message"
    text = model.seen_system[0].text
    assert CONTEXT_HEADER in text
    assert DENY_SENTENCE in text
    assert "acme" in text
    assert "retail" in text


@pytest.mark.asyncio
async def test_noop_when_context_key_absent() -> None:
    model = _RecordingModel()
    agent = _build_agent(model)
    config = {"configurable": {"thread_id": "t2"}}
    await agent.ainvoke({"messages": [("user", "hello")]}, config)

    for message in model.seen_system:
        assert CONTEXT_HEADER not in message.text


@pytest.mark.asyncio
async def test_no_history_pollution() -> None:
    model = _RecordingModel()
    agent = _build_agent(model)
    config = {
        "configurable": {
            "thread_id": "t1",
            "harness_request_context": {"tenant": "acme"},
        }
    }
    await agent.ainvoke({"messages": [("user", "hello")]}, config)

    state = await agent.aget_state(config)
    joined = " ".join(
        getattr(message, "text", str(message.content))
        for message in state.values["messages"]
    )
    assert CONTEXT_HEADER not in joined
    assert "acme" not in joined
    assert [m.type for m in state.values["messages"]] == ["human", "ai"]


@pytest.mark.asyncio
async def test_context_block_is_appended_after_guardrails() -> None:
    """Operator rules sit earlier; the untrusted blob sits last."""
    model = _RecordingModel()
    agent = create_deep_agent(
        model=model,
        middleware=[GuardrailMiddleware("HOST RULE"), ContextInjectionMiddleware()],
        checkpointer=InMemorySaver(),
    )
    config = {
        "configurable": {
            "thread_id": "t1",
            "harness_request_context": {"k": "v"},
        }
    }
    await agent.ainvoke({"messages": [("user", "hi")]}, config)

    text = model.seen_system[0].text
    assert text.find("HOST RULE") < text.find(CONTEXT_HEADER)


# --- middleware unit behavior ---


class _StubRequest:
    def __init__(self, system_message: SystemMessage | None = None) -> None:
        self.system_message = system_message

    def override(self, **kwargs: Any) -> "_StubRequest":
        return _StubRequest(kwargs.get("system_message"))


def test_middleware_noop_when_key_absent_from_config() -> None:
    """Outside a runnable context get_config raises; middleware must no-op."""
    from langgraph.config import var_child_runnable_config

    token = var_child_runnable_config.set({"configurable": {"thread_id": "t"}})
    try:
        request = _StubRequest(SystemMessage(content="base"))
        handled = ContextInjectionMiddleware().wrap_model_call(
            request, lambda req: req.system_message
        )
        assert handled is not None
        assert CONTEXT_HEADER not in handled.text
    finally:
        var_child_runnable_config.reset(token)


def test_middleware_noop_outside_runnable_context() -> None:
    """No runnable context → RuntimeError branch → request passes through."""
    request = _StubRequest(SystemMessage(content="base"))
    returned = ContextInjectionMiddleware()._apply(request)
    assert returned is request


def test_read_invocation_context_outside_runnable_returns_none() -> None:
    assert _read_invocation_context() is None


def test_read_invocation_context_rejects_non_dict_and_empty() -> None:
    from langgraph.config import var_child_runnable_config

    # A malformed or empty configurable must no-op, never raise.
    for bad in ("text", 42, None):
        token = var_child_runnable_config.set({"configurable": bad})
        try:
            assert _read_invocation_context() is None
        finally:
            var_child_runnable_config.reset(token)

    # A non-dict or empty context value is a no-op too.
    for bad_context in ("text", 42, {}):
        token = var_child_runnable_config.set(
            {"configurable": {HARNESS_REQUEST_CONTEXT_KEY: bad_context}}
        )
        try:
            assert _read_invocation_context() is None
        finally:
            var_child_runnable_config.reset(token)

    token = var_child_runnable_config.set(
        {"configurable": {HARNESS_REQUEST_CONTEXT_KEY: {"tenant": "acme"}}}
    )
    try:
        assert _read_invocation_context() == {"tenant": "acme"}
    finally:
        var_child_runnable_config.reset(token)


def test_append_context_preserves_existing_blocks() -> None:
    original = SystemMessage(
        content_blocks=[{"type": "text", "text": "prompt"}]
    )
    message = _append_context(original, "CTX")
    blocks = message.content_blocks
    assert blocks[0]["text"] == "prompt"
    assert blocks[1]["text"].startswith("\n\n")
    assert "CTX" in blocks[1]["text"]


def test_append_context_without_existing_message() -> None:
    message = _append_context(None, "CTX")
    assert isinstance(message, SystemMessage)
    assert "CTX" in message.text


# --- rendering ---


def test_render_preamble_round_trips_and_is_stable() -> None:
    context = {"b": {"d": 2, "c": 1}, "a": [1, 2], "z": "last"}
    first = _render_preamble(context)
    second = _render_preamble(context)

    assert first == second, "sort_keys must make repeat renders identical"
    payload = first.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
    assert json.loads(payload) == context


def test_render_preamble_caps_oversize_context() -> None:
    context = {"blob": "x" * (100 * 1024)}
    preamble = _render_preamble(context)

    assert preamble.startswith(_CONTEXT_HEADER)
    assert TRUNCATION_MARKER in preamble
    payload = preamble.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
    assert len(payload) == _MAX_CONTEXT_CHARS + len("\n" + TRUNCATION_MARKER)
    # header + separator + fences + capped payload + marker
    assert len(preamble) <= len(_CONTEXT_HEADER) + 32 + _MAX_CONTEXT_CHARS + len(
        TRUNCATION_MARKER
    )


def test_render_preamble_undersize_context_not_truncated() -> None:
    preamble = _render_preamble({"tenant": "acme"})
    assert TRUNCATION_MARKER not in preamble
    assert "acme" in preamble


# --- attachment: reaches main agent and every subagent spec ---


def _write_agent_file(path: Path, name: str, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: d\n---\n{body}", encoding="utf-8")
    return path


class _FakeStore:
    @asynccontextmanager
    async def checkpointer(self, user_id: str):
        yield object()


@pytest.mark.asyncio
async def test_flag_off_omits_injection_middleware_from_build(
    tmp_path: Path, monkeypatch
) -> None:
    """Flag off → middleware never attached: zero overhead, baseline behavior."""
    from langchain_harness.api.app import UserAgentCache

    class _Store:
        @asynccontextmanager
        async def checkpointer(self, user_id: str):
            yield object()

    async def run_case(inject: bool) -> list[Any] | None:
        captured: dict[str, Any] = {}

        async def fake_build_agent(*args: Any, **kwargs: Any) -> object:
            captured.update(kwargs)
            return object()

        monkeypatch.setattr(
            "langchain_harness.api.app.build_agent", fake_build_agent
        )
        cache = UserAgentCache(
            tmp_path,
            Config(
                provider="anthropic",
                model="claude-3",
                server=ServerConfig(inject_request_context=inject),
            ),
            _Store(),
        )
        await cache._build_user_agent("alice")
        return captured.get("extra_middleware")

    assert await run_case(False) is None
    middleware = await run_case(True)
    assert middleware is not None
    assert len(middleware) == 1
    assert isinstance(middleware[0], ContextInjectionMiddleware)


@pytest.mark.asyncio
async def test_injection_middleware_reaches_main_and_subagent_specs(
    tmp_path: Path, monkeypatch
) -> None:
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )
    monkeypatch.setattr(
        "langchain_harness.agent_builder.load_mcp_connections", lambda _path: {}
    )

    spec = _write_agent_file(tmp_path / "helper.md", "helper", "body")
    middleware = ContextInjectionMiddleware()
    config = Config(
        provider="anthropic",
        model="claude-3",
        server=ServerConfig(inject_request_context=True),
    )
    await build_agent(
        config,
        tmp_path,
        checkpointer=object(),
        enable_shell=False,
        skills_override=[],
        memory_override=[],
        agents_override=[spec],
        extra_middleware=[middleware],
    )

    assert middleware in captured["middleware"]
    for subagent_spec in captured["subagents"]:
        assert middleware in subagent_spec["middleware"]


# --- plumbing: stream_turn_events stamps the configurable key ---


class _FakeAgent:
    """Captures the config it is invoked with."""

    def __init__(self) -> None:
        self.config: dict[str, Any] | None = None

    async def astream_events(
        self, input_data: Any, config: Any, *, version: str
    ):
        self.config = config
        yield {"event": "on_chat_model_stream", "data": {"chunk": _Chunk("ok")}}
        yield {"event": "on_chain_end", "data": {"output": {"messages": []}}}


class _Chunk:
    def __init__(self, content: str) -> None:
        self.content = content


@pytest.mark.asyncio
async def test_stream_turn_events_stamps_context_into_config() -> None:
    agent = _FakeAgent()
    events = []
    async for event in stream_turn_events(
        agent, "hi", "thread-1", context={"tenant": "acme"}
    ):
        events.append(event)

    assert any(event["type"] == "done" for event in events)
    assert agent.config is not None
    configurable = agent.config["configurable"]
    assert configurable["thread_id"] == "thread-1"
    assert configurable["harness_request_context"] == {"tenant": "acme"}


@pytest.mark.asyncio
async def test_stream_turn_events_omits_key_without_context() -> None:
    agent = _FakeAgent()
    async for _ in stream_turn_events(agent, "hi", "thread-1"):
        pass

    assert agent.config is not None
    assert "harness_request_context" not in agent.config["configurable"]
