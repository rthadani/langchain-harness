from pathlib import Path
from typing import Any

import pytest

from langchain_harness.agent_builder import (
    _MCP_TOOLS_TIMEOUT,
    _build_summarization_middleware,
    _load_subagents,
    _resolve_subagent_model,
    build_agent,
    build_eval_model,
    build_model,
)
from langchain_harness.api.tool_hook import build_tool_hook_authorizer
from langchain_harness.config import CompactionConfig, Config, EvalConfig, ServerConfig, ToolHookConfig
from langchain_harness.tool_gate import ToolGateMiddleware, build_tool_gate


def test_load_subagents_skips_missing_name_or_description(tmp_path: Path, caplog) -> None:
    agents_dir = tmp_path / ".claude" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "bad.md").write_text("---\ndescription: desc\n---\nbody", encoding="utf-8")
    (agents_dir / "good.md").write_text("---\nname: foo\ndescription: desc\n---\nbody", encoding="utf-8")

    with caplog.at_level("WARNING"):
        subagents, sources = _load_subagents([agents_dir / "bad.md", agents_dir / "good.md"], "anthropic")

    assert len(subagents) == 1
    assert subagents[0]["name"] == "foo"
    assert "must include 'name' and 'description'" in caplog.text
    assert sources == {"foo": agents_dir / "good.md"}


def test_load_subagents_translates_model_aliases(tmp_path: Path) -> None:
    agents_dir = tmp_path / ".claude" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "a.md").write_text(
        "---\nname: sonnet-agent\ndescription: d\nmodel: sonnet\n---\nbody",
        encoding="utf-8",
    )
    (agents_dir / "b.md").write_text(
        "---\nname: opus-agent\ndescription: d\nmodel: opus\n---\nbody",
        encoding="utf-8",
    )
    (agents_dir / "c.md").write_text(
        "---\nname: inherit-agent\ndescription: d\nmodel: inherit\n---\nbody",
        encoding="utf-8",
    )

    subagents, _ = _load_subagents([
        agents_dir / "a.md",
        agents_dir / "b.md",
        agents_dir / "c.md",
    ], "anthropic")

    by_name = {s["name"]: s for s in subagents}
    assert by_name["sonnet-agent"]["model"] == "anthropic:claude-sonnet-4-5"
    assert by_name["opus-agent"]["model"] == "anthropic:claude-opus-4-5"
    assert "model" not in by_name["inherit-agent"]


def test_load_subagents_warns_and_skips_bad_model(tmp_path: Path, caplog) -> None:
    agents_dir = tmp_path / ".claude" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "a.md").write_text(
        "---\nname: bad-model\ndescription: d\nmodel: 'anthropic:'\n---\nbody",
        encoding="utf-8",
    )

    with caplog.at_level("WARNING"):
        subagents, _ = _load_subagents([agents_dir / "a.md"], "anthropic")

    assert len(subagents) == 1
    assert "model" not in subagents[0]
    assert "Unrecognised model" in caplog.text


def test_load_subagents_accepts_provider_prefixed_model(tmp_path: Path) -> None:
    agents_dir = tmp_path / ".claude" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "a.md").write_text(
        "---\nname: openai-agent\ndescription: d\nmodel: openai:gpt-4o\n---\nbody",
        encoding="utf-8",
    )

    subagents, _ = _load_subagents([agents_dir / "a.md"], "anthropic")
    assert subagents[0]["model"] == "openai:gpt-4o"


def test_resolve_subagent_model_case_insensitive() -> None:
    assert _resolve_subagent_model("SONNET", "anthropic", Path("x.md")) == "anthropic:claude-sonnet-4-5"
    assert _resolve_subagent_model(" Inherit ", "anthropic", Path("x.md")) is None


def test_resolve_subagent_model_prefixes_bare_model() -> None:
    assert _resolve_subagent_model("claude-sonnet-4-5", "anthropic", Path("x.md")) == "anthropic:claude-sonnet-4-5"


def test_load_subagents_prefixes_bare_model_with_provider(tmp_path: Path, caplog) -> None:
    agents_dir = tmp_path / ".claude" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "a.md").write_text(
        "---\nname: bare-model\ndescription: d\nmodel: claude-sonnet-4-5\n---\nbody",
        encoding="utf-8",
    )

    with caplog.at_level("INFO"):
        subagents, _ = _load_subagents([agents_dir / "a.md"], "anthropic")

    assert subagents[0]["model"] == "anthropic:claude-sonnet-4-5"
    assert "Prefixed bare model" in caplog.text


def test_build_model_kwargs_matrix(monkeypatch) -> None:
    calls = []

    def fake_init(model: str, **kwargs):
        calls.append((model, kwargs))
        return object()

    monkeypatch.setattr("langchain_harness.agent_builder.init_chat_model", fake_init)

    build_model(Config(provider="anthropic", model="claude-3"))
    assert calls[-1] == ("claude-3", {"model_provider": "anthropic"})

    build_model(Config(provider="openai", model="gpt-4", base_url="http://x"))
    assert calls[-1] == ("gpt-4", {"model_provider": "openai", "base_url": "http://x"})

    build_model(Config(provider="openai", model="gpt-4", api_key="k"))
    assert calls[-1] == ("gpt-4", {"model_provider": "openai", "api_key": "k"})

    build_model(Config(provider="openai", model="gpt-4", base_url="http://x", api_key="k"))
    assert calls[-1] == (
        "gpt-4",
        {"model_provider": "openai", "base_url": "http://x", "api_key": "k"},
    )


def _capture_init_chat_model(monkeypatch) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_init(model: str, **kwargs: Any) -> object:
        calls.append((model, kwargs))
        return object()

    monkeypatch.setattr("langchain_harness.agent_builder.init_chat_model", fake_init)
    return calls


def test_build_eval_model_returns_none_when_unset(monkeypatch) -> None:
    calls = _capture_init_chat_model(monkeypatch)

    assert build_eval_model(Config(provider="anthropic", model="claude-3")) is None
    assert build_eval_model(
        Config(provider="anthropic", model="claude-3", eval=EvalConfig(model="  "))
    ) is None
    assert calls == []


def test_build_eval_model_bare_id_uses_config_provider(monkeypatch) -> None:
    calls = _capture_init_chat_model(monkeypatch)
    config = Config(
        provider="openai",
        model="gpt-4",
        base_url="http://x",
        api_key="k",
        eval=EvalConfig(model="gpt-4o-mini"),
    )

    build_eval_model(config)

    assert calls == [
        ("gpt-4o-mini", {"model_provider": "openai", "base_url": "http://x", "api_key": "k"})
    ]


def test_build_eval_model_foreign_provider_omits_harness_credentials(monkeypatch) -> None:
    calls = _capture_init_chat_model(monkeypatch)
    config = Config(
        provider="openai",
        model="gpt-4",
        base_url="http://localhost:11434/v1",
        api_key="harness-secret",
        eval=EvalConfig(model="anthropic:claude-3-5-sonnet-latest"),
    )

    build_eval_model(config)

    assert calls == [("claude-3-5-sonnet-latest", {"model_provider": "anthropic"})]


def test_build_eval_model_trims_spec(monkeypatch) -> None:
    calls = _capture_init_chat_model(monkeypatch)

    build_eval_model(
        Config(provider="openai", model="gpt-4", eval=EvalConfig(model="  gpt-4o "))
    )
    build_eval_model(
        Config(
            provider="openai",
            model="gpt-4",
            eval=EvalConfig(model="  anthropic:  claude-3-5  "),
        )
    )

    assert calls == [
        ("gpt-4o", {"model_provider": "openai"}),
        ("claude-3-5", {"model_provider": "anthropic"}),
    ]


@pytest.mark.asyncio
async def test_build_agent_passes_inherit_env_to_shell_backend(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_shell_backend(*, inherit_env: bool = False, **kwargs: Any) -> object:
        captured["inherit_env"] = inherit_env
        captured["kwargs"] = kwargs
        return object()

    def fake_create_deep_agent(*args: Any, **kwargs: Any) -> object:
        return object()

    monkeypatch.setattr("langchain_harness.agent_builder.LocalShellBackend", fake_shell_backend)
    monkeypatch.setattr("langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent)

    config = Config(provider="anthropic", model="claude-3")
    await build_agent(config, tmp_path, checkpointer=object())

    assert captured.get("inherit_env") is True


def test_mcp_tools_timeout_is_module_constant() -> None:
    assert isinstance(_MCP_TOOLS_TIMEOUT, int)
    assert _MCP_TOOLS_TIMEOUT == 30


@pytest.mark.asyncio
async def test_build_agent_gracefully_degrades_when_one_mcp_server_fails(
    tmp_path: Path,
    monkeypatch,
    caplog,
) -> None:
    """If one MCP server raises, the healthy server's tools still load."""
    calls: list[tuple[str, dict[str, Any]]] = []

    class _FailingClient:
        def __init__(self, servers: dict[str, Any], *, tool_name_prefix: bool = False) -> None:
            calls.append(("client", servers))

        async def get_tools(self) -> list[Any]:
            raise RuntimeError("server is down")

    class _HealthyClient:
        def __init__(self, servers: dict[str, Any], *, tool_name_prefix: bool = False) -> None:
            calls.append(("client", servers))

        async def get_tools(self) -> list[Any]:
            return [object()]

    def fake_client(servers: dict[str, Any], *, tool_name_prefix: bool = False) -> Any:
        name = next(iter(servers))
        if name == "bad":
            return _FailingClient(servers, tool_name_prefix=tool_name_prefix)
        return _HealthyClient(servers, tool_name_prefix=tool_name_prefix)

    def fake_create_deep_agent(**kwargs: Any) -> object:
        return kwargs

    monkeypatch.setattr(
        "langchain_harness.agent_builder.MultiServerMCPClient", fake_client
    )
    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )
    monkeypatch.setattr(
        "langchain_harness.agent_builder.load_mcp_connections",
        lambda _path: {"bad": {"command": "echo"}, "good": {"command": "echo"}},
    )

    config = Config(provider="anthropic", model="claude-3")
    with caplog.at_level("WARNING"):
        result = await build_agent(config, tmp_path, checkpointer=object())

    assert "Could not load MCP server" in caplog.text
    tools = result.get("tools") or []
    assert len(tools) == 1


@pytest.mark.asyncio
async def test_build_agent_passes_middleware_when_compaction_configured(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )

    config = Config(
        provider="anthropic",
        model="claude-3",
        compaction=CompactionConfig(trigger_tokens=1000, keep_messages=10),
    )
    await build_agent(config, tmp_path, checkpointer=object())

    assert "middleware" in captured
    middleware = captured["middleware"]
    assert len(middleware) == 2
    assert middleware[0].__class__.__name__ == "_DeepAgentsSummarizationMiddleware"
    assert middleware[1].__class__.__name__ == "SummarizationToolMiddleware"
    inner = middleware[0]._lc_helper
    assert inner.trigger == ("tokens", 1000)
    assert inner.keep == ("messages", 10)


@pytest.mark.asyncio
async def test_build_agent_omits_middleware_when_compaction_not_configured(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )

    config = Config(provider="anthropic", model="claude-3")
    await build_agent(config, tmp_path, checkpointer=object())

    assert "middleware" not in captured


@pytest.mark.asyncio
async def test_build_agent_uses_message_trigger_when_configured(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )

    config = Config(
        provider="anthropic",
        model="claude-3",
        compaction=CompactionConfig(trigger_messages=50, keep_messages=5),
    )
    await build_agent(config, tmp_path, checkpointer=object())

    middleware = captured["middleware"]
    inner = middleware[0]._lc_helper
    assert inner.trigger == ("messages", 50)
    assert inner.keep == ("messages", 5)


def test_build_summarization_middleware_returns_none_when_no_trigger() -> None:
    model = object()
    backend = object()
    compaction = CompactionConfig()
    assert _build_summarization_middleware(model, backend, compaction) is None


# --- build_agent override path ---


@pytest.mark.asyncio
async def test_build_agent_override_skips_model_backend_tools_discovery(
    tmp_path: Path, monkeypatch
) -> None:
    """When all overrides are provided, build_model, _build_backend, MCP
    loading, and discover_all are all skipped."""
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )

    # init_chat_model must NOT be called when model is overridden
    def fail_init_chat_model(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("init_chat_model should not be called when model is overridden")

    monkeypatch.setattr(
        "langchain_harness.agent_builder.init_chat_model", fail_init_chat_model
    )

    # MultiServerMCPClient must NOT be called when tools_override is set
    class _ExplodingMCPClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("MCP client should not be created when tools_override is set")

    monkeypatch.setattr(
        "langchain_harness.agent_builder.MultiServerMCPClient", _ExplodingMCPClient
    )

    # discover_all must NOT be called when skills_override / memory_override are set
    discover_calls: list[Any] = []

    def fake_discover_all(cwd: Path) -> Any:
        discover_calls.append(cwd)
        return (None, [], [])

    monkeypatch.setattr(
        "langchain_harness.agent_builder.discover_all", fake_discover_all
    )

    fake_model = object()
    fake_backend = object()

    config = Config(provider="anthropic", model="claude-3")
    await build_agent(
        config,
        tmp_path,
        checkpointer=object(),
        model=fake_model,
        tools_override=[],
        backend=fake_backend,
        skills_override=[],
        memory_override=[],
    )

    assert captured["model"] is fake_model
    assert captured["backend"] is fake_backend
    # tools_override=[] -> mcp_tools=[] -> `mcp_tools or None` -> None
    assert captured["tools"] is None
    # skills_override=[] (falsy) -> skills = None
    assert captured["skills"] is None
    assert discover_calls == []


@pytest.mark.asyncio
async def test_build_agent_truthy_skills_override_passed_through(
    tmp_path: Path, monkeypatch
) -> None:
    """A truthy skills_override list is passed through as the skills source."""
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )

    config = Config(provider="anthropic", model="claude-3")
    await build_agent(
        config,
        tmp_path,
        checkpointer=object(),
        skills_override=["/some/path"],
        memory_override=[],
    )

    assert captured["skills"] == ["/some/path"]


@pytest.mark.asyncio
async def test_build_agent_memory_override_passes_virtual_paths_through(
    tmp_path: Path, monkeypatch
) -> None:
    """Memory overrides are backend paths and must not be filtered by host
    existence: ``/CLAUDE.md`` is virtual and does not exist on the host."""
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )

    config = Config(provider="anthropic", model="claude-3")
    await build_agent(
        config,
        tmp_path,
        checkpointer=object(),
        skills_override=[],
        memory_override=["/CLAUDE.md"],
    )

    assert captured["memory"] == ["/CLAUDE.md"]


@pytest.mark.asyncio
async def test_build_agent_model_override_used_while_defaults_load(
    tmp_path: Path, monkeypatch
) -> None:
    """When only model is overridden, the override is used while other defaults
    still load (discovery, MCP, backend)."""
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )

    # init_chat_model must NOT be called when model is overridden
    def fail_init_chat_model(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("init_chat_model should not be called when model is overridden")

    monkeypatch.setattr(
        "langchain_harness.agent_builder.init_chat_model", fail_init_chat_model
    )

    fake_model = object()

    config = Config(provider="anthropic", model="claude-3")
    await build_agent(
        config,
        tmp_path,
        checkpointer=object(),
        model=fake_model,
    )

    assert captured["model"] is fake_model
    # Defaults still loaded: no skills dir in tmp_path -> skills=None
    assert captured["skills"] is None
    # No mcp.json -> mcp_tools=[] -> tools=None
    assert captured["tools"] is None
    # backend was built via _build_backend (not None)
    assert captured["backend"] is not None


# --- subagent name collisions ---


def _write_agent_file(path: Path, name: str, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {name}\ndescription: d\n---\n{body}", encoding="utf-8"
    )
    return path


def test_load_subagents_first_wins_on_duplicate_name(tmp_path: Path, caplog) -> None:
    """Global files are listed first, so the first definition of a name wins."""
    global_path = _write_agent_file(
        tmp_path / ".claude" / "agents" / "shared.md", "shared", "global body"
    )
    user_path = _write_agent_file(
        tmp_path / ".claude" / "user-agents" / "shared.md", "shared", "user body"
    )

    with caplog.at_level("WARNING"):
        subagents, sources = _load_subagents([global_path, user_path], "anthropic")

    assert len(subagents) == 1
    assert subagents[0]["system_prompt"].strip() == "global body"
    assert sources == {"shared": global_path}
    assert "already defined" in caplog.text


# --- real backend skill loading (virtual-path regression) ---


@pytest.mark.asyncio
async def test_build_agent_skills_are_visible_through_real_backend(
    tmp_path: Path, monkeypatch
) -> None:
    """Workspace skill sources must load through a real FilesystemBackend.

    Passing host absolute paths as skill sources resolves them under the
    backend root in virtual mode and returns no skills; the virtual paths from
    ``workspace_skill_sources`` are what make server-mode skills visible.
    """
    from deepagents.backends import FilesystemBackend
    from deepagents.middleware.skills import _list_skills

    from langchain_harness.workspaces import (
        GLOBAL_SKILLS_VPATH,
        USER_SKILLS_VPATH,
        workspace_skill_sources,
    )

    workspace = tmp_path / "workspace"
    for source, name in (
        (".claude/skills", "demo"),
        (".claude/user-skills", "mine"),
    ):
        skill_dir = workspace / source / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name} skill\n---\nbody",
            encoding="utf-8",
        )

    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )

    backend = FilesystemBackend(root_dir=workspace)
    config = Config(provider="anthropic", model="claude-3")
    await build_agent(
        config,
        tmp_path,
        checkpointer=object(),
        enable_shell=False,
        root_dir=workspace,
        skills_override=workspace_skill_sources(workspace),
        memory_override=[],
        tools_override=[],
        backend=backend,
    )

    sources = captured["skills"]
    assert sources == [USER_SKILLS_VPATH, GLOBAL_SKILLS_VPATH]
    assert [skill["name"] for skill in _list_skills(backend, sources[0])] == ["mine"]
    assert [skill["name"] for skill in _list_skills(backend, sources[1])] == ["demo"]


@pytest.mark.asyncio
async def test_workspace_memory_sources_load_through_real_backend(
    tmp_path: Path, monkeypatch
) -> None:
    """Workspace memory sources must load through a real FilesystemBackend.

    ``MemoryMiddleware`` reads sources with ``download_files``; host absolute
    paths resolve under the backend root in virtual mode and miss, so only the
    virtual paths from ``workspace_memory_sources`` are loadable.
    """
    from deepagents.backends import FilesystemBackend

    from langchain_harness.workspaces import workspace_memory_sources

    workspace = tmp_path / "workspace"
    (workspace / ".harness" / "memory").mkdir(parents=True)
    (workspace / "CLAUDE.md").write_text("# Claude", encoding="utf-8")
    (workspace / "AGENTS.md").write_text("# Agents", encoding="utf-8")
    (workspace / ".harness" / "memory" / "notes.md").write_text(
        "# Notes", encoding="utf-8"
    )

    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )

    backend = FilesystemBackend(root_dir=workspace)
    await build_agent(
        Config(provider="anthropic", model="claude-3"),
        tmp_path,
        checkpointer=object(),
        enable_shell=False,
        root_dir=workspace,
        skills_override=[],
        memory_override=workspace_memory_sources(workspace),
        tools_override=[],
        backend=backend,
    )

    sources = captured["memory"]
    assert sources == ["/CLAUDE.md", "/AGENTS.md", "/.harness/memory/notes.md"]
    assert [response.error for response in backend.download_files(sources)] == [
        None,
        None,
        None,
    ]
    # The host form resolves under the root and is unreachable, which is the bug.
    host_form = backend.download_files([str(workspace / "CLAUDE.md")])
    assert host_form[0].error is not None


@pytest.mark.asyncio
async def test_build_agent_agents_override_replaces_discovery(
    tmp_path: Path, monkeypatch
) -> None:
    """An explicit agents_override skips discovery of ``.claude/agents``."""
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> object:
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(
        "langchain_harness.agent_builder.create_deep_agent", fake_create_deep_agent
    )
    monkeypatch.setattr(
        "langchain_harness.agent_builder.load_mcp_connections", lambda _path: {}
    )

    _write_agent_file(
        tmp_path / ".claude" / "agents" / "discovered.md", "discovered", "body"
    )
    override = _write_agent_file(tmp_path / "override.md", "explicit", "body")

    config = Config(provider="anthropic", model="claude-3")
    await build_agent(
        config,
        tmp_path,
        checkpointer=object(),
        enable_shell=False,
        skills_override=[],
        memory_override=[],
        agents_override=[override],
    )

    names = [spec["name"] for spec in captured["subagents"]]
    assert names == ["explicit"]


# --- extra middleware (tool gate) wiring ---


@pytest.mark.asyncio
async def test_build_agent_appends_extra_middleware_to_main_and_subagents(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Per-user gate middleware reaches the main agent AND every subagent spec.

    Published subagents run their own ToolNode, so appending only to the main
    agent's middleware would let them bypass the gate.
    """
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

    global_spec = _write_agent_file(
        tmp_path / ".claude" / "agents" / "helper.md", "helper", "body"
    )
    user_spec = _write_agent_file(tmp_path / "user-agent.md", "published", "body")

    config = Config(
        provider="anthropic",
        model="claude-3",
        server=ServerConfig(tool_hook=ToolHookConfig(url="http://authz.test/hook")),
    )
    hook = build_tool_hook_authorizer(config.server)
    assert hook is not None
    gate = build_tool_gate(config.server, "alice", hook=hook)
    assert isinstance(gate, ToolGateMiddleware)

    try:
        await build_agent(
            config,
            tmp_path,
            checkpointer=object(),
            enable_shell=False,
            skills_override=[],
            memory_override=[],
            agents_override=[global_spec, user_spec],
            extra_middleware=[gate],
        )
    finally:
        await hook.aclose()

    assert gate in captured["middleware"]
    for spec in captured["subagents"]:
        assert gate in spec["middleware"]
    # One shared instance across main agent and subagents: it closes over
    # user_id only.
    main_gate = captured["middleware"][-1]
    assert all(
        spec["middleware"][-1] is main_gate for spec in captured["subagents"]
    )


@pytest.mark.asyncio
async def test_build_agent_without_extra_middleware_leaves_subagents_untouched(
    tmp_path: Path,
    monkeypatch,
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

    override = _write_agent_file(tmp_path / "override.md", "explicit", "body")

    config = Config(provider="anthropic", model="claude-3")
    await build_agent(
        config,
        tmp_path,
        checkpointer=object(),
        enable_shell=False,
        skills_override=[],
        memory_override=[],
        agents_override=[override],
    )

    assert "middleware" not in captured
    for spec in captured["subagents"]:
        assert "middleware" not in spec
