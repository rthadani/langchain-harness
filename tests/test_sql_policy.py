"""Tests for the SQL policy gate."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from langchain_harness.config import SqlPolicyConfig, ToolHookConfig
from langchain_harness.sql_policy import SqlPolicyGate


def _config(**overrides: Any) -> SqlPolicyConfig:
    kwargs: dict[str, Any] = {
        "protected_tables": (("equipment", "region"),),
        "dev_scopes": (("alice", {"equipment": ("us-east", "eu-west")}),),
    }
    kwargs.update(overrides)
    return SqlPolicyConfig(**kwargs)


def _gate(**overrides: Any) -> SqlPolicyGate:
    return SqlPolicyGate(_config(**overrides))


def _args(sql: str) -> dict[str, Any]:
    return {"sql": sql}


async def _review(gate: SqlPolicyGate, sql: str, user: str = "alice"):
    return await gate.review(user, "databricks__sql_query", _args(sql))


# --- tool matching ---


def test_matches_default_pattern() -> None:
    gate = _gate()
    assert gate.matches("databricks__sql_query")
    assert gate.matches("MCP_SQL_TOOL")
    assert not gate.matches("read_file")
    assert not gate.matches("")


# --- predicate injection ---


@pytest.mark.asyncio
async def test_injects_predicate_on_simple_select() -> None:
    allowed, reason, rewritten = await _review(
        _gate(), "SELECT * FROM equipment"
    )
    assert (allowed, reason) == (True, None)
    assert rewritten is not None
    assert rewritten["sql"] == (
        "SELECT * FROM equipment WHERE equipment.region IN ('us-east', 'eu-west')"
    )
    # Unrelated args pass through untouched.
    assert set(rewritten) == {"sql"}


@pytest.mark.asyncio
async def test_ands_into_existing_where() -> None:
    _, _, rewritten = await _review(_gate(), "SELECT * FROM equipment WHERE id = 1")
    assert rewritten is not None
    assert rewritten["sql"] == (
        "SELECT * FROM equipment WHERE id = 1 AND equipment.region IN "
        "('us-east', 'eu-west')"
    )


@pytest.mark.asyncio
async def test_alias_qualifies_predicate() -> None:
    _, _, rewritten = await _review(
        _gate(), "SELECT * FROM equipment e WHERE e.id = 1"
    )
    assert rewritten is not None
    assert rewritten["sql"] == (
        "SELECT * FROM equipment AS e WHERE e.id = 1 AND e.region IN "
        "('us-east', 'eu-west')"
    )


@pytest.mark.asyncio
async def test_cte_alias_not_a_table_but_body_is_injected() -> None:
    _, _, rewritten = await _review(
        _gate(), "WITH c AS (SELECT * FROM equipment) SELECT * FROM c WHERE x = 1"
    )
    assert rewritten is not None
    # The CTE body gets the conjunct; the alias reference does not.
    assert rewritten["sql"] == (
        "WITH c AS (SELECT * FROM equipment WHERE equipment.region IN "
        "('us-east', 'eu-west')) SELECT * FROM c WHERE x = 1"
    )


@pytest.mark.asyncio
async def test_derived_subquery_injected() -> None:
    _, _, rewritten = await _review(
        _gate(), "SELECT * FROM (SELECT * FROM equipment) d"
    )
    assert rewritten is not None
    assert rewritten["sql"] == (
        "SELECT * FROM (SELECT * FROM equipment WHERE equipment.region IN "
        "('us-east', 'eu-west')) AS d"
    )


@pytest.mark.asyncio
async def test_join_across_tables() -> None:
    gate = _gate(
        protected_tables=(
            ("equipment", "region"),
            ("sites", "region"),
        ),
        dev_scopes=(
            ("alice", {"equipment": ("us-east",), "sites": ("s1", "s2")}),
        ),
    )
    _, reason, rewritten = await gate.review(
        "alice",
        "databricks__sql_query",
        _args(
            "SELECT equipment.id, sites.name FROM equipment JOIN sites "
            "ON equipment.site_id = sites.id"
        ),
    )
    assert (reason) is None
    assert rewritten is not None
    assert rewritten["sql"] == (
        "SELECT equipment.id, sites.name FROM equipment JOIN sites ON "
        "equipment.site_id = sites.id WHERE equipment.region IN ('us-east') "
        "AND sites.region IN ('s1', 's2')"
    )


@pytest.mark.asyncio
async def test_aliased_self_join_gets_one_conjunct_per_occurrence() -> None:
    _, _, rewritten = await _review(
        _gate(), "SELECT * FROM equipment e JOIN equipment f ON e.id = f.id"
    )
    assert rewritten is not None
    assert rewritten["sql"] == (
        "SELECT * FROM equipment AS e JOIN equipment AS f ON e.id = f.id WHERE "
        "e.region IN ('us-east', 'eu-west') AND f.region IN ('us-east', 'eu-west')"
    )


@pytest.mark.asyncio
async def test_union_arms_injected() -> None:
    _, _, rewritten = await _review(
        _gate(), "SELECT * FROM equipment UNION ALL SELECT * FROM equipment"
    )
    assert rewritten is not None
    assert rewritten["sql"].count("region IN ('us-east', 'eu-west')") == 2


@pytest.mark.asyncio
async def test_numeric_scope_values_render_as_numbers() -> None:
    gate = _gate(
        protected_tables=(("events", "id"),),
        dev_scopes=(("alice", {"events": (1, 2)}),),
    )
    _, _, rewritten = await gate.review(
        "alice", "databricks__sql_query", _args("SELECT * FROM events")
    )
    assert rewritten is not None
    assert rewritten["sql"] == "SELECT * FROM events WHERE events.id IN (1, 2)"


@pytest.mark.asyncio
async def test_unprotected_table_without_scope_entry_passes_predicate_free() -> None:
    # Only protected tables get predicates; a table present in scope but not
    # protected is readable without restriction.
    gate = _gate(
        protected_tables=(),
        dev_scopes=(("alice", {"equipment": ()}),),
    )
    allowed, reason, rewritten = await _review(gate, "SELECT * FROM equipment")
    assert (allowed, reason) == (True, None)
    assert rewritten is not None
    assert rewritten["sql"] == "SELECT * FROM equipment"


# --- deny cases ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO equipment VALUES (1)",
        "UPDATE equipment SET region = 'x'",
        "DELETE FROM equipment",
        "DROP TABLE equipment",
        "USE catalog main",
    ],
)
async def test_non_read_statements_denied(sql: str) -> None:
    allowed, reason, rewritten = await _review(_gate(), sql)
    assert (allowed, rewritten) == (False, None)
    assert reason == "only read-only SELECT statements are permitted"


@pytest.mark.asyncio
async def test_non_read_operation_nested_in_cte_denied() -> None:
    allowed, reason, _ = await _review(
        _gate(), "WITH c AS (DELETE FROM equipment) SELECT * FROM c"
    )
    assert allowed is False
    assert reason == "query contains a non-read operation"


@pytest.mark.asyncio
async def test_two_statements_denied() -> None:
    allowed, reason, _ = await _review(_gate(), "SELECT 1; SELECT 2")
    assert (allowed, reason) == (False, "only a single statement is permitted")


@pytest.mark.asyncio
async def test_unparseable_sql_denied() -> None:
    allowed, reason, _ = await _review(_gate(), "SELECT FROM WHERE ((")
    assert (allowed, reason) == (False, "query could not be parsed")


@pytest.mark.asyncio
async def test_empty_batch_denied() -> None:
    allowed, reason, _ = await _review(_gate(), ";")
    assert (allowed, reason) == (False, "query could not be parsed")


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [{}, {"sql": 42}, {"sql": "   "}])
async def test_missing_or_non_string_sql_argument_denied(args: dict) -> None:
    allowed, reason, rewritten = await _gate().review(
        "alice", "databricks__sql_query", args
    )
    assert (allowed, rewritten) == (False, None)
    assert reason == "query rejected: no SQL argument"


@pytest.mark.asyncio
async def test_table_outside_scope_denied() -> None:
    allowed, reason, rewritten = await _review(_gate(), "SELECT * FROM secrets")
    assert (allowed, reason, rewritten) == (
        False,
        "table 'secrets' is not permitted",
        None,
    )


@pytest.mark.asyncio
async def test_protected_table_with_empty_scope_denies() -> None:
    gate = _gate(dev_scopes=(("alice", {"equipment": ()}),))
    allowed, reason, _ = await _review(gate, "SELECT * FROM equipment")
    assert (allowed, reason) == (False, "no access to table 'equipment'")


@pytest.mark.asyncio
async def test_non_scalar_scope_value_denies() -> None:
    gate = _gate(dev_scopes=(("alice", {"equipment": ({"oops": 1},)}),))
    allowed, reason, _ = await _review(gate, "SELECT * FROM equipment")
    assert allowed is False
    assert reason == "no entitlement scope for user"


@pytest.mark.asyncio
async def test_unknown_function_denied() -> None:
    allowed, reason, _ = await _review(_gate(), "SELECT * FROM read_files('x')")
    assert (allowed, reason) == (False, "query contains an unsupported function")


# --- scope sources ---


def _scope_gate(handler: Any, **overrides: Any) -> tuple[SqlPolicyGate, list[dict]]:
    seen: list[dict] = []

    def _handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return handler(request)

    config = _config(
        scope_url="http://authz.test/scopes", scope_timeout_seconds=1.0, **overrides
    )
    gate = SqlPolicyGate(config)
    gate._client = httpx.AsyncClient(transport=httpx.MockTransport(_handle))
    return gate, seen


@pytest.mark.asyncio
async def test_scope_url_success() -> None:
    gate, seen = _scope_gate(
        lambda request: httpx.Response(200, json={"equipment": ["us-east"]})
    )
    try:
        allowed, reason, rewritten = await _review(gate, "SELECT * FROM equipment")
    finally:
        await gate.aclose()
    assert (allowed, reason) == (True, None)
    assert seen == [{"user_id": "alice"}]
    assert rewritten is not None
    assert rewritten["sql"] == "SELECT * FROM equipment WHERE equipment.region IN ('us-east')"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(401, json={"reason": "revoked"}),
        lambda request: httpx.Response(500),
        lambda request: httpx.Response(200, text="not json"),
        lambda request: httpx.Response(200, json=["not", "an", "object"]),
        lambda request: httpx.Response(200, json={"equipment": ["ok", {"bad": 1}]}),
    ],
)
async def test_scope_url_failures_deny_generically(handler: Any) -> None:
    gate, _ = _scope_gate(handler)
    try:
        allowed, reason, rewritten = await _review(gate, "SELECT * FROM equipment")
    finally:
        await gate.aclose()
    assert (allowed, reason, rewritten) == (False, None, None)


@pytest.mark.asyncio
async def test_scope_url_unreachable_deny_without_raising() -> None:
    config = _config(scope_url="http://127.0.0.1:9/scopes")
    gate = SqlPolicyGate(config)
    try:
        allowed, reason, rewritten = await _review(gate, "SELECT * FROM equipment")
    finally:
        await gate.aclose()
    assert (allowed, reason, rewritten) == (False, None, None)


@pytest.mark.asyncio
async def test_dev_scopes_wildcard_serves_unlisted_users() -> None:
    gate = _gate(
        dev_scopes=(
            ("alice", {"equipment": ("us-east",)}),
            ("*", {"equipment": ("public",)}),
        )
    )
    _, _, rewritten = await _review(gate, "SELECT * FROM equipment", user="bob")
    assert rewritten is not None
    assert rewritten["sql"] == "SELECT * FROM equipment WHERE equipment.region IN ('public')"


@pytest.mark.asyncio
async def test_dev_scopes_exact_user_beats_wildcard() -> None:
    gate = _gate(
        dev_scopes=(
            ("*", {"equipment": ("public",)}),
            ("alice", {"equipment": ("us-east",)}),
        )
    )
    _, _, rewritten = await _review(gate, "SELECT * FROM equipment", user="alice")
    assert rewritten is not None
    assert "us-east" in rewritten["sql"]


@pytest.mark.asyncio
async def test_dev_scopes_unlisted_user_without_wildcard_denied() -> None:
    allowed, reason, _ = await _review(_gate(), "SELECT * FROM equipment", user="bob")
    assert (allowed, reason) == (False, "no entitlement scope for user")


# --- integration with the middleware ---


@pytest.mark.asyncio
async def test_middleware_executes_rewritten_sql() -> None:
    from langchain.agents.middleware.types import ToolCallRequest
    from langchain_core.messages import ToolMessage

    from langchain_harness.tool_gate import ToolGateMiddleware

    gate = _gate()
    middleware = ToolGateMiddleware("alice", hook=None, sql_gate=gate)
    handler_requests: list[ToolCallRequest] = []

    async def handler(request: ToolCallRequest) -> ToolMessage:
        handler_requests.append(request)
        return ToolMessage(content="ok", tool_call_id="call_1")

    request = ToolCallRequest(
        tool_call={
            "name": "databricks__sql_query",
            "args": {"sql": "SELECT * FROM equipment"},
            "id": "call_1",
        },
        tool=None,
        state=None,
        runtime=None,
    )
    await middleware.awrap_tool_call(request, handler)
    assert handler_requests[0].tool_call["args"]["sql"] == (
        "SELECT * FROM equipment WHERE equipment.region IN ('us-east', 'eu-west')"
    )


@pytest.mark.asyncio
async def test_external_hook_receives_rewritten_sql() -> None:
    from langchain.agents.middleware.types import ToolCallRequest
    from langchain_core.messages import ToolMessage

    from langchain_harness.api.tool_hook import ToolHookAuthorizer
    from langchain_harness.tool_gate import ToolGateMiddleware

    hook_seen: list[dict] = []

    def _handle(request: httpx.Request) -> httpx.Response:
        hook_seen.append(json.loads(request.content))
        return httpx.Response(200, json={"allowed": True})

    hook = ToolHookAuthorizer(
        ToolHookConfig(url="http://authz.test/tool-authorize"),
        transport=httpx.MockTransport(_handle),
    )
    gate = _gate()
    middleware = ToolGateMiddleware("alice", hook=hook, sql_gate=gate)
    handler_requests: list[ToolCallRequest] = []

    async def handler(request: ToolCallRequest) -> ToolMessage:
        handler_requests.append(request)
        return ToolMessage(content="ok", tool_call_id="call_1")

    request = ToolCallRequest(
        tool_call={
            "name": "databricks__sql_query",
            "args": {"sql": "SELECT * FROM equipment"},
            "id": "call_1",
        },
        tool=None,
        state=None,
        runtime=None,
    )
    try:
        await middleware.awrap_tool_call(request, handler)
    finally:
        await hook.aclose()

    # The hook authorized the rewritten SQL, and that is what executes.
    assert hook_seen[0]["args"]["sql"] == (
        "SELECT * FROM equipment WHERE equipment.region IN ('us-east', 'eu-west')"
    )
    assert handler_requests[0].tool_call["args"]["sql"] == hook_seen[0]["args"]["sql"]
