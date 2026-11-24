"""Per-user pre-tool-call authorization middleware.

Only ``awrap_tool_call`` is implemented: the harness executes agents
exclusively through async streaming. If a sync execution path is ever
introduced, ``wrap_tool_call`` must be added here too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langchain.agents.middleware.types import AgentMiddleware, ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from langchain_harness.api.tool_hook import ToolHookAuthorizer
from langchain_harness.config import ServerConfig
from langchain_harness.sql_policy import SqlPolicyGate, _import_sqlglot

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

_MAX_DENY_REASON_LENGTH = 200
_MAX_DENY_CONTENT_LENGTH = 300


class ToolGateMiddleware(AgentMiddleware[Any, Any, Any]):
    """Deny-by-default gate: local SQL policy first, external hook second.

    The gate never mutates shared tool objects; it only creates new
    ``ToolCallRequest`` instances, so one instance can guard every ToolNode
    (main agent and subagents alike) without per-user tool copies.
    """

    def __init__(
        self,
        user_id: str,
        hook: ToolHookAuthorizer | None,
        sql_gate: SqlPolicyGate | None,
    ) -> None:
        super().__init__()
        self.user_id = user_id
        self.hook = hook
        self.sql_gate = sql_gate

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name", ""))
        args = tool_call.get("args")
        args = args if isinstance(args, dict) else {}

        sql_decision: tuple[bool, str | None, dict[str, Any] | None] = (True, None, None)
        if self.sql_gate is not None and self.sql_gate.matches(tool_name):
            sql_decision = await self.sql_gate.review(self.user_id, tool_name, args)
        if not sql_decision[0]:
            return self._deny(request, sql_decision[1])

        # The local gate rewrites first, so the external hook authorizes (and
        # may replace) the rewritten arguments; the hook's replacement is the
        # final word because it is the last authorizer in the chain.
        if sql_decision[2] is not None:
            args = sql_decision[2]

        if self.hook is not None:
            allowed, reason, new_args = await self.hook.authorize_tool_call(
                self.user_id, tool_name, args
            )
            if not allowed:
                return self._deny(request, reason)
            if new_args is not None:
                args = new_args

        if args is not request.tool_call.get("args"):
            request = request.override(tool_call={**tool_call, "args": args})
        return await handler(request)

    @staticmethod
    def _deny(request: ToolCallRequest, reason: str | None) -> ToolMessage:
        """A structured denial the model sees as a tool error, never an exception."""
        text = (reason or "Tool execution was denied by the authorization policy.")[
            :_MAX_DENY_REASON_LENGTH
        ]
        return ToolMessage(
            content=(
                f"Tool '{request.tool_call.get('name', '')}' was denied by "
                f"policy: {text}"
            )[:_MAX_DENY_CONTENT_LENGTH],
            tool_call_id=request.tool_call.get("id", ""),
            status="error",
        )


def build_tool_gate(
    config: ServerConfig, user_id: str, hook: ToolHookAuthorizer | None
) -> ToolGateMiddleware | None:
    """Build the per-user middleware, or ``None`` when nothing is configured.

    Raises ``RuntimeError`` at build time when the SQL gate is configured but
    sqlglot is missing, so a mis-provisioned deployment fails fast instead of
    failing every gated tool call at runtime.
    """
    sql_gate: SqlPolicyGate | None = None
    if config.sql_policy.protected_tables:
        _import_sqlglot()
        sql_gate = SqlPolicyGate(config.sql_policy)
    if hook is None and sql_gate is None:
        return None
    return ToolGateMiddleware(user_id, hook, sql_gate)
