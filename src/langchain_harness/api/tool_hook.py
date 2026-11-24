"""Tool-call authorization hook: gate every tool invocation before execution.

Wire contract (POST ``config.url``, JSON ``{"user_id", "tool", "args"}``):

- ``200`` ``{"allowed": true}``                          -> run the tool
- ``200`` ``{"allowed": true, "args": {...}}``           -> run with replacement args
- ``200`` ``{"allowed": false, "reason": "..."}``        -> denied, reason to the model
- ``200`` without a boolean ``allowed``                  -> denied (fail closed)
- ``401``/``403`` with JSON ``reason``                   -> denied with that reason
- any other status, timeout, or connection failure       -> denied (fail closed)

Fail closed: an authorization outage denies tool calls rather than letting
them through. Internal errors are logged server-side; the model only ever
sees a capped reason or a generic message.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_harness.config import ServerConfig, ToolHookConfig

logger = logging.getLogger(__name__)

#: Reason passthrough is capped so a chatty hook cannot push arbitrary text
#: into model-visible denials and logs. Mirrors ``authorizer.py``.
_MAX_REASON_LENGTH = 200

_GENERIC_DENY = "Tool execution was denied by the authorization policy."


def _import_httpx() -> Any:
    """Import httpx lazily: a plain install may not have it."""
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "The tool-call authorization hook needs httpx. Install 'httpx' (it "
            "is included in the 'jwt' extra: pip install "
            "'langchain-harness[jwt]')."
        ) from exc
    return httpx


class ToolHookAuthorizer:
    """Calls the external hook for every gated tool invocation.

    Unlike ``HookAuthorizer`` this never raises: a denial is a structured
    tool result returned to the model, never a turn-crashing exception.
    """

    def __init__(self, config: ToolHookConfig, transport: Any | None = None) -> None:
        self.config = config
        httpx = _import_httpx()
        # One client for the process lifetime keeps the connection pool warm.
        # Tests pass an httpx.MockTransport here instead.
        self._client = httpx.AsyncClient(
            timeout=config.timeout_seconds, transport=transport
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def authorize_tool_call(
        self, user_id: str, tool: str, args: dict[str, Any]
    ) -> tuple[bool, str | None, dict[str, Any] | None]:
        """Return ``(allowed, reason, replacement_args)``. Never raises."""
        payload = {"user_id": user_id, "tool": tool, "args": args}
        try:
            response = await self._client.post(self.config.url, json=payload)
        except Exception as exc:  # noqa: BLE001 - connect/timeout/protocol all fail closed
            logger.warning(
                "Tool authorization hook unreachable at %s for tool %s: %s",
                self.config.url,
                tool,
                exc,
            )
            return False, None, None

        if response.status_code in (401, 403):
            reason = self._reason_from(response)
            logger.info(
                "Tool authorization hook denied tool %s for user %s (%d): %s",
                tool,
                user_id,
                response.status_code,
                reason or "no reason given",
            )
            return False, reason, None

        if response.status_code != 200:
            logger.warning(
                "Tool authorization hook returned unexpected status %d for "
                "tool %s (user %s)",
                response.status_code,
                tool,
                user_id,
            )
            return False, None, None

        decision = self._parse_decision(response)
        if decision is None:
            logger.warning(
                "Tool authorization hook returned a malformed decision (no "
                "boolean 'allowed') for tool %s (user %s)",
                tool,
                user_id,
            )
            return False, None, None

        allowed, reason, replacement_args = decision
        if not allowed:
            logger.info(
                "Tool authorization hook denied tool %s for user %s: %s",
                tool,
                user_id,
                reason or "no reason given",
            )
            return False, reason, None

        if replacement_args is not None:
            logger.debug(
                "Tool authorization hook rewrote args for tool %s (user %s)",
                tool,
                user_id,
            )
        return True, None, replacement_args

    def _parse_decision(
        self, response: Any
    ) -> tuple[bool, str | None, dict[str, Any] | None] | None:
        """Return ``(allowed, reason, replacement_args)``, or ``None`` when malformed.

        Replacement args count only when ``allowed`` is true and ``args`` is a
        JSON object; anything else is ignored (the rewrite is an optimization
        for the hook, never a way to smuggle arguments past the tool schema).
        """
        try:
            body = response.json()
        except ValueError:
            return None
        if not isinstance(body, dict):
            return None
        allowed = body.get("allowed")
        if not isinstance(allowed, bool):
            return None
        reason = self._reason_from(response)
        replacement_args: dict[str, Any] | None = None
        if allowed and isinstance(body.get("args"), dict):
            replacement_args = body["args"]
        elif allowed:
            logger.debug(
                "Tool authorization hook sent a non-object 'args'; ignoring the rewrite"
            )
        return allowed, reason, replacement_args

    def _reason_from(self, response: Any) -> str | None:
        """Extract the hook's ``reason`` string, capped, or ``None``."""
        try:
            body = response.json()
        except ValueError:
            return None
        if not isinstance(body, dict):
            return None
        reason = body.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return None
        return reason.strip()[:_MAX_REASON_LENGTH]


def build_tool_hook_authorizer(config: ServerConfig) -> ToolHookAuthorizer | None:
    """Return a ``ToolHookAuthorizer`` when a tool hook URL is configured.

    Returns ``None`` otherwise, mirroring ``build_authorizer``. Raises
    ``RuntimeError`` at startup when the hook is configured but httpx is not
    installed, so a mis-provisioned deployment fails fast instead of failing
    every tool call at runtime.
    """
    if not config.tool_hook.url:
        return None
    return ToolHookAuthorizer(config.tool_hook)
