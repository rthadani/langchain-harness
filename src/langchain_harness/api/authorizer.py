"""External authorization hook: the second gate before a request is accepted.

Authentication answers *who is calling* (``auth.py``). The optional hook
answers *may this call proceed*. When ``[server.hook] url`` is configured,
every authenticated request is forwarded to the hook as JSON and only allowed
through on an explicit allow decision:

.. code-block:: json

    {
      "user_id": "alice",
      "token": "eyJ... (raw bearer JWT, null when there is none)",
      "context": {"tenant": "acme"},
      "method": "POST",
      "path": "/v1/sessions"
    }

``context`` is the application-context blob the caller put in the request
body (field name configurable via ``context_field``); it is client-supplied
and must be treated as hints, while the token is the verified credential.

Wire contract:

- ``200`` + ``{"allowed": true}`` — the request proceeds.
- ``200`` + ``{"allowed": false, "reason": "..."}`` — rejected with 403 and
  the hook's reason (capped at 200 characters).
- ``200`` without a boolean ``allowed`` — malformed decision; fail closed 503.
- ``401``/``403`` — forwarded as-is, with the hook's ``reason`` when present.
- Any other status, or the hook being unreachable or timing out — fail
  closed 503.

Fail closed means an authorization outage rejects requests instead of
letting them through: the hook is a security gate, not a hint.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import HTTPException, Request, status

from langchain_harness.api.auth import _bearer_token
from langchain_harness.config import HookConfig, ServerConfig

logger = logging.getLogger(__name__)

#: Reason passthrough is capped so a chatty hook cannot push arbitrary text
#: into client-visible error details and logs.
_MAX_REASON_LENGTH = 200

_DEFAULT_DENY_DETAIL = "Request denied by authorization policy"
_UNAVAILABLE_DETAIL = "Authorization service is temporarily unavailable"


def _import_httpx() -> Any:
    """Import httpx lazily: a plain install may not have it."""
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "The authorization hook needs httpx. Install 'httpx' (it is "
            "included in the 'jwt' extra: pip install 'langchain-harness[jwt]')."
        ) from exc
    return httpx


async def extract_request_context(
    request: Request, context_field: str = "context"
) -> dict[str, Any]:
    """Read the application-context blob from the request body.

    No body, a non-JSON body, or a non-object body simply yields an empty
    context: the hook decides, it is not the harness's job to police the body
    shape here. (Caveat: a future handler that streams a raw upload body
    would conflict with this read.) A ``context_field`` that is present but
    not a JSON object raises 400. Starlette caches the body after the first
    read, so multiple readers parse the cached bytes without re-reading the
    stream.
    """
    body = await request.body()
    if not body:
        return {}
    try:
        parsed = json.loads(body)
    except ValueError:
        logger.debug("Request body is not JSON; sending empty context to the hook")
        return {}
    if not isinstance(parsed, dict):
        logger.debug(
            "Request body JSON is not an object; sending empty context to the hook"
        )
        return {}
    context = parsed.get(context_field)
    if context is None:
        return {}
    if not isinstance(context, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Request body field {context_field!r} must be "
                "a JSON object"
            ),
        )
    return context


class HookAuthorizer:
    """Calls the external authorization hook for every authenticated request."""

    def __init__(self, config: HookConfig, transport: Any | None = None) -> None:
        self.config = config
        httpx = _import_httpx()
        # One client for the process lifetime keeps the connection pool warm.
        # Tests pass an httpx.MockTransport here instead.
        self._client = httpx.AsyncClient(
            timeout=config.timeout_seconds, transport=transport
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def authorize(self, request: Request, user: dict[str, Any]) -> None:
        """Raise unless the hook explicitly allows this request."""
        context = await self._extract_context(request)
        payload = {
            "user_id": user.get("user_id"),
            "token": _bearer_token(request),
            "context": context,
            "method": request.method,
            "path": request.url.path,
        }
        try:
            response = await self._client.post(self.config.url, json=payload)
        except Exception as exc:  # noqa: BLE001 - connect/timeout/protocol all fail closed
            logger.warning(
                "Authorization hook unreachable at %s: %s", self.config.url, exc
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_UNAVAILABLE_DETAIL,
            ) from exc

        if response.status_code in (
            status.HTTP_401_UNAUTHORIZED,
            status.HTTP_403_FORBIDDEN,
        ):
            detail = self._reason_from(response) or _DEFAULT_DENY_DETAIL
            raise HTTPException(status_code=response.status_code, detail=detail)

        if response.status_code != status.HTTP_200_OK:
            logger.warning(
                "Authorization hook returned unexpected status %d for %s %s",
                response.status_code,
                request.method,
                request.url.path,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_UNAVAILABLE_DETAIL,
            )

        decision = self._parse_decision(response)
        if decision is None:
            logger.warning(
                "Authorization hook returned a malformed decision (no boolean "
                "'allowed') for %s %s",
                request.method,
                request.url.path,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_UNAVAILABLE_DETAIL,
            )
        allowed, reason = decision
        if not allowed:
            logger.info(
                "Authorization hook denied %s %s for user %s: %s",
                request.method,
                request.url.path,
                user.get("user_id"),
                reason or "no reason given",
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=reason or _DEFAULT_DENY_DETAIL,
            )
        logger.debug(
            "Authorization hook allowed %s %s for user %s",
            request.method,
            request.url.path,
            user.get("user_id"),
        )

    async def _extract_context(self, request: Request) -> dict[str, Any]:
        """Read the application-context blob from the request body."""
        return await extract_request_context(request, self.config.context_field)

    def _parse_decision(self, response: Any) -> tuple[bool, str | None] | None:
        """Return ``(allowed, reason)``, or ``None`` for a malformed decision."""
        try:
            decision = response.json()
        except ValueError:
            return None
        if not isinstance(decision, dict):
            return None
        allowed = decision.get("allowed")
        if not isinstance(allowed, bool):
            return None
        return allowed, self._reason_from(response)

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


def build_authorizer(config: ServerConfig) -> HookAuthorizer | None:
    """Return a ``HookAuthorizer`` when a hook URL is configured, else ``None``.

    Raises ``RuntimeError`` at startup when the hook is configured but httpx
    is not installed, so a mis-provisioned deployment fails fast instead of
    failing every request at runtime.
    """
    if not config.hook.url:
        return None
    return HookAuthorizer(config.hook)
