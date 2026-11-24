"""Tests for the external authorization hook."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import httpx
import json
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from langchain_harness.api.app import create_app
from langchain_harness.api.auth import AuthChain, JwtAuthenticator
from langchain_harness.api.authorizer import HookAuthorizer, build_authorizer
from langchain_harness.config import Config, HookConfig, JwtConfig, ServerConfig

_UNAVAILABLE_DETAIL = "Authorization service is temporarily unavailable"


class _FakeAgent:
    """Minimal fake agent for auth tests that only hit /v1/sessions."""

    def __init__(self) -> None:
        self.stream_calls: list[Any] = []

    async def astream_events(self, input_data: Any, config: Any, *, version: str):
        yield {"event": "on_chat_model_stream", "data": {"chunk": _Chunk("ok")}}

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


class _Chunk:
    def __init__(self, content: str) -> None:
        self.content = content


def _hook_config(**kwargs: Any) -> HookConfig:
    return HookConfig(url="http://authz.test/authorize", **kwargs)


def _server_config_with_hook(**hook_kwargs: Any) -> ServerConfig:
    # url intentionally left unset: tests install a MockTransport-backed
    # authorizer on app.state.authz directly, so the lifespan-built one is
    # never used and no config validation is needed here.
    return ServerConfig(hook=HookConfig(**hook_kwargs))


@asynccontextmanager
async def _app_client(tmp_path: Any, monkeypatch: Any, *, config: Config):
    """Create an app with a fake agent cache and yield its HTTP client."""
    monkeypatch.chdir(tmp_path)

    app = create_app(tmp_path, config)
    cache = _FakeAgentCache()

    async with app.router.lifespan_context(app):
        app.state.get_agent = cache.get_agent
        app.state.agent_cache = cache
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            yield {"app": app, "client": client, "tmp_path": tmp_path}


def _hook_app(env: dict, handler: Any) -> list[dict]:
    seen: list[dict] = []

    def _handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return handler(request)

    env["app"].state.authz = HookAuthorizer(
        _hook_config(), transport=httpx.MockTransport(_handle)
    )
    return seen


def _trust_config() -> Config:
    return Config(provider="anthropic", model="test-model", server=_server_config_with_hook())


@pytest.mark.asyncio
async def test_hook_allows_request(tmp_path, monkeypatch) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        seen = _hook_app(env, lambda request: httpx.Response(200, json={"allowed": True}))
        resp = await env["client"].get("/v1/sessions", headers={"X-User-Id": "alice"})
        assert resp.status_code == 200
        assert seen == [
            {
                "user_id": "alice",
                "token": None,
                "context": {},
                "method": "GET",
                "path": "/v1/sessions",
            }
        ]


@pytest.mark.asyncio
async def test_hook_denies_with_reason(tmp_path, monkeypatch) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        seen = _hook_app(
            env,
            lambda request: httpx.Response(
                200, json={"allowed": False, "reason": "quota exceeded"}
            ),
        )
        resp = await env["client"].get("/v1/sessions", headers={"X-User-Id": "alice"})
        assert resp.status_code == 403
        assert resp.json()["detail"] == "quota exceeded"
        assert len(seen) == 1


@pytest.mark.asyncio
async def test_hook_denies_without_reason(tmp_path, monkeypatch) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        _hook_app(env, lambda request: httpx.Response(200, json={"allowed": False}))
        resp = await env["client"].get("/v1/sessions", headers={"X-User-Id": "alice"})
        assert resp.status_code == 403
        assert resp.json()["detail"] == "Request denied by authorization policy"


@pytest.mark.asyncio
async def test_hook_malformed_decision_fails_closed(tmp_path, monkeypatch) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        subcases: list[Any] = [
            lambda request: httpx.Response(200, json={}),
            lambda request: httpx.Response(200, json={"allowed": "yes"}),
            lambda request: httpx.Response(200, text="ok"),
        ]
        for handler in subcases:
            _hook_app(env, handler)
            resp = await env["client"].get(
                "/v1/sessions", headers={"X-User-Id": "alice"}
            )
            assert resp.status_code == 503, handler
            assert resp.json()["detail"] == _UNAVAILABLE_DETAIL


@pytest.mark.asyncio
async def test_hook_unreachable_fails_closed(tmp_path, monkeypatch) -> None:
    # No mock replacement: exercises the real lifespan-built authorizer end to
    # end. Port 9 is closed, so the hook is unreachable.
    config = Config(
        provider="anthropic",
        model="test-model",
        server=_server_config_with_hook(url="http://127.0.0.1:9/authorize"),
    )
    async with _app_client(tmp_path, monkeypatch, config=config) as env:
        resp = await env["client"].get("/v1/sessions", headers={"X-User-Id": "alice"})
        assert resp.status_code == 503
        assert resp.json()["detail"] == _UNAVAILABLE_DETAIL


@pytest.mark.asyncio
async def test_hook_unexpected_status_fails_closed(tmp_path, monkeypatch) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        for status_code in (500, 429):
            _hook_app(env, lambda request, code=status_code: httpx.Response(code))
            resp = await env["client"].get(
                "/v1/sessions", headers={"X-User-Id": "alice"}
            )
            assert resp.status_code == 503, status_code
            assert resp.json()["detail"] == _UNAVAILABLE_DETAIL


@pytest.mark.asyncio
async def test_hook_401_and_403_forwarded(tmp_path, monkeypatch) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        _hook_app(
            env,
            lambda request: httpx.Response(401, json={"reason": "token revoked"}),
        )
        resp = await env["client"].get("/v1/sessions", headers={"X-User-Id": "alice"})
        assert resp.status_code == 401
        assert resp.json()["detail"] == "token revoked"

        _hook_app(env, lambda request: httpx.Response(403, json={"reason": "nope"}))
        resp = await env["client"].get("/v1/sessions", headers={"X-User-Id": "alice"})
        assert resp.status_code == 403
        assert resp.json()["detail"] == "nope"

        _hook_app(env, lambda request: httpx.Response(401))
        resp = await env["client"].get("/v1/sessions", headers={"X-User-Id": "alice"})
        assert resp.status_code == 401
        assert resp.json()["detail"] == "Request denied by authorization policy"


@pytest.mark.asyncio
async def test_hook_receives_context_and_handler_still_parses_body(
    tmp_path, monkeypatch
) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        seen = _hook_app(env, lambda request: httpx.Response(200, json={"allowed": True}))
        resp = await env["client"].post(
            "/v1/sessions",
            json={"title": "hello", "context": {"tenant": "acme"}},
            headers={"X-User-Id": "alice"},
        )
        assert resp.status_code == 200
        assert resp.json()["title"] == "hello"
        assert seen[0]["context"] == {"tenant": "acme"}
        assert seen[0]["method"] == "POST"
        assert seen[0]["token"] is None


@pytest.mark.asyncio
async def test_non_object_context_field_rejected(tmp_path, monkeypatch) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        seen = _hook_app(env, lambda request: httpx.Response(200, json={"allowed": True}))
        resp = await env["client"].post(
            "/v1/sessions",
            json={"context": "nope"},
            headers={"X-User-Id": "alice"},
        )
        assert resp.status_code == 400
        assert "'context'" in resp.json()["detail"]
        assert seen == []


class _ConfigCapturingAgent:
    """Fake agent recording the config its turns are invoked with."""

    def __init__(self) -> None:
        self.configs: list[Any] = []

    async def astream_events(
        self, input_data: Any, config: Any, *, version: str
    ):
        self.configs.append(config)
        yield {"event": "on_chat_model_stream", "data": {"chunk": _Chunk("ok")}}

    async def aget_state(self, config: Any):
        return type("State", (), {"values": {"messages": []}})()


async def _create_session(env: dict, json_body: dict) -> str:
    resp = await env["client"].post(
        "/v1/sessions",
        json=json_body,
        headers={"X-User-Id": "alice"},
    )
    assert resp.status_code == 200
    return resp.json()["session_id"]


@pytest.mark.asyncio
async def test_message_route_stamps_context_into_agent_config(
    tmp_path, monkeypatch
) -> None:
    """The message route reads the body context and forwards it to the turn."""
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        _hook_app(env, lambda request: httpx.Response(200, json={"allowed": True}))
        agent = _ConfigCapturingAgent()
        env["app"].state.get_agent = _FakeAgentCache(agent).get_agent
        session_id = await _create_session(
            env, {"title": "s", "context": {"tenant": "acme"}}
        )

        resp = await env["client"].post(
            f"/v1/sessions/{session_id}/messages",
            json={"content": "hi", "context": {"tenant": "acme"}},
            headers={"X-User-Id": "alice"},
        )
        assert resp.status_code == 200
        assert agent.configs, "message route should have streamed a turn"
        configurable = agent.configs[0]["configurable"]
        assert configurable["harness_request_context"] == {"tenant": "acme"}


@pytest.mark.asyncio
async def test_message_route_omits_context_key_without_context(
    tmp_path, monkeypatch
) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        _hook_app(env, lambda request: httpx.Response(200, json={"allowed": True}))
        agent = _ConfigCapturingAgent()
        env["app"].state.get_agent = _FakeAgentCache(agent).get_agent
        session_id = await _create_session(env, {"title": "s"})

        resp = await env["client"].post(
            f"/v1/sessions/{session_id}/messages",
            json={"content": "hi"},
            headers={"X-User-Id": "alice"},
        )
        assert resp.status_code == 200
        assert agent.configs
        assert "harness_request_context" not in agent.configs[0]["configurable"]


@pytest.mark.asyncio
async def test_message_route_rejects_non_object_context(tmp_path, monkeypatch) -> None:
    """The route-level reader raises the same 400 the hook would."""
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        _hook_app(env, lambda request: httpx.Response(200, json={"allowed": True}))
        session_id = await _create_session(env, {"title": "s"})

        resp = await env["client"].post(
            f"/v1/sessions/{session_id}/messages",
            json={"content": "hi", "context": "nope"},
            headers={"X-User-Id": "alice"},
        )
        assert resp.status_code == 400
        assert "'context'" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_context_field_name_configurable(tmp_path, monkeypatch) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        seen: list[dict] = []

        def _handle(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content))
            return httpx.Response(200, json={"allowed": True})

        env["app"].state.authz = HookAuthorizer(
            _hook_config(context_field="app"), transport=httpx.MockTransport(_handle)
        )
        resp = await env["client"].post(
            "/v1/sessions",
            json={"app": {"k": 1}},
            headers={"X-User-Id": "alice"},
        )
        assert resp.status_code == 200
        assert seen[0]["context"] == {"k": 1}


@pytest.mark.asyncio
async def test_hook_not_called_when_authentication_fails(tmp_path, monkeypatch) -> None:
    async with _app_client(tmp_path, monkeypatch, config=_trust_config()) as env:
        seen = _hook_app(env, lambda request: httpx.Response(200, json={"allowed": True}))
        resp = await env["client"].get("/v1/sessions")
        assert resp.status_code == 400
        assert seen == []


# --- jwt mode + hook ---


def _rsa_keypair() -> tuple[bytes, bytes]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return private_pem, public_pem


class _FakeJWKClient:
    def __init__(self, public_key: bytes) -> None:
        self.public_key = public_key

    def get_signing_key_from_jwt(self, token: str) -> Any:
        return type("SigningKey", (), {"key": self.public_key})()


def _patch_jwk_client(jwt_auth: JwtAuthenticator, public_key: bytes) -> None:
    client = _FakeJWKClient(public_key)

    async def _fake_get_jwk_client(jwt_module: Any) -> Any:
        return client

    jwt_auth._get_jwk_client = _fake_get_jwk_client


def _jwt_config() -> ServerConfig:
    return ServerConfig(
        auth_modes=("jwt",),
        jwt=JwtConfig(
            issuer="https://test.example.com",
            audience="test-audience",
            jwks_url="https://test.example.com/.well-known/jwks.json",
        ),
    )


def _sign_jwt(
    private_key: bytes, *, sub: str = "alice", aud: str = "test-audience", exp: int | None = None
) -> str:
    import jwt as jwt_module

    now = int(datetime.now(timezone.utc).timestamp())
    payload: dict[str, Any] = {"sub": sub, "iss": "https://test.example.com"}
    if aud is not None:
        payload["aud"] = aud
    if exp is None:
        exp = now + 300
    payload["exp"] = exp
    return jwt_module.encode(payload, private_key, algorithm="RS256")


async def _jwt_auth_instance(app: Any) -> JwtAuthenticator:
    chain: AuthChain = app.state.auth
    for auth in chain.authenticators:
        if isinstance(auth, JwtAuthenticator):
            return auth
    raise RuntimeError("No JwtAuthenticator in chain")


@pytest.mark.asyncio
async def test_jwt_token_forwarded_to_hook(tmp_path, monkeypatch) -> None:
    private_key, public_key = _rsa_keypair()
    config = Config(provider="anthropic", model="test-model", server=_jwt_config())
    async with _app_client(tmp_path, monkeypatch, config=config) as env:
        jwt_auth = await _jwt_auth_instance(env["app"])
        _patch_jwk_client(jwt_auth, public_key)

        seen = _hook_app(env, lambda request: httpx.Response(200, json={"allowed": True}))
        token = _sign_jwt(private_key)
        resp = await env["client"].get(
            "/v1/sessions", headers={"Authorization": f"Bearer {token}"}
        )
        assert resp.status_code == 200
        assert seen[0]["token"] == token
        assert seen[0]["user_id"] == "alice"


# --- build_authorizer ---


def test_build_authorizer_without_url_returns_none() -> None:
    assert build_authorizer(ServerConfig()) is None


@pytest.mark.asyncio
async def test_build_authorizer_with_url_returns_authorizer() -> None:
    authorizer = build_authorizer(ServerConfig(hook=_hook_config()))
    assert isinstance(authorizer, HookAuthorizer)
    await authorizer.aclose()
