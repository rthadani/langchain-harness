"""Configuration resolution for the harness CLI."""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import tomllib

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PromptsConfig:
    """User-configurable prompt overrides for the harness.

    Each field maps to a prompt key in ``[prompts]`` in harness.toml.
    Values may be inline text or ``file:<relative-path>`` to load from a file.
    ``None`` means use the built-in default.
    """

    system: str | None = None
    summarize: str | None = None
    eval: str | None = None
    compact: str | None = None
    compact_nudge: str | None = None


@dataclass(frozen=True)
class CacheConfig:
    """Answer cache settings from the ``[cache]`` TOML section and env vars.

    Cached answers are workspace-scoped and TTL-bounded. A hit injects the
    earlier turn's work as a bootstrap reference, and the agent re-runs tools
    against current data to derive a fresh answer.
    """

    response_cache: bool = True
    response_cache_ttl_seconds: int = 3600
    response_cache_threshold: float = 0.9
    embeddings_model: str | None = None


@dataclass(frozen=True)
class EvalConfig:
    """Optional override for the model that judges a session.

    ``None`` reuses the main model, which keeps self-grading bias but changes
    no behavior. ``model`` is ``model`` or ``provider:model``; a bare id uses
    the configured provider.
    """

    model: str | None = None


@dataclass(frozen=True)
class CompactionConfig:
    """User-configurable conversation compaction thresholds.

    Either ``trigger_tokens`` or ``trigger_messages`` may be set, but not both.
    When neither is set the harness leaves compaction to deepagents defaults.
    """

    trigger_tokens: int | None = None
    trigger_messages: int | None = None
    keep_messages: int = 20


# Auth modes the server knows how to build. Order in ``auth_modes`` is the
# order they are tried; the first one holding a credential for the request wins.
KNOWN_AUTH_MODES = ("trust", "jwt")

# Asymmetric JWT algorithms only. HMAC (HS*) and 'none' are forbidden because
# the verifier uses the issuer's public JWKS: an attacker who can ask for a
# token signed with a shared secret would be able to forge tokens.
ALLOWED_JWT_ALGORITHMS = frozenset(
    {"RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "PS256", "PS384", "PS512", "EdDSA"}
)


@dataclass(frozen=True)
class JwtConfig:
    """OIDC/JWT verification settings used when ``jwt`` is an auth mode.

    Signing keys come from the issuer's JWKS, discovered through
    ``<issuer>/.well-known/openid-configuration`` unless ``jwks_url`` overrides
    it. Only asymmetric algorithms are supported, so there is no shared secret
    to leak or rotate by hand.
    """

    issuer: str | None = None
    audience: str | None = None
    user_claim: str = "sub"
    algorithms: tuple[str, ...] = ("RS256", "ES256", "PS256")
    jwks_url: str | None = None
    clock_skew_seconds: int = 60
    discovery_timeout_seconds: float = 5.0


@dataclass(frozen=True)
class HookConfig:
    """External authorization hook that gates every request before acceptance.

    When ``url`` is set, each authenticated request is forwarded to the hook
    together with the bearer token (when present) and the JSON
    application-context blob taken from the request body. The request only
    proceeds when the hook answers ``{"allowed": true}``; see
    ``langchain_harness.api.authorizer`` for the wire contract. The field
    name also names the body field extracted for request-context injection.
    """

    url: str | None = None
    timeout_seconds: float = 5.0
    # Single shared name for "the body field carrying the app-context blob",
    # used by the authorization hook and by request-context injection.
    context_field: str = "context"


@dataclass(frozen=True)
class ToolHookConfig:
    """External authorization hook that gates every tool invocation.

    When ``url`` is set, each tool call is forwarded to the hook together
    with the caller's user id and the tool arguments. The call only executes
    when the hook answers ``{"allowed": true}``; see
    ``langchain_harness.api.tool_hook`` for the wire contract.
    """

    url: str | None = None
    timeout_seconds: float = 3.0


@dataclass(frozen=True)
class SqlPolicyConfig:
    """SQL policy gate for generic SQL tools (e.g. a Databricks query MCP).

    Static schema knowledge lives here: which tables are policy-protected and
    which column of each carries the entitlement filter. Per-user entitlement
    values come from ``scope_url`` (external authz service) or ``dev_scopes``
    (static mapping for development/tests). The gate rewrites the SQL so the
    WHERE clause ceiling is authored by policy, never by the model or user.
    """

    tool_pattern: str = "(?i).*sql.*"
    sql_argument: str = "sql"
    protected_tables: tuple[tuple[str, str], ...] = ()  # (table, policy column)
    scope_url: str | None = None
    scope_timeout_seconds: float = 3.0
    # (user_id, {table: (value, ...)}); key "*" matches any unlisted user.
    dev_scopes: tuple[tuple[str, dict[str, tuple[str, ...]]], ...] = ()


@dataclass(frozen=True)
class ServerConfig:
    """Configuration for the multi-user web API server."""

    host: str = "127.0.0.1"
    port: int = 8000
    enable_shell: bool = False
    auth_modes: tuple[str, ...] = ("trust",)
    jwt: JwtConfig = field(default_factory=JwtConfig)
    hook: HookConfig = field(default_factory=HookConfig)
    tool_hook: ToolHookConfig = field(default_factory=ToolHookConfig)
    sql_policy: SqlPolicyConfig = field(default_factory=SqlPolicyConfig)
    inject_request_context: bool = False
    admin_token: str | None = None


@dataclass(frozen=True)
class Config:
    """Resolved harness model configuration."""

    provider: str
    model: str
    base_url: str | None = None
    api_key: str | None = None
    compaction: CompactionConfig = field(default_factory=CompactionConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    prompts: PromptsConfig = field(default_factory=PromptsConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)


def _load_toml(path: Path) -> dict[str, Any]:
    """Load the optional ``harness.toml`` file."""
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except (tomllib.TOMLDecodeError, OSError) as exc:
        logger.warning("Malformed harness.toml %s: %s; ignoring", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def _parse_int(value: Any) -> int | None:
    """Parse a config value as a positive integer, returning ``None`` on failure."""
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_bool(value: Any) -> bool | None:
    """Parse a config value as a boolean, returning ``None`` on failure."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return None


def _resolve_prompt_value(value: Any, root: Path) -> str | None:
    """Resolve a prompt value from TOML: inline text or ``file:<path>`` reference."""
    if not isinstance(value, str) or not value.strip():
        return None
    stripped = value.strip()
    if stripped.startswith("file:"):
        rel = stripped[len("file:"):].strip()
        path = (root / rel).resolve()
        try:
            return path.read_text(encoding="utf-8").strip() or None
        except OSError as exc:
            logger.warning("Could not read prompt file %s: %s; using built-in default", path, exc)
            return None
    return stripped


def _resolve_prompts(toml_data: dict[str, Any], root: Path) -> PromptsConfig:
    """Build a ``PromptsConfig`` from the ``[prompts]`` TOML section."""
    section = toml_data.get("prompts", {})
    if not isinstance(section, dict):
        section = {}
    return PromptsConfig(
        system=_resolve_prompt_value(section.get("system"), root),
        summarize=_resolve_prompt_value(section.get("summarize"), root),
        eval=_resolve_prompt_value(section.get("eval"), root),
        compact=_resolve_prompt_value(section.get("compact"), root),
        compact_nudge=_resolve_prompt_value(section.get("compact_nudge"), root),
    )


def _resolve_cache(toml_data: dict[str, Any]) -> CacheConfig:
    """Build a ``CacheConfig`` from ``[cache]`` TOML and env vars."""
    section = toml_data.get("cache", {})
    if not isinstance(section, dict):
        section = {}

    defaults = CacheConfig()

    response_cache = _parse_bool(os.environ.get("HARNESS_RESPONSE_CACHE"))
    if response_cache is None:
        response_cache = _parse_bool(section.get("response_cache"))
    if response_cache is None:
        response_cache = defaults.response_cache

    ttl = (
        _parse_int(os.environ.get("HARNESS_RESPONSE_CACHE_TTL_SECONDS"))
        or _parse_int(section.get("response_cache_ttl_seconds"))
        or defaults.response_cache_ttl_seconds
    )

    # 0.0 is a valid threshold, so this cannot use an ``or`` chain.
    threshold = _parse_float(os.environ.get("HARNESS_RESPONSE_CACHE_THRESHOLD"))
    if threshold is None:
        threshold = _parse_float(section.get("response_cache_threshold"))
    if threshold is None:
        threshold = defaults.response_cache_threshold
    threshold = min(max(threshold, 0.0), 1.0)

    embeddings_model = (
        os.environ.get("HARNESS_EMBEDDINGS_MODEL")
        or section.get("embeddings_model")
        or defaults.embeddings_model
    )

    return CacheConfig(
        response_cache=response_cache,
        response_cache_ttl_seconds=ttl,
        response_cache_threshold=threshold,
        embeddings_model=embeddings_model,
    )


def _resolve_eval(toml_data: dict[str, Any]) -> EvalConfig:
    """Build an ``EvalConfig`` from [eval] TOML and ``HARNESS_EVAL_MODEL``.

    Raises ``SystemExit`` when the spec has an empty provider or model half:
    silently falling back would grade sessions with the wrong judge.
    """
    section = toml_data.get("eval", {})
    if not isinstance(section, dict):
        section = {}

    raw = os.environ.get("HARNESS_EVAL_MODEL") or section.get("model")
    spec = raw.strip() if isinstance(raw, str) else ""
    if not spec:
        return EvalConfig()

    provider, sep, model_id = spec.partition(":")
    if sep and (not provider.strip() or not model_id.strip()):
        print(
            "Error: [eval] model must be 'model' or 'provider:model'.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    return EvalConfig(model=spec)


def _resolve_compaction(toml_data: dict[str, Any]) -> CompactionConfig:
    """Build a ``CompactionConfig`` from [compaction] TOML and env vars.

    Raises ``SystemExit`` if both trigger types are configured.
    """
    toml_section = toml_data.get("compaction", {})
    if not isinstance(toml_section, dict):
        toml_section = {}

    trigger_tokens = (
        _parse_int(os.environ.get("HARNESS_COMPACTION_TRIGGER_TOKENS"))
        or _parse_int(toml_section.get("trigger_tokens"))
    )
    trigger_messages = (
        _parse_int(os.environ.get("HARNESS_COMPACTION_TRIGGER_MESSAGES"))
        or _parse_int(toml_section.get("trigger_messages"))
    )
    keep_messages = (
        _parse_int(os.environ.get("HARNESS_COMPACTION_KEEP_MESSAGES"))
        or _parse_int(toml_section.get("keep_messages"))
        or 20
    )

    if trigger_tokens is not None and trigger_messages is not None:
        print(
            "Error: [compaction] trigger_tokens and trigger_messages are mutually exclusive.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    return CompactionConfig(
        trigger_tokens=trigger_tokens,
        trigger_messages=trigger_messages,
        keep_messages=keep_messages,
    )


def _api_key_fallback(provider: str) -> str | None:
    """Fall back to known provider-specific API key env vars."""
    if provider == "openai":
        return os.environ.get("OPENAI_API_KEY")
    if provider == "anthropic":
        return os.environ.get("ANTHROPIC_API_KEY")
    return None


def _split_list(value: Any) -> tuple[str, ...] | None:
    """Parse a list (TOML array or comma-separated string)."""
    if value is None:
        return None
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, list | tuple):
        items = [str(item) for item in value]
    else:
        return None
    items = tuple(item.strip() for item in items if item.strip())
    return items or None


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _resolve_jwt(toml_data: dict[str, Any]) -> JwtConfig:
    """Build a ``JwtConfig`` from the ``[server.jwt]`` TOML section."""
    server_section = toml_data.get("server", {})
    if not isinstance(server_section, dict):
        server_section = {}
    section = server_section.get("jwt", {})
    if not isinstance(section, dict):
        section = {}

    defaults = JwtConfig()
    clock_skew = _parse_int(
        os.environ.get("HARNESS_SERVER_JWT_CLOCK_SKEW_SECONDS")
        or section.get("clock_skew_seconds")
    )
    algorithms_raw = _split_list(
        os.environ.get("HARNESS_SERVER_JWT_ALGORITHMS") or section.get("algorithms")
    )
    algorithms = (
        tuple(algo.upper() for algo in algorithms_raw)
        if algorithms_raw
        else defaults.algorithms
    )
    bad_algorithms = [algo for algo in algorithms if algo not in ALLOWED_JWT_ALGORITHMS]
    if bad_algorithms:
        print(
            f"Error: [server.jwt] algorithms contains {bad_algorithms[0]!r}, "
            "which is not an allowed algorithm. Only asymmetric algorithms are "
            f"permitted: {', '.join(sorted(ALLOWED_JWT_ALGORITHMS))}. "
            "HMAC (HS*) and 'none' are never allowed.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    discovery_timeout = _parse_float(
        os.environ.get("HARNESS_SERVER_JWT_DISCOVERY_TIMEOUT_SECONDS")
        or section.get("discovery_timeout_seconds")
    )

    return JwtConfig(
        issuer=os.environ.get("HARNESS_SERVER_JWT_ISSUER")
        or section.get("issuer")
        or defaults.issuer,
        audience=os.environ.get("HARNESS_SERVER_JWT_AUDIENCE")
        or section.get("audience")
        or defaults.audience,
        user_claim=os.environ.get("HARNESS_SERVER_JWT_USER_CLAIM")
        or section.get("user_claim")
        or defaults.user_claim,
        algorithms=algorithms,
        jwks_url=os.environ.get("HARNESS_SERVER_JWT_JWKS_URL")
        or section.get("jwks_url")
        or defaults.jwks_url,
        clock_skew_seconds=defaults.clock_skew_seconds if clock_skew is None else clock_skew,
        discovery_timeout_seconds=defaults.discovery_timeout_seconds
        if discovery_timeout is None
        else discovery_timeout,
    )


def _resolve_auth_modes(toml_data: dict[str, Any]) -> tuple[tuple[str, ...], JwtConfig]:
    """Resolve ``[server] auth_modes`` and validate the combination.

    Returns the validated modes and the ``JwtConfig`` resolved from the same
    TOML section so the caller does not resolve it twice.

    Raises ``SystemExit`` for an unknown mode, or for ``jwt`` without the
    required ``issuer`` and ``audience``: deployment mistakes that would
    otherwise surface as 401s.
    """
    server_section = toml_data.get("server", {})
    if not isinstance(server_section, dict):
        server_section = {}

    modes_raw = _split_list(
        os.environ.get("HARNESS_SERVER_AUTH_MODES")
        or server_section.get("auth_modes")
    )
    modes = tuple(mode.lower() for mode in modes_raw) if modes_raw else ("trust",)

    unknown = [mode for mode in modes if mode not in KNOWN_AUTH_MODES]
    if unknown:
        print(
            f"Error: unknown [server] auth_modes entry {unknown[0]!r}. "
            f"Known modes: {', '.join(KNOWN_AUTH_MODES)}.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if len(set(modes)) != len(modes):
        print("Error: [server] auth_modes contains duplicates.", file=sys.stderr)
        raise SystemExit(1)

    jwt = _resolve_jwt(toml_data)
    if "jwt" in modes:
        missing = []
        if not jwt.issuer:
            missing.append("issuer")
        if not jwt.audience:
            missing.append("audience")
        if missing:
            print(
                f"Error: [server] auth_modes includes 'jwt' but [server.jwt] "
                f"is missing required key(s): {', '.join(missing)}.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    return modes, jwt


def _resolve_hook(toml_data: dict[str, Any]) -> HookConfig:
    """Build a ``HookConfig`` from the ``[server.hook]`` TOML section."""
    server_section = toml_data.get("server", {})
    if not isinstance(server_section, dict):
        server_section = {}
    section = server_section.get("hook", {})
    if not isinstance(section, dict):
        section = {}

    defaults = HookConfig()
    url = os.environ.get("HARNESS_SERVER_HOOK_URL") or section.get("url") or defaults.url
    timeout = _parse_float(
        os.environ.get("HARNESS_SERVER_HOOK_TIMEOUT_SECONDS")
        or section.get("timeout_seconds")
    )
    # Empty-string env vars fall through to TOML via the ``or`` chain (same
    # quirk as ``_resolve_jwt``). A present-but-empty value from either source
    # is a deployment mistake and is rejected instead of silently becoming the
    # default field name.
    raw_context_field = (
        os.environ.get("HARNESS_SERVER_HOOK_CONTEXT_FIELD")
        or section.get("context_field")
    )
    if raw_context_field is not None and not str(raw_context_field).strip():
        print(
            "Error: [server.hook] context_field must be a non-empty field name.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    context_field = (
        str(raw_context_field) if raw_context_field is not None else defaults.context_field
    )

    if url is not None:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            print(
                f"Error: [server.hook] url {url!r} is not a valid http(s) URL.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    return HookConfig(
        url=url,
        timeout_seconds=defaults.timeout_seconds if timeout is None else timeout,
        context_field=context_field,
    )


def _resolve_tool_hook(toml_data: dict[str, Any]) -> ToolHookConfig:
    """Build a ``ToolHookConfig`` from the ``[server.tool_hook]`` TOML section."""
    server_section = toml_data.get("server", {})
    if not isinstance(server_section, dict):
        server_section = {}
    section = server_section.get("tool_hook", {})
    if not isinstance(section, dict):
        section = {}

    defaults = ToolHookConfig()
    url = (
        os.environ.get("HARNESS_SERVER_TOOL_HOOK_URL")
        or section.get("url")
        or defaults.url
    )
    timeout = _parse_float(
        os.environ.get("HARNESS_SERVER_TOOL_HOOK_TIMEOUT_SECONDS")
        or section.get("timeout_seconds")
    )

    if url is not None:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            print(
                f"Error: [server.tool_hook] url {url!r} is not a valid http(s) URL.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    return ToolHookConfig(
        url=url,
        timeout_seconds=defaults.timeout_seconds if timeout is None else timeout,
    )


def _resolve_sql_policy(toml_data: dict[str, Any]) -> SqlPolicyConfig:
    """Build a ``SqlPolicyConfig`` from the ``[server.sql_policy]`` TOML section.

    Raises ``SystemExit`` for configuration that would silently weaken the
    gate: an unmatchable ``tool_pattern``, a protected table with no policy
    column, or protected tables with no entitlement source (the gate would
    deny every query).
    """
    server_section = toml_data.get("server", {})
    if not isinstance(server_section, dict):
        server_section = {}
    section = server_section.get("sql_policy", {})
    if not isinstance(section, dict):
        section = {}

    defaults = SqlPolicyConfig()
    tool_pattern = (
        os.environ.get("HARNESS_SERVER_SQL_POLICY_TOOL_PATTERN")
        or section.get("tool_pattern")
        or defaults.tool_pattern
    )
    sql_argument = (
        os.environ.get("HARNESS_SERVER_SQL_POLICY_SQL_ARGUMENT")
        or section.get("sql_argument")
        or defaults.sql_argument
    )
    scope_url = (
        os.environ.get("HARNESS_SERVER_SQL_POLICY_SCOPE_URL")
        or section.get("scope_url")
        or defaults.scope_url
    )
    scope_timeout = _parse_float(
        os.environ.get("HARNESS_SERVER_SQL_POLICY_SCOPE_TIMEOUT_SECONDS")
        or section.get("scope_timeout_seconds")
    )

    if not str(tool_pattern).strip() or _compile_pattern(tool_pattern) is None:
        print(
            f"Error: [server.sql_policy] tool_pattern {tool_pattern!r} is not a "
            "usable regular expression.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if not str(sql_argument).strip():
        print(
            "Error: [server.sql_policy] sql_argument must be a non-empty argument name.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if scope_url is not None:
        parsed = urlparse(scope_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            print(
                f"Error: [server.sql_policy] scope_url {scope_url!r} is not a "
                "valid http(s) URL.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    raw_tables = section.get("protected_tables") or {}
    if not isinstance(raw_tables, dict):
        print(
            "Error: [server.sql_policy] protected_tables must be a table of "
            "[table] sections with a 'column' key.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    protected_tables: list[tuple[str, str]] = []
    for table, spec in raw_tables.items():
        if (
            not isinstance(spec, dict)
            or not isinstance(spec.get("column"), str)
            or not spec["column"].strip()
            or not str(table).strip()
        ):
            print(
                f"Error: [server.sql_policy] protected_tables entry {table!r} "
                "must map a table name to a non-empty string 'column'.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        protected_tables.append((str(table), str(spec["column"])))

    raw_scopes = section.get("dev_scopes") or {}
    if not isinstance(raw_scopes, dict):
        print(
            "Error: [server.sql_policy] dev_scopes must be a [user] table of "
            "tables mapping table names to value lists.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    dev_scopes: list[tuple[str, dict[str, tuple[str, ...]]]] = []
    for user, tables in raw_scopes.items():
        if not isinstance(tables, dict):
            print(
                f"Error: [server.sql_policy] dev_scopes entry for user {user!r} "
                "must map table names to lists of values.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        normalized: dict[str, tuple[str, ...]] = {}
        for table, values in tables.items():
            if not isinstance(values, list) or not all(
                isinstance(v, (str, int, float)) and not isinstance(v, bool)
                for v in values
            ):
                print(
                    f"Error: [server.sql_policy] dev_scopes values for user "
                    f"{user!r}, table {table!r} must be a list of strings or "
                    "numbers.",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            # Values keep their TOML type (str/int/float): the gate renders
            # them as SQL string or number literals accordingly.
            normalized[str(table)] = tuple(values)
        dev_scopes.append((str(user), normalized))

    if protected_tables and scope_url is None and not dev_scopes:
        print(
            "Error: [server.sql_policy] protected_tables requires an entitlement "
            "source: set scope_url or dev_scopes, otherwise every query would "
            "be denied.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    return SqlPolicyConfig(
        tool_pattern=str(tool_pattern),
        sql_argument=str(sql_argument),
        protected_tables=tuple(protected_tables),
        scope_url=scope_url,
        scope_timeout_seconds=(
            defaults.scope_timeout_seconds if scope_timeout is None else scope_timeout
        ),
        dev_scopes=tuple(dev_scopes),
    )


def _compile_pattern(pattern: str) -> re.Pattern[str] | None:
    """Compile *pattern*, returning ``None`` when it is not a valid regex."""
    try:
        return re.compile(pattern)
    except re.error:
        return None


def _resolve_server(toml_data: dict[str, Any]) -> ServerConfig:
    """Build a ``ServerConfig`` from [server] TOML and env vars."""
    toml_section = toml_data.get("server", {})
    if not isinstance(toml_section, dict):
        toml_section = {}

    host = os.environ.get("HARNESS_SERVER_HOST") or toml_section.get("host") or "127.0.0.1"

    port_env = os.environ.get("HARNESS_SERVER_PORT")
    port_val = int(port_env) if port_env and port_env.isdigit() else None
    port = port_val if port_val and port_val > 0 else int(toml_section.get("port", 8000))

    shell_env = os.environ.get("HARNESS_SERVER_ENABLE_SHELL", "").lower()
    if shell_env in {"1", "true", "yes"}:
        enable_shell = True
    elif shell_env in {"0", "false", "no"}:
        enable_shell = False
    else:
        enable_shell = bool(toml_section.get("enable_shell", False))

    inject_env = os.environ.get("HARNESS_SERVER_INJECT_CONTEXT", "").lower()
    if inject_env in {"1", "true", "yes"}:
        inject_request_context = True
    elif inject_env in {"0", "false", "no"}:
        inject_request_context = False
    else:
        inject_request_context = bool(toml_section.get("inject_request_context", False))

    auth_modes, jwt = _resolve_auth_modes(toml_data)

    return ServerConfig(
        host=host,
        port=port,
        enable_shell=enable_shell,
        auth_modes=auth_modes,
        jwt=jwt,
        hook=_resolve_hook(toml_data),
        tool_hook=_resolve_tool_hook(toml_data),
        sql_policy=_resolve_sql_policy(toml_data),
        inject_request_context=inject_request_context,
        admin_token=(
            os.environ.get("HARNESS_SERVER_ADMIN_TOKEN")
            or (str(v) if (v := toml_section.get("admin_token")) else None)
            or None
        ),
    )


def resolve_config(
    cwd: Path,
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> Config:
    """Resolve configuration from env > CLI flags > ``harness.toml``.

    Raises ``SystemExit`` with a helpful message if the model is not set.
    """
    toml = _load_toml(cwd / "harness.toml")
    toml_model = toml.get("model", {}) if isinstance(toml.get("model"), dict) else {}

    resolved_provider = (
        os.environ.get("HARNESS_PROVIDER")
        or provider
        or toml_model.get("provider")
        or "anthropic"
    )

    resolved_model = (
        os.environ.get("HARNESS_MODEL")
        or model
        or toml_model.get("model")
    )

    resolved_base_url = (
        os.environ.get("HARNESS_BASE_URL")
        or base_url
        or toml_model.get("base_url")
    )

    resolved_api_key = (
        os.environ.get("HARNESS_API_KEY")
        or api_key
        or toml_model.get("api_key")
        or _api_key_fallback(resolved_provider)
    )

    if not resolved_model:
        print(
            "Error: no model configured. Set HARNESS_MODEL, pass --model, "
            "or add [model] model = '...' to harness.toml.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    compaction = _resolve_compaction(toml)
    server = _resolve_server(toml)
    prompts = _resolve_prompts(toml, cwd)
    eval_config = _resolve_eval(toml)
    cache = _resolve_cache(toml)

    return Config(
        provider=resolved_provider,
        model=resolved_model,
        base_url=resolved_base_url,
        api_key=resolved_api_key,
        compaction=compaction,
        server=server,
        prompts=prompts,
        eval=eval_config,
        cache=cache,
    )
