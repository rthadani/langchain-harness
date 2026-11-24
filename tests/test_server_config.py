"""Tests for the [server] config section."""

from __future__ import annotations

from pathlib import Path

import pytest

from langchain_harness.config import (
    Config,
    HookConfig,
    ServerConfig,
    SqlPolicyConfig,
    ToolHookConfig,
    resolve_config,
)


def _clear_keys(monkeypatch) -> None:
    for key in ("HARNESS_MODEL", "HARNESS_PROVIDER", "HARNESS_BASE_URL", "HARNESS_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    for key in ("HARNESS_SERVER_HOST", "HARNESS_SERVER_PORT", "HARNESS_SERVER_ENABLE_SHELL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("HARNESS_SERVER_INJECT_CONTEXT", raising=False)
    for key in (
        "HARNESS_SERVER_AUTH_MODES",
        "HARNESS_SERVER_JWT_ISSUER",
        "HARNESS_SERVER_JWT_AUDIENCE",
        "HARNESS_SERVER_JWT_USER_CLAIM",
        "HARNESS_SERVER_JWT_ALGORITHMS",
        "HARNESS_SERVER_JWT_JWKS_URL",
        "HARNESS_SERVER_JWT_CLOCK_SKEW_SECONDS",
        "HARNESS_SERVER_JWT_DISCOVERY_TIMEOUT_SECONDS",
        "HARNESS_SERVER_HOOK_URL",
        "HARNESS_SERVER_HOOK_TIMEOUT_SECONDS",
        "HARNESS_SERVER_HOOK_CONTEXT_FIELD",
        "HARNESS_SERVER_TOOL_HOOK_URL",
        "HARNESS_SERVER_TOOL_HOOK_TIMEOUT_SECONDS",
        "HARNESS_SERVER_SQL_POLICY_TOOL_PATTERN",
        "HARNESS_SERVER_SQL_POLICY_SQL_ARGUMENT",
        "HARNESS_SERVER_SQL_POLICY_SCOPE_URL",
        "HARNESS_SERVER_SQL_POLICY_SCOPE_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)


def test_server_defaults(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    config = resolve_config(tmp_path)
    assert config.server == ServerConfig()


def test_server_from_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server]\nhost = '0.0.0.0'\nport = 9000\nenable_shell = true\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.host == "0.0.0.0"
    assert config.server.port == 9000
    assert config.server.enable_shell is True


def test_server_env_overrides_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_HOST", "10.0.0.1")
    monkeypatch.setenv("HARNESS_SERVER_PORT", "8080")
    monkeypatch.setenv("HARNESS_SERVER_ENABLE_SHELL", "true")
    (tmp_path / "harness.toml").write_text(
        "[server]\nhost = '0.0.0.0'\nport = 9000\nenable_shell = false\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.host == "10.0.0.1"
    assert config.server.port == 8080
    assert config.server.enable_shell is True


def test_server_enable_shell_env_false(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_ENABLE_SHELL", "false")
    (tmp_path / "harness.toml").write_text(
        "[server]\nenable_shell = true\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.enable_shell is False


def test_server_inject_request_context_default_off(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    config = resolve_config(tmp_path)
    assert config.server.inject_request_context is False


def test_server_inject_request_context_from_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server]\ninject_request_context = true\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.inject_request_context is True


def test_server_inject_request_context_env_overrides_toml(
    tmp_path: Path, monkeypatch
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_INJECT_CONTEXT", "true")
    (tmp_path / "harness.toml").write_text(
        "[server]\ninject_request_context = false\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.inject_request_context is True


def test_server_inject_request_context_env_false_overrides_toml(
    tmp_path: Path, monkeypatch
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_INJECT_CONTEXT", "false")
    (tmp_path / "harness.toml").write_text(
        "[server]\ninject_request_context = true\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.inject_request_context is False


def test_server_inject_request_context_env_empty_falls_through_to_toml(
    tmp_path: Path, monkeypatch
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_INJECT_CONTEXT", "")
    (tmp_path / "harness.toml").write_text(
        "[server]\ninject_request_context = true\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.inject_request_context is True


def test_server_invalid_port_falls_back(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_PORT", "not-a-number")
    config = resolve_config(tmp_path)
    assert config.server.port == 8000


def test_server_auth_modes_default_is_trust(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    config = resolve_config(tmp_path)
    assert config.server.auth_modes == ("trust",)


def test_server_auth_modes_from_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server]\nauth_modes = ['jwt', 'trust']\n\n[server.jwt]\n"
        "issuer = 'https://id.example.com'\naudience = 'my-api'\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.auth_modes == ("jwt", "trust")


def test_server_auth_modes_env_overrides_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_AUTH_MODES", "trust,jwt")
    (tmp_path / "harness.toml").write_text(
        "[server]\nauth_modes = ['jwt', 'trust']\n\n[server.jwt]\nissuer = 'https://id.example.com'\naudience = 'my-api'\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.auth_modes == ("trust", "jwt")


def test_server_unknown_auth_mode_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server]\nauth_modes = ['oauth2']\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_server_duplicate_auth_modes_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server]\nauth_modes = ['trust', 'trust']\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_server_jwt_without_issuer_or_audience_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server]\nauth_modes = ['jwt']\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_server_jwt_config_from_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server]\nauth_modes = ['jwt']\n\n[server.jwt]\n"
        "issuer = 'https://id.example.com'\n"
        "audience = 'my-api'\n"
        "user_claim = 'email'\n"
        "algorithms = ['RS256']\n"
        "jwks_url = 'https://id.example.com/jwks'\n"
        "clock_skew_seconds = 120\n"
        "discovery_timeout_seconds = 10.0\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    jwt = config.server.jwt
    assert jwt.issuer == "https://id.example.com"
    assert jwt.audience == "my-api"
    assert jwt.user_claim == "email"
    assert jwt.algorithms == ("RS256",)
    assert jwt.jwks_url == "https://id.example.com/jwks"
    assert jwt.clock_skew_seconds == 120
    assert jwt.discovery_timeout_seconds == 10.0


def test_server_jwt_config_defaults_preserved(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server]\nauth_modes = ['jwt']\n\n[server.jwt]\n"
        "issuer = 'https://id.example.com'\naudience = 'my-api'\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    jwt = config.server.jwt
    assert jwt.audience == "my-api"
    assert jwt.user_claim == "sub"
    assert jwt.algorithms == ("RS256", "ES256", "PS256")
    assert jwt.jwks_url is None
    assert jwt.clock_skew_seconds == 60
    assert jwt.discovery_timeout_seconds == 5.0


def test_server_jwt_env_overrides_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_JWT_ISSUER", "https://env.example.com")
    monkeypatch.setenv("HARNESS_SERVER_JWT_AUDIENCE", "env-api")
    monkeypatch.setenv("HARNESS_SERVER_JWT_USER_CLAIM", "preferred_username")
    monkeypatch.setenv("HARNESS_SERVER_JWT_ALGORITHMS", "ES256,PS256")
    monkeypatch.setenv("HARNESS_SERVER_JWT_JWKS_URL", "https://env.example.com/jwks")
    monkeypatch.setenv("HARNESS_SERVER_JWT_CLOCK_SKEW_SECONDS", "90")
    monkeypatch.setenv("HARNESS_SERVER_JWT_DISCOVERY_TIMEOUT_SECONDS", "15.5")
    (tmp_path / "harness.toml").write_text(
        "[server]\nauth_modes = ['jwt']\n\n[server.jwt]\n"
        "issuer = 'https://id.example.com'\n"
        "audience = 'my-api'\n"
        "user_claim = 'email'\n"
        "algorithms = ['RS256']\n"
        "jwks_url = 'https://id.example.com/jwks'\n"
        "clock_skew_seconds = 120\n"
        "discovery_timeout_seconds = 10.0\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    jwt = config.server.jwt
    assert jwt.issuer == "https://env.example.com"
    assert jwt.audience == "env-api"
    assert jwt.user_claim == "preferred_username"
    assert jwt.algorithms == ("ES256", "PS256")
    assert jwt.jwks_url == "https://env.example.com/jwks"
    assert jwt.clock_skew_seconds == 90
    assert jwt.discovery_timeout_seconds == 15.5


def test_config_jwt_algorithm_hs256_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server]\nauth_modes = ['jwt']\n\n[server.jwt]\n"
        "issuer = 'https://id.example.com'\naudience = 'my-api'\n"
        "algorithms = ['HS256']\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_config_discovery_timeout_zero_preserved(
    tmp_path: Path, monkeypatch
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server]\nauth_modes = ['jwt']\n\n[server.jwt]\n"
        "issuer = 'https://id.example.com'\naudience = 'my-api'\n"
        "discovery_timeout_seconds = 0\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.jwt.discovery_timeout_seconds == 0.0


def test_server_hook_config_defaults(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    config = resolve_config(tmp_path)
    assert config.server.hook == HookConfig()


def test_server_hook_config_from_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.hook]\n"
        "url = 'http://authz.example.com/authorize'\n"
        "timeout_seconds = 2.5\n"
        "context_field = 'app'\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    hook = config.server.hook
    assert hook.url == "http://authz.example.com/authorize"
    assert hook.timeout_seconds == 2.5
    assert hook.context_field == "app"


def test_server_hook_env_overrides_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_HOOK_URL", "http://env.example.com/authorize")
    monkeypatch.setenv("HARNESS_SERVER_HOOK_TIMEOUT_SECONDS", "3.0")
    (tmp_path / "harness.toml").write_text(
        "[server.hook]\n"
        "url = 'http://authz.example.com/authorize'\n"
        "timeout_seconds = 2.5\n"
        "context_field = 'app'\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    hook = config.server.hook
    assert hook.url == "http://env.example.com/authorize"
    assert hook.timeout_seconds == 3.0
    assert hook.context_field == "app"


def test_server_hook_invalid_url_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    for bad_url in ("not-a-url", "ftp://x/y"):
        (tmp_path / "harness.toml").write_text(
            f"[server.hook]\nurl = '{bad_url}'\n",
            encoding="utf-8",
        )
        with pytest.raises(SystemExit):
            resolve_config(tmp_path)


def test_server_hook_empty_context_field_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.hook]\ncontext_field = ''\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


# --- [server.tool_hook] ---


def test_server_tool_hook_defaults(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    config = resolve_config(tmp_path)
    assert config.server.tool_hook == ToolHookConfig()


def test_server_tool_hook_from_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.tool_hook]\n"
        "url = 'http://authz.example.com/tool-authorize'\n"
        "timeout_seconds = 1.5\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.tool_hook == ToolHookConfig(
        url="http://authz.example.com/tool-authorize", timeout_seconds=1.5
    )


def test_server_tool_hook_env_overrides_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_TOOL_HOOK_URL", "http://env.example.com/hook")
    monkeypatch.setenv("HARNESS_SERVER_TOOL_HOOK_TIMEOUT_SECONDS", "2.0")
    (tmp_path / "harness.toml").write_text(
        "[server.tool_hook]\nurl = 'http://authz.example.com/hook'\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.tool_hook.url == "http://env.example.com/hook"
    assert config.server.tool_hook.timeout_seconds == 2.0


def test_server_tool_hook_invalid_url_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    for bad_url in ("not-a-url", "ftp://x/y"):
        (tmp_path / "harness.toml").write_text(
            f"[server.tool_hook]\nurl = '{bad_url}'\n",
            encoding="utf-8",
        )
        with pytest.raises(SystemExit):
            resolve_config(tmp_path)


# --- [server.sql_policy] ---


def test_server_sql_policy_defaults(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    config = resolve_config(tmp_path)
    assert config.server.sql_policy == SqlPolicyConfig()


def test_server_sql_policy_from_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.sql_policy]\n"
        "tool_pattern = '(?i).*query.*'\n"
        "sql_argument = 'query'\n"
        "scope_url = 'http://authz.example.com/scopes'\n"
        "scope_timeout_seconds = 2.5\n"
        "\n[server.sql_policy.protected_tables.equipment]\n"
        "column = 'region'\n"
        "\n[server.sql_policy.dev_scopes.alice]\n"
        "equipment = ['us-east', 42]\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    policy = config.server.sql_policy
    assert policy.tool_pattern == "(?i).*query.*"
    assert policy.sql_argument == "query"
    assert policy.scope_url == "http://authz.example.com/scopes"
    assert policy.scope_timeout_seconds == 2.5
    assert policy.protected_tables == (("equipment", "region"),)
    # Values keep their TOML type: numbers must stay numbers.
    assert policy.dev_scopes == (("alice", {"equipment": ("us-east", 42)}),)


def test_server_sql_policy_env_overrides_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_SERVER_SQL_POLICY_TOOL_PATTERN", "(?i).*db.*")
    monkeypatch.setenv("HARNESS_SERVER_SQL_POLICY_SQL_ARGUMENT", "query")
    monkeypatch.setenv("HARNESS_SERVER_SQL_POLICY_SCOPE_URL", "http://env.example.com/scopes")
    monkeypatch.setenv("HARNESS_SERVER_SQL_POLICY_SCOPE_TIMEOUT_SECONDS", "4.0")
    (tmp_path / "harness.toml").write_text(
        "[server.sql_policy]\n"
        "tool_pattern = '(?i).*sql.*'\n"
        "scope_url = 'http://authz.example.com/scopes'\n"
        "scope_timeout_seconds = 2.5\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    policy = config.server.sql_policy
    assert policy.tool_pattern == "(?i).*db.*"
    assert policy.sql_argument == "query"
    assert policy.scope_url == "http://env.example.com/scopes"
    assert policy.scope_timeout_seconds == 4.0


def test_server_sql_policy_bad_regex_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.sql_policy]\ntool_pattern = '([unclosed'\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_server_sql_policy_empty_sql_argument_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.sql_policy]\nsql_argument = '  '\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_server_sql_policy_bad_scope_url_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.sql_policy]\nscope_url = 'gopher://x'\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_server_sql_policy_protected_table_without_column_exits(
    tmp_path: Path, monkeypatch
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.sql_policy]\n"
        "dev_scopes = {}\n"
        "\n[server.sql_policy.protected_tables.equipment]\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_server_sql_policy_dev_scopes_bad_values_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.sql_policy]\n"
        "\n[server.sql_policy.dev_scopes.alice]\n"
        "equipment = ['ok']\n"
        "other = [['nested']]\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_server_sql_policy_protected_tables_without_scope_source_exits(
    tmp_path: Path, monkeypatch
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.sql_policy]\n"
        "\n[server.sql_policy.protected_tables.equipment]\n"
        "column = 'region'\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_server_sql_policy_protected_tables_with_dev_scopes_accepted(
    tmp_path: Path, monkeypatch
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[server.sql_policy]\n"
        "\n[server.sql_policy.protected_tables.equipment]\n"
        "column = 'region'\n"
        "\n[server.sql_policy.dev_scopes.\"*\"]\n"
        "equipment = ['public']\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.server.sql_policy.protected_tables == (("equipment", "region"),)
    assert config.server.sql_policy.dev_scopes == (("*", {"equipment": ("public",)}),)
