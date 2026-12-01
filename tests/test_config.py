from pathlib import Path

import pytest

from langchain_harness.config import (
    CacheConfig,
    CompactionConfig,
    Config,
    EvalConfig,
    resolve_config,
)


def _clear_keys(monkeypatch) -> None:
    for key in (
        "HARNESS_MODEL",
        "HARNESS_PROVIDER",
        "HARNESS_BASE_URL",
        "HARNESS_API_KEY",
        "HARNESS_EVAL_MODEL",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "HARNESS_RESPONSE_CACHE",
        "HARNESS_RESPONSE_CACHE_TTL_SECONDS",
        "HARNESS_RESPONSE_CACHE_THRESHOLD",
        "HARNESS_EMBEDDINGS_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)


def test_resolve_from_defaults(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    (tmp_path / "harness.toml").write_text(
        "[model]\nprovider = 'openai'\nmodel = 'gpt-4o'\n", encoding="utf-8"
    )
    config = resolve_config(tmp_path)
    assert config == Config(provider="openai", model="gpt-4o")


def test_env_overrides_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    (tmp_path / "harness.toml").write_text(
        "[model]\nprovider = 'openai'\nmodel = 'gpt-4o'\n", encoding="utf-8"
    )
    monkeypatch.setenv("HARNESS_MODEL", "claude-sonnet")
    monkeypatch.setenv("HARNESS_PROVIDER", "anthropic")
    config = resolve_config(tmp_path, model="gpt-3")
    assert config == Config(provider="anthropic", model="claude-sonnet")


def test_flags_override_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    (tmp_path / "harness.toml").write_text(
        "[model]\nprovider = 'anthropic'\nmodel = 'claude-3'\n", encoding="utf-8"
    )
    config = resolve_config(tmp_path, model="gpt-4")
    assert config == Config(provider="anthropic", model="gpt-4")


def test_api_key_fallback_anthropic(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("HARNESS_MODEL", "claude-3")
    config = resolve_config(tmp_path)
    assert config.api_key == "secret"


def test_api_key_fallback_openai(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "open-secret")
    monkeypatch.setenv("HARNESS_PROVIDER", "openai")
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    config = resolve_config(tmp_path)
    assert config.api_key == "open-secret"


def test_missing_model_exits(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    (tmp_path / "harness.toml").write_text("[model]\nprovider = 'openai'\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_base_url_resolution(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_BASE_URL", "http://example.com")
    config = resolve_config(tmp_path)
    assert config.base_url == "http://example.com"


def test_harness_api_key_beats_provider_fallback(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_API_KEY", "harness-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-secret")
    monkeypatch.setenv("HARNESS_MODEL", "claude-3")
    config = resolve_config(tmp_path)
    assert config.api_key == "harness-secret"


def test_malformed_toml_warns_and_returns_empty(tmp_path: Path, monkeypatch, caplog) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text("[model\nprovider = 'openai'\n", encoding="utf-8")
    with caplog.at_level("WARNING"):
        config = resolve_config(tmp_path)
    assert config == Config(provider="anthropic", model="gpt-4")
    assert "Malformed harness.toml" in caplog.text


def test_compaction_defaults_to_unconfigured(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    config = resolve_config(tmp_path)
    assert config.compaction == CompactionConfig()


def test_compaction_parsed_from_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[compaction]\ntrigger_tokens = 1000\nkeep_messages = 10\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.compaction.trigger_tokens == 1000
    assert config.compaction.trigger_messages is None
    assert config.compaction.keep_messages == 10


def test_compaction_env_overrides_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_COMPACTION_TRIGGER_TOKENS", "500")
    monkeypatch.setenv("HARNESS_COMPACTION_KEEP_MESSAGES", "5")
    (tmp_path / "harness.toml").write_text(
        "[compaction]\ntrigger_tokens = 1000\nkeep_messages = 10\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.compaction.trigger_tokens == 500
    assert config.compaction.keep_messages == 5


def test_compaction_mutual_exclusion_errors(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[compaction]\ntrigger_tokens = 1000\ntrigger_messages = 50\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        resolve_config(tmp_path)


def test_compaction_invalid_values_ignored(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[compaction]\ntrigger_tokens = 'lots'\nkeep_messages = -1\n",
        encoding="utf-8",
    )
    config = resolve_config(tmp_path)
    assert config.compaction.trigger_tokens is None
    assert config.compaction.keep_messages == 20


def test_eval_model_defaults_to_none(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")

    config = resolve_config(tmp_path)

    assert config.eval == EvalConfig()
    assert config.eval.model is None


def test_eval_model_from_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[eval]\nmodel = 'anthropic:claude-3-5-sonnet-latest'\n", encoding="utf-8"
    )

    config = resolve_config(tmp_path)

    assert config.eval.model == "anthropic:claude-3-5-sonnet-latest"


def test_eval_model_env_overrides_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_EVAL_MODEL", "openai:gpt-4o-mini")
    (tmp_path / "harness.toml").write_text(
        "[eval]\nmodel = 'anthropic:claude-3-5-sonnet-latest'\n", encoding="utf-8"
    )

    config = resolve_config(tmp_path)

    assert config.eval.model == "openai:gpt-4o-mini"


@pytest.mark.parametrize("spec", ["openai:", ":gpt-4o", " : ", "openai:   "])
def test_eval_model_rejects_malformed_spec(
    tmp_path: Path, monkeypatch, capsys, spec: str
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        f"[eval]\nmodel = '{spec}'\n", encoding="utf-8"
    )

    with pytest.raises(SystemExit):
        resolve_config(tmp_path)

    assert "model must be 'model' or 'provider:model'" in capsys.readouterr().err


def test_cache_defaults(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")

    config = resolve_config(tmp_path)

    assert config.cache == CacheConfig()


def test_cache_from_toml(tmp_path: Path, monkeypatch) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    (tmp_path / "harness.toml").write_text(
        "[cache]\n"
        "response_cache = false\n"
        "response_cache_ttl_seconds = 120\n"
        "response_cache_threshold = 0.8\n"
        "embeddings_model = 'text-embedding-3-small'\n",
        encoding="utf-8",
    )

    config = resolve_config(tmp_path)

    assert config.cache == CacheConfig(
        response_cache=False,
        response_cache_ttl_seconds=120,
        response_cache_threshold=0.8,
        embeddings_model="text-embedding-3-small",
    )


def test_cache_env_overrides_toml_and_clamps_threshold(
    tmp_path: Path, monkeypatch
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("HARNESS_MODEL", "gpt-4")
    monkeypatch.setenv("HARNESS_RESPONSE_CACHE", "false")
    monkeypatch.setenv("HARNESS_RESPONSE_CACHE_TTL_SECONDS", "60")
    monkeypatch.setenv("HARNESS_RESPONSE_CACHE_THRESHOLD", "1.5")
    monkeypatch.setenv("HARNESS_EMBEDDINGS_MODEL", "env-embedder")
    (tmp_path / "harness.toml").write_text(
        "[cache]\n"
        "response_cache = true\n"
        "response_cache_ttl_seconds = 120\n"
        "response_cache_threshold = 0.8\n"
        "embeddings_model = 'toml-embedder'\n",
        encoding="utf-8",
    )

    config = resolve_config(tmp_path)

    assert config.cache.response_cache is False
    assert config.cache.response_cache_ttl_seconds == 60
    assert config.cache.response_cache_threshold == 1.0  # clamped to [0, 1]
    assert config.cache.embeddings_model == "env-embedder"
