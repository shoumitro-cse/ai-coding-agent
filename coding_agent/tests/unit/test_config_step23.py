"""Tests for plan section 23 — config."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.config import AgentConfig, ConfigLoader, EnvOverrides, TomlLoader


# ----- TomlLoader --------------------------------------------------------
def test_toml_missing_returns_empty(tmp_path: Path) -> None:
    assert TomlLoader().load_file(tmp_path / "no.toml") == {}


def test_toml_reads_file(tmp_path: Path) -> None:
    p = tmp_path / "c.toml"
    p.write_text('[llm]\nmodel = "x"\n')
    out = TomlLoader().load_file(p)
    assert out == {"llm": {"model": "x"}}


def test_toml_bad_file_returns_empty(tmp_path: Path) -> None:
    p = tmp_path / "bad.toml"
    p.write_text("@@@@@@@@")
    assert TomlLoader().load_file(p) == {}


# ----- EnvOverrides ------------------------------------------------------
def test_env_legacy_short_names() -> None:
    cfg = AgentConfig()
    EnvOverrides({"AGENT_LLM_MODEL": "qwen3"}).apply(cfg)
    assert cfg.llm.model == "qwen3"


def test_env_provider_and_model_short_names() -> None:
    cfg = AgentConfig()
    EnvOverrides({"PROVIDER": "gemini", "MODEL": "gemini-2.5-flash"}).apply(cfg)
    assert cfg.llm.provider == "gemini"
    assert cfg.llm.model == "gemini-2.5-flash"


def test_env_double_underscore_nested() -> None:
    cfg = AgentConfig()
    EnvOverrides({"AGENT__LLM__PROVIDER": "openai"}).apply(cfg)
    assert cfg.llm.provider == "openai"


def test_env_int_coercion() -> None:
    cfg = AgentConfig()
    EnvOverrides({"AGENT__MAX_STEPS": "20"}).apply(cfg)
    assert cfg.max_steps == 20


def test_env_float_coercion() -> None:
    cfg = AgentConfig()
    EnvOverrides({"AGENT__LLM__TEMPERATURE": "0.7"}).apply(cfg)
    assert cfg.llm.temperature == 0.7


def test_env_bool_coercion() -> None:
    cfg = AgentConfig()
    EnvOverrides({"AGENT__SAFETY__AUTO_APPROVE": "true"}).apply(cfg)
    assert cfg.safety.auto_approve is True


def test_env_unknown_field_ignored() -> None:
    cfg = AgentConfig()
    EnvOverrides({"AGENT__LLM__BOGUS_FIELD": "x"}).apply(cfg)
    assert not hasattr(cfg.llm, "bogus_field")


def test_env_bad_int_keeps_old_value() -> None:
    cfg = AgentConfig()
    cfg.max_steps = 5
    EnvOverrides({"AGENT__MAX_STEPS": "notanint"}).apply(cfg)
    assert cfg.max_steps == 5


def test_env_no_prefix_ignored() -> None:
    cfg = AgentConfig()
    EnvOverrides({"FOO_LLM_MODEL": "x"}).apply(cfg)
    assert cfg.llm.model != "x"


# ----- ConfigLoader -----------------------------------------------------
def test_loader_no_files_returns_defaults(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    cfg = ConfigLoader().load(tmp_path)
    assert isinstance(cfg, AgentConfig)
    assert cfg.repo_root == str(tmp_path)


def test_loader_legacy_ctor_signature(tmp_path: Path) -> None:
    cfg = ConfigLoader(tmp_path).load()
    assert cfg.repo_root == str(tmp_path)


def test_loader_repo_toml_overrides_defaults(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "config.toml").write_text(
        '[llm]\nmodel = "from-repo-toml"\n[safety]\nmode = "read_only"\n'
    )
    cfg = ConfigLoader().load(tmp_path)
    assert cfg.llm.model == "from-repo-toml"
    assert cfg.safety.mode == "read_only"


def test_loader_env_beats_toml(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "config.toml").write_text(
        '[llm]\nmodel = "from-toml"\n'
    )
    monkeypatch.setenv("AGENT__LLM__MODEL", "from-env")
    cfg = ConfigLoader().load(tmp_path)
    assert cfg.llm.model == "from-env"


def test_loader_user_then_repo_precedence(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    user_cfg = home / ".config" / "agent"
    user_cfg.mkdir(parents=True)
    (user_cfg / "config.toml").write_text('[llm]\nmodel = "user-default"\n')
    monkeypatch.setenv("HOME", str(home))
    repo = tmp_path / "repo"
    (repo / ".agent").mkdir(parents=True)
    (repo / ".agent" / "config.toml").write_text('[llm]\nmodel = "repo-override"\n')
    cfg = ConfigLoader().load(repo)
    assert cfg.llm.model == "repo-override"


def test_loader_user_default_when_no_repo_file(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    user_cfg = home / ".config" / "agent"
    user_cfg.mkdir(parents=True)
    (user_cfg / "config.toml").write_text('[llm]\nmodel = "user-default"\n')
    monkeypatch.setenv("HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    cfg = ConfigLoader().load(repo)
    assert cfg.llm.model == "user-default"


def test_loader_injectable_dependencies(tmp_path: Path) -> None:
    cfg = ConfigLoader(
        tmp_path,
        toml_loader=TomlLoader(),
        env_overrides=EnvOverrides({}),
    ).load()
    assert cfg.repo_root == str(tmp_path)
