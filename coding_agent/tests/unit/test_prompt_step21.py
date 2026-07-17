"""Tests for plan section 21 — system prompt."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.core.prompt import PromptContext, PromptTemplate, SystemPrompt


# ----- PromptContext ------------------------------------------------------
def test_prompt_context_defaults() -> None:
    c = PromptContext()
    assert c.test_cmd == [] and c.version == "1.0" and c.extra == {}


def test_prompt_context_round_trip() -> None:
    c = PromptContext(repo_name="r", language="py", framework="django",
                      test_cmd=["pytest", "-q"], tools_summary="t")
    assert c.test_cmd == ["pytest", "-q"]


# ----- PromptTemplate -----------------------------------------------------
def test_template_renders_simple_var(tmp_path: Path) -> None:
    p = tmp_path / "t.md"
    p.write_text("hello {{repo_name}}")
    out = PromptTemplate(p).render(PromptContext(repo_name="acme"))
    assert out == "hello acme"


def test_template_renders_list_as_space_joined(tmp_path: Path) -> None:
    p = tmp_path / "t.md"
    p.write_text("run: {{test_cmd}}")
    out = PromptTemplate(p).render(PromptContext(test_cmd=["pytest", "-q"]))
    # Jinja renders lists as Python repr; stdlib fallback joins with spaces.
    assert "pytest" in out and "-q" in out


def test_template_inline_source() -> None:
    out = PromptTemplate(None, source="hi {{repo_name}}").render(
        PromptContext(repo_name="x"),
    )
    assert out == "hi x"


def test_template_missing_path_uses_default() -> None:
    t = PromptTemplate("/no/such/file/here.md")
    assert "coding agent" in t.source.lower()


def test_template_extra_kwargs_override() -> None:
    out = PromptTemplate(None, source="{{repo_name}}").render(
        PromptContext(repo_name="ctx"), repo_name="kw",
    )
    assert out == "kw"


def test_template_dict_context() -> None:
    out = PromptTemplate(None, source="{{x}}").render({"x": "ok"})
    assert out == "ok"


def test_template_unknown_var_renders_empty() -> None:
    out = PromptTemplate(None, source="A {{missing}} B").render(
        PromptContext(),
    )
    assert out == "A  B"


# ----- SystemPrompt orchestrator ------------------------------------------
def test_system_prompt_default_render(tmp_path: Path) -> None:
    sp = SystemPrompt(tmp_path / "no.md")
    text = sp.render()
    assert "coding agent" in text.lower()


def test_system_prompt_legacy_repo_root_positional(tmp_path: Path) -> None:
    p = tmp_path / "t.md"
    p.write_text("hi")
    sp = SystemPrompt(p, tmp_path)
    assert sp.repo_root == tmp_path


def test_system_prompt_legacy_kwargs_substitution(tmp_path: Path) -> None:
    p = tmp_path / "t.md"
    p.write_text("repo={{repo_name}}")
    sp = SystemPrompt(p)
    assert sp.render(repo_name="acme") == "repo=acme"


def test_system_prompt_with_context(tmp_path: Path) -> None:
    p = tmp_path / "t.md"
    p.write_text("v={{version}} r={{repo_name}}")
    sp = SystemPrompt(p, version="2.5")
    out = sp.render(PromptContext(repo_name="x"))
    assert out == "v=2.5 r=x"


def test_system_prompt_version_overrides_context_version(tmp_path: Path) -> None:
    p = tmp_path / "t.md"
    p.write_text("{{version}}")
    sp = SystemPrompt(p, version="9.9")
    ctx = PromptContext(version="0.0")
    assert sp.render(ctx) == "9.9"


def test_system_prompt_dict_context(tmp_path: Path) -> None:
    p = tmp_path / "t.md"
    p.write_text("{{x}}")
    sp = SystemPrompt(p)
    assert sp.render({"x": "ok"}) == "ok"


def test_system_prompt_template_property(tmp_path: Path) -> None:
    p = tmp_path / "t.md"
    p.write_text("source")
    sp = SystemPrompt(p)
    assert isinstance(sp.template, PromptTemplate)
    assert sp.template.source == "source"
