"""Tests for plan section 12 — secret redaction."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from agent.llm.base import Message
from agent.llm.redact import (
    DetectSecretsRedactor,
    NightfallRedactor,
    RedactConfig,
    Redactor,
    RedactorBackend,
    RegexRedactor,
    RedactionHit,
    _DEFAULT_PATTERNS,
)
from agent.llm.redacting_llm import RedactingLLM


# ----- dataclasses ---------------------------------------------------------
def test_redact_config_defaults() -> None:
    c = RedactConfig()
    assert c.enabled is True
    assert "regex" in c.backends
    assert c.placeholder == "<REDACTED:{kind}>"
    assert c.sample_logging is False


def test_redaction_hit_fields() -> None:
    h = RedactionHit(kind="aws", span=(2, 10))
    assert h.kind == "aws" and h.span == (2, 10) and h.sample is None


# ----- RegexRedactor -------------------------------------------------------
def test_regex_redactor_detects_known_kinds() -> None:
    r = RegexRedactor()
    text = (
        "openai: sk-abcdefghijklmnopqrstuv12 "
        "aws: AKIAABCDEFGHIJKLMNOP "
        "github: ghp_abcdefghijklmnopqrstuvwxyz0123 "
    )
    hits = r.scan(text)
    kinds = {h.kind for h in hits}
    assert {"openai_key", "aws_access_key", "github_pat"} <= kinds


def test_regex_redactor_anthropic_takes_priority() -> None:
    r = RegexRedactor()
    hits = r.scan("token=sk-ant-abcdefghijklmnopqrstuv")
    assert any(h.kind == "anthropic_key" for h in hits)
    assert not any(h.kind == "openai_key" for h in hits)


def test_regex_redactor_pem_block() -> None:
    pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEpAIBAAKCAQEA...payload...\n"
        "-----END RSA PRIVATE KEY-----"
    )
    hits = RegexRedactor().scan(pem)
    assert hits and hits[0].kind == "private_key"


def test_regex_redactor_empty_text() -> None:
    assert RegexRedactor().scan("") == []


def test_regex_redactor_custom_rules() -> None:
    import re as _re
    rules = [("custom", _re.compile(r"XX[0-9]{4}"))]
    hits = RegexRedactor(rules=rules).scan("see XX1234 here")
    assert len(hits) == 1 and hits[0].kind == "custom"


# ----- DetectSecretsRedactor ----------------------------------------------
def test_detect_secrets_no_op_when_missing() -> None:
    b = DetectSecretsRedactor()
    # Force the missing-import branch even if package is installed.
    b._collection_cls = None
    assert b.scan("sk-abcdefghijklmnopqrstuv12") == []


# ----- NightfallRedactor --------------------------------------------------
def test_nightfall_disabled_without_key() -> None:
    assert NightfallRedactor().scan("sk-abcdefghijklmnopqrstuv12") == []


def test_nightfall_returns_empty_with_key_no_network() -> None:
    # We never make a real call; default impl returns [] regardless.
    assert NightfallRedactor(api_key="fake").scan("hello") == []


# ----- Redactor facade ----------------------------------------------------
def test_redactor_default_uses_regex_backend() -> None:
    r = Redactor()
    assert any(isinstance(b, RegexRedactor) for b in r.backends)
    # legacy attribute preserved
    assert r._patterns and len(r._patterns) == len(_DEFAULT_PATTERNS)


def test_redactor_legacy_patterns_arg() -> None:
    import re as _re
    r = Redactor([_re.compile(r"XYZ")])
    assert "<REDACTED:pattern_0>" in r.scrub("hello XYZ world")


def test_redactor_swap_keeps_surrounding_text() -> None:
    r = Redactor()
    out = r.scrub("prefix sk-abcdefghijklmnopqrstuv12 suffix")
    assert out.startswith("prefix ") and out.endswith(" suffix")
    assert "sk-abcdefghijklmnopqrstuv12" not in out
    assert "<REDACTED:openai_key>" in out


def test_redactor_idempotent() -> None:
    r = Redactor()
    once = r.scrub("AKIAABCDEFGHIJKLMNOP")
    assert r.scrub(once) == once


def test_redactor_disabled_pass_through() -> None:
    r = Redactor(cfg=RedactConfig(enabled=False))
    src = "sk-abcdefghijklmnopqrstuv12"
    assert r.scrub(src) == src


def test_redactor_handles_overlapping_replacements_right_to_left() -> None:
    r = Redactor()
    text = "AKIAABCDEFGHIJKLMNOP and AKIAZZZZZZZZZZZZZZZZ"
    out = r.scrub(text)
    assert out.count("<REDACTED:aws_access_key>") == 2
    assert "AKIA" not in out


def test_redactor_legacy_redact_alias() -> None:
    r = Redactor()
    assert r.redact("ghp_abcdefghijklmnopqrstuvwxyz0123") \
        == "<REDACTED:github_pat>"


def test_redactor_empty_input() -> None:
    assert Redactor().scrub("") == ""


def test_redactor_no_hits_returns_input_unchanged() -> None:
    assert Redactor().scrub("plain harmless text") == "plain harmless text"


def test_redactor_custom_placeholder() -> None:
    r = Redactor(cfg=RedactConfig(placeholder="<<{kind}>>"))
    out = r.scrub("AKIAABCDEFGHIJKLMNOP")
    assert out == "<<aws_access_key>>"


# ----- scrub_messages -----------------------------------------------------
def test_scrub_messages_dicts() -> None:
    r = Redactor()
    msgs = [
        {"role": "system", "content": "be safe"},
        {"role": "user", "content": "key=AKIAABCDEFGHIJKLMNOP"},
        {"role": "tool", "content": None},
    ]
    out = r.scrub_messages(msgs)
    assert out[0]["content"] == "be safe"
    assert "<REDACTED:aws_access_key>" in out[1]["content"]
    assert out[2]["content"] is None
    # input not mutated
    assert msgs[1]["content"] == "key=AKIAABCDEFGHIJKLMNOP"


def test_scrub_messages_dataclass_messages() -> None:
    r = Redactor()
    msgs = [Message(role="user", content="AKIAABCDEFGHIJKLMNOP")]
    out = r.scrub_messages(msgs)
    assert isinstance(out[0], Message)
    assert "<REDACTED:aws_access_key>" in out[0].content
    # original untouched
    assert msgs[0].content == "AKIAABCDEFGHIJKLMNOP"


# ----- RedactingLLM decorator (still works with new Redactor) -------------
class _RecordingLLM:
    def __init__(self) -> None:
        self.seen: list = []

    def chat(self, messages, *, tools=None, temperature=0.2,
             max_tokens=1024):
        from agent.llm.base import LLMResponse
        self.seen = list(messages)
        return LLMResponse(content="ok")


def test_redacting_llm_scrubs_outbound() -> None:
    inner = _RecordingLLM()
    rl = RedactingLLM(inner, Redactor())
    rl.chat([Message(role="user",
                     content="key=ghp_abcdefghijklmnopqrstuvwxyz0123")])
    assert "ghp_" not in inner.seen[0].content
    assert "<REDACTED:github_pat>" in inner.seen[0].content


# ----- RedactorBackend abstract -------------------------------------------
def test_redactor_backend_is_abstract() -> None:
    with pytest.raises(TypeError):
        RedactorBackend()  # type: ignore[abstract]
