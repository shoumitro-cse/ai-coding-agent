"""llm/redact.py — secret redaction (plan section 12).

Four cooperating classes behind a single ``Redactor`` facade:

* :class:`RedactConfig`, :class:`RedactionHit` — dataclasses
* :class:`RedactorBackend` (ABC) + :class:`RegexRedactor`,
  :class:`DetectSecretsRedactor`, :class:`NightfallRedactor`
* :class:`Redactor` — composes backends, swaps each hit with a stable
  placeholder, exposes :meth:`scrub` and :meth:`scrub_messages`

Back-compat is preserved: legacy ``Redactor()`` (no args), ``.redact(text)``,
the module-level ``_DEFAULT_PATTERNS`` list and the instance ``_patterns``
attribute are all kept so :mod:`agent.index.redactor` and
:class:`agent.llm.redacting_llm.RedactingLLM` keep working unchanged.
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, is_dataclass, replace as dc_replace
from typing import Iterable

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Default rule pack (free / offline). Tuned for low false-positives.
# ---------------------------------------------------------------------------
_RULES: list[tuple[str, "re.Pattern[str]"]] = [
    ("anthropic_key",   re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("openai_key",      re.compile(r"sk-(?!ant-)[A-Za-z0-9]{20,}")),
    ("aws_access_key",  re.compile(r"AKIA[0-9A-Z]{16}")),
    ("github_pat",      re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("slack_token",     re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("private_key",     re.compile(
        r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"
        r"[\s\S]+?-----END[^-]+-----")),
    ("generic_secret",  re.compile(
        r"(?i)(?:api[_-]?key|secret|token|password)\s*[:=]\s*"
        r"['\"]([A-Za-z0-9_\-./+=]{16,})['\"]")),
]

# Legacy compatibility: a flat list[Pattern] consumed by index/redactor.py.
_DEFAULT_PATTERNS: list["re.Pattern[str]"] = [p for _, p in _RULES]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class RedactConfig:
    enabled:        bool = True
    backends:       list[str] = field(
        default_factory=lambda: ["regex", "detect_secrets"])
    placeholder:    str = "<REDACTED:{kind}>"
    sample_logging: bool = False  # never log raw matches by default


@dataclass
class RedactionHit:
    kind:   str
    span:   tuple[int, int]
    sample: str | None = None


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class RedactorBackend(ABC):
    """Locates secrets in a string. Stateless, idempotent."""

    @abstractmethod
    def scan(self, text: str) -> list[RedactionHit]: ...


class RegexRedactor(RedactorBackend):
    """Free / offline static rule pack."""

    def __init__(self, rules: list[tuple[str, "re.Pattern[str]"]] | None = None
                 ) -> None:
        self._rules = list(rules) if rules is not None else list(_RULES)

    def scan(self, text: str) -> list[RedactionHit]:
        if not text:
            return []
        hits: list[RedactionHit] = []
        for kind, pat in self._rules:
            for m in pat.finditer(text):
                hits.append(RedactionHit(kind=kind, span=m.span()))
        return hits


class DetectSecretsRedactor(RedactorBackend):
    """Wrapper around Yelp ``detect-secrets`` (MIT, free, offline).

    Falls back to a no-op when the optional dependency is missing so the
    default install stays lean.
    """

    def __init__(self) -> None:
        try:
            from detect_secrets import SecretsCollection  # type: ignore
            from detect_secrets.settings import default_settings  # type: ignore
        except Exception:
            self._collection_cls = None
            self._default_settings = None
            return
        self._collection_cls = SecretsCollection
        self._default_settings = default_settings

    def scan(self, text: str) -> list[RedactionHit]:
        if not text or self._collection_cls is None:
            return []
        try:
            with tempfile.NamedTemporaryFile(
                    "w", suffix=".txt", delete=False) as fh:
                fh.write(text)
                tmp = fh.name
            try:
                coll = self._collection_cls()
                with self._default_settings():
                    coll.scan_file(tmp)
                hits: list[RedactionHit] = []
                for _file, secrets in getattr(coll, "data", {}).items():
                    for s in secrets:
                        kind = str(getattr(s, "type", "secret"))
                        hits.append(RedactionHit(
                            kind=kind.lower().replace(" ", "_"),
                            span=(0, 0),  # line-level only
                        ))
                return hits
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        except Exception:
            return []


class NightfallRedactor(RedactorBackend):
    """Opt-in paid managed-DLP backend stub.

    Requires explicit configuration (API key) before it does any work; the
    open-source default never makes a network call.
    """

    def __init__(self, api_key: str | None = None,
                 detection_rules: list | None = None) -> None:
        self._api_key = api_key
        self._rules = detection_rules or []

    def scan(self, text: str) -> list[RedactionHit]:
        if not self._api_key or not text:
            return []
        return []  # real impl would POST to Nightfall


# ---------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------
class Redactor:
    """Compose backends and swap each hit with a stable placeholder.

    Constructor accepts both the new keyword form (``cfg``, ``backends``)
    and the legacy positional ``patterns`` argument used by older call
    sites.
    """

    def __init__(
        self,
        patterns: list["re.Pattern[str]"] | None = None,
        *,
        cfg: RedactConfig | None = None,
        backends: list[RedactorBackend] | None = None,
    ) -> None:
        self.cfg = cfg or RedactConfig()
        if backends is not None:
            self.backends: list[RedactorBackend] = list(backends)
        elif patterns is not None:
            rules = [(f"pattern_{i}", p) for i, p in enumerate(patterns)]
            self.backends = [RegexRedactor(rules=rules)]
        else:
            self.backends = [RegexRedactor()]
        # Legacy attribute consumed by agent.index.redactor._hits().
        self._patterns: list["re.Pattern[str]"] = []
        for b in self.backends:
            if isinstance(b, RegexRedactor):
                self._patterns.extend(p for _, p in b._rules)

    # -- core ---------------------------------------------------------------
    def scan(self, text: str) -> list[RedactionHit]:
        hits: list[RedactionHit] = []
        for b in self.backends:
            hits.extend(b.scan(text))
        return hits

    def scrub(self, text: str) -> str:
        if not self.cfg.enabled or not text:
            return text
        hits = self.scan(text)
        if not hits:
            return text
        # Replace right-to-left so earlier spans stay valid; skip zero-spans
        # (line-level backends like detect-secrets) which only flag.
        positional = sorted(
            (h for h in hits if h.span[1] > h.span[0]),
            key=lambda h: h.span[0], reverse=True,
        )
        out = text
        for h in positional:
            placeholder = self.cfg.placeholder.format(kind=h.kind)
            s, e = h.span
            out = out[:s] + placeholder + out[e:]
        if hits and self.cfg.sample_logging:
            log.warning("redacted: %s", [h.kind for h in hits])
        elif hits:
            log.warning("redacted %d secret(s)", len(hits))
        return out

    def scrub_messages(self, messages: Iterable) -> list:
        """Scrub a list of dicts (OpenAI-style) or :class:`Message` objects.

        Returns a new list of objects of the same shape; never mutates
        the input.
        """
        out: list = []
        for m in messages:
            if isinstance(m, dict):
                content = m.get("content")
                if isinstance(content, str):
                    out.append({**m, "content": self.scrub(content)})
                else:
                    out.append(dict(m))
            elif is_dataclass(m) and hasattr(m, "content"):
                content = getattr(m, "content")
                if isinstance(content, str):
                    out.append(dc_replace(m, content=self.scrub(content)))
                else:
                    out.append(m)
            else:
                out.append(m)
        return out

    # -- legacy alias -------------------------------------------------------
    def redact(self, text: str) -> str:
        """Back-compat alias used by :class:`RedactingLLM`."""
        return self.scrub(text)


__all__ = [
    "RedactConfig", "RedactionHit",
    "RedactorBackend", "RegexRedactor",
    "DetectSecretsRedactor", "NightfallRedactor",
    "Redactor",
]
