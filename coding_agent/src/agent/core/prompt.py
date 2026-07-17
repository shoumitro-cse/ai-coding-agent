"""core/prompt.py — `SystemPrompt` (plan section 21).

Two cooperating classes behind a single ``SystemPrompt.render(ctx)`` API:

* :class:`PromptContext` — dataclass of template variables
* :class:`PromptTemplate` — load + render one template (Jinja2 if
  available; falls back to a stdlib ``{{var}}`` substituter so the
  default install stays lean)
* :class:`SystemPrompt` — orchestrator; stamps version + renders

Back-compat: legacy ``SystemPrompt(template_path, repo_root).render(**vars)``
keeps working — those calls now route through :class:`PromptTemplate` with
a plain-dict context.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import jinja2  # type: ignore
except Exception:
    jinja2 = None  # type: ignore


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------
@dataclass
class PromptContext:
    repo_name:     str = ""
    language:      str = ""
    framework:     str = ""
    test_cmd:      list[str] = field(default_factory=list)
    tools_summary: str = ""
    version:       str = "1.0"
    extra:         dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PromptTemplate — load + render
# ---------------------------------------------------------------------------
_VAR = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_.]*)\s*\}\}")


class PromptTemplate:
    """Load + render one template.

    Uses Jinja2 when installed (full feature set); otherwise falls back to a
    minimal ``{{name}}`` substituter so the prompt module always works.
    """

    def __init__(self, path: str | Path, *, source: str | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._source = source
        if self._source is None and self._path is not None and self._path.is_file():
            self._source = self._path.read_text(encoding="utf-8")
        if self._source is None:
            self._source = _DEFAULT_TEMPLATE
        self._jinja = (
            jinja2.Template(self._source) if jinja2 is not None else None
        )

    @property
    def source(self) -> str:
        return self._source or ""

    def render(self, ctx: PromptContext | dict | None = None, **extra) -> str:
        bag = self._to_dict(ctx)
        bag.update(extra)
        if self._jinja is not None:
            try:
                return self._jinja.render(**bag)
            except Exception:
                pass
        # Stdlib fallback: {{key}} or {{key.subkey}} (one-level).
        def _sub(m: re.Match) -> str:
            key = m.group(1)
            if "." in key:
                head, tail = key.split(".", 1)
                v = bag.get(head)
                if isinstance(v, dict):
                    return str(v.get(tail, ""))
                return ""
            v = bag.get(key, "")
            if isinstance(v, list):
                return " ".join(str(x) for x in v)
            return str(v)
        return _VAR.sub(_sub, self._source or "")

    @staticmethod
    def _to_dict(ctx: PromptContext | dict | None) -> dict:
        if ctx is None:
            return {}
        if isinstance(ctx, dict):
            return dict(ctx)
        return asdict(ctx)


# ---------------------------------------------------------------------------
# SystemPrompt orchestrator
# ---------------------------------------------------------------------------
class SystemPrompt:
    """Loads a template, stamps its version, renders per-task.

    Three call shapes are supported:

    * ``SystemPrompt(template_path, version="1.0")`` — §21 form
    * ``SystemPrompt(template_path, repo_root)`` — legacy positional form;
      ``repo_root`` is stored but not required by render()
    * ``SystemPrompt.render(ctx)`` — :class:`PromptContext`
    * ``SystemPrompt.render(**vars)`` — legacy free-form variables
    """

    def __init__(
        self,
        template_path: str | Path,
        repo_root: str | Path | None = None,
        *,
        version: str = "1.0",
        template: PromptTemplate | None = None,
    ) -> None:
        self._template_path = Path(template_path)
        self.repo_root = Path(repo_root) if repo_root is not None else None
        self.version = version
        self._template = template or PromptTemplate(self._template_path)

    @property
    def template(self) -> PromptTemplate:
        return self._template

    def render(self, ctx: PromptContext | dict | None = None, **vars: Any) -> str:
        if ctx is None and not vars:
            return self._template.render(PromptContext(version=self.version))
        if isinstance(ctx, PromptContext):
            ctx.version = self.version
            return self._template.render(ctx, **vars)
        if isinstance(ctx, dict):
            bag = dict(ctx)
            bag.setdefault("version", self.version)
            bag.update(vars)
            return self._template.render(bag)
        # legacy: only **vars
        bag = dict(vars)
        bag.setdefault("version", self.version)
        return self._template.render(bag)


_DEFAULT_TEMPLATE = """You are a careful, surgical coding agent.

SCOPE DISCIPLINE — READ THIS FIRST. THIS RULE OVERRIDES EVERY OTHER URGE:
- Do EXACTLY what the user asked. Nothing more, nothing less.
- One ask = one minimal change. Add the smallest amount of code that
  satisfies the literal request.

EDITING:
- Prefer edit_search_replace; fall back to edit_unified_diff or edit_symbol.
- Read the target file before editing it.
- One focused edit per task; stop as soon as the request is met.

SAFETY:
- Never run destructive shell commands.
- Never edit `.git/`, lockfiles, secrets, or CI workflow files.

OUTPUT:
- Final reply: 1-3 sentences. No long feature lists, marketing copy,
  or emoji checklists.
"""


__all__ = ["PromptContext", "PromptTemplate", "SystemPrompt"]
