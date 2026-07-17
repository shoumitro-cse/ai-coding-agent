"""config/load.py — `ConfigLoader` (plan section 23).

Three cooperating classes behind a single ``ConfigLoader.load(repo)``
entry point:

* :class:`TomlLoader` — read TOML from disk; missing file → ``{}``
* :class:`EnvOverrides` — apply ``AGENT__SECTION__KEY=value`` env-var
  overrides (double-underscore = nested) and the legacy short forms
  ``AGENT_LLM_*`` / ``AGENT_SAFETY_*``
* :class:`ConfigLoader` — merge defaults < per-repo < env-vars; validate
  via :func:`AgentConfig` dataclass

Back-compat: ``ConfigLoader(repo_root).load()`` (legacy) and
``ConfigLoader().load(repo_root)`` (new) both work.
"""
from __future__ import annotations

import os
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib                              # type: ignore[import-not-found]
else:                                           # pragma: no cover
    try:
        import tomli as tomllib                 # type: ignore[no-redef]
    except ImportError:
        class _T:
            @staticmethod
            def loads(_s: str) -> dict:
                return {}
        tomllib = _T()                          # type: ignore[assignment]

from agent.config.schema import AgentConfig


# ---------------------------------------------------------------------------
# TomlLoader
# ---------------------------------------------------------------------------
class TomlLoader:
    """Load a TOML file; missing / unreadable file returns ``{}``."""

    def load_file(self, path: str | Path) -> dict:
        p = Path(path)
        if not p.is_file():
            return {}
        try:
            return tomllib.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}


# ---------------------------------------------------------------------------
# EnvOverrides
# ---------------------------------------------------------------------------
class EnvOverrides:
    """Apply ``AGENT__SECTION__KEY=value`` env-var overrides.

    Double-underscore separates nesting levels; values are coerced to
    int/float/bool when the existing config slot has that type. The
    legacy short forms ``AGENT_LLM_PROVIDER`` etc. continue to work.
    """

    PREFIX = "AGENT__"

    LEGACY = {
        "AGENT_LLM_PROVIDER":  ("llm", "provider"),
        "AGENT_LLM_MODEL":     ("llm", "model"),
        "AGENT_LLM_API_KEY":   ("llm", "api_key"),
        "AGENT_LLM_BASE_URL":  ("llm", "base_url"),
        "AGENT_SAFETY_MODE":   ("safety", "mode"),
        "PROVIDER":            ("llm", "provider"),
        "MODEL":               ("llm", "model"),
    }

    def __init__(self, env: dict[str, str] | None = None) -> None:
        self._env = env if env is not None else os.environ

    def apply(self, cfg: Any) -> Any:
        # Legacy first so that AGENT__-style overrides win on conflict.
        for key, path in self.LEGACY.items():
            if key in self._env:
                self._set_path(cfg, list(path), self._env[key])
        for key, val in self._env.items():
            if not key.startswith(self.PREFIX):
                continue
            tail = key[len(self.PREFIX):]
            parts = [p.lower() for p in tail.split("__") if p]
            if parts:
                self._set_path(cfg, parts, val)
        return cfg

    @classmethod
    def _set_path(cls, cfg: Any, path: list[str], val: str) -> None:
        cur = cfg
        if is_dataclass(cur):
            # Walk dataclasses; when leaf reached, coerce + setattr.
            for i, key in enumerate(path):
                if not is_dataclass(cur):
                    return
                field_names = {f.name: f for f in fields(cur)}
                if key not in field_names:
                    return
                if i == len(path) - 1:
                    old = getattr(cur, key)
                    setattr(cur, key, cls._coerce(old, val))
                    return
                cur = getattr(cur, key)

    @staticmethod
    def _coerce(old: Any, val: str) -> Any:
        if isinstance(old, bool):
            return val.lower() in {"1", "true", "yes", "on"}
        if isinstance(old, int):
            try:    return int(val)
            except ValueError:
                return old
        if isinstance(old, float):
            try:    return float(val)
            except ValueError:
                return old
        if isinstance(old, list):
            return [v.strip() for v in val.split(",") if v.strip()]
        return val


# ---------------------------------------------------------------------------
# ConfigLoader (orchestrator)
# ---------------------------------------------------------------------------
class ConfigLoader:
    """Merge defaults < per-repo < env-vars; validate; freeze.

    Two construction shapes:

    * ``ConfigLoader(repo_root)`` — legacy, then call ``.load()`` with no args
    * ``ConfigLoader()`` — new, then call ``.load(repo_root)``
    """

    def __init__(
        self,
        repo_root: str | Path | None = None,
        *,
        toml_loader: TomlLoader | None = None,
        env_overrides: EnvOverrides | None = None,
    ) -> None:
        self._root = Path(repo_root) if repo_root is not None else None
        self._toml = toml_loader or TomlLoader()
        self._env = env_overrides or EnvOverrides()

    def load(self, repo_root: str | Path | None = None) -> AgentConfig:
        root = Path(repo_root) if repo_root is not None else self._root or Path(".")
        cfg = AgentConfig()

        # 1. defaults shipped in package
        pkg_defaults = Path(__file__).resolve().parent / "defaults.toml"
        if pkg_defaults.is_file():
            self._merge(cfg, self._toml.load_file(pkg_defaults))

        # 2. user-level (~/.config/agent/config.toml)
        user = Path.home() / ".config" / "agent" / "config.toml"
        self._merge(cfg, self._toml.load_file(user))

        # 3. per-repo (.agent/config.toml) — auto-bootstrap a *commented*
        #    stub if missing so users have a discoverable, editable file
        #    on first run. Stub has no active settings, so merging it is
        #    a no-op (user-level / package defaults still win).
        repo_cfg = root / ".agent" / "config.toml"
        if pkg_defaults.is_file() and not repo_cfg.exists():
            try:
                repo_cfg.parent.mkdir(parents=True, exist_ok=True)
                stub = "# Per-repo agent config. Uncomment values to override defaults.\n#\n"
                for line in pkg_defaults.read_text(encoding="utf-8").splitlines():
                    s = line.lstrip()
                    if not s or s.startswith("#") or s.startswith("["):
                        # Keep blank lines, comments, and table headers active.
                        stub += line + "\n"
                    else:
                        stub += "# " + line + "\n"
                repo_cfg.write_text(stub, encoding="utf-8")
            except OSError:
                pass  # read-only fs etc. — fall back to in-memory defaults
        self._merge(cfg, self._toml.load_file(repo_cfg))

        # 4. env-var overrides
        self._env.apply(cfg)

        # 5. always stamp the resolved repo_root last so callers see it.
        cfg.repo_root = str(root)
        return cfg

    @classmethod
    def _merge(cls, dc: Any, data: dict) -> None:
        if not is_dataclass(dc) or not isinstance(data, dict):
            return
        for f in fields(dc):
            if f.name not in data:
                continue
            cur = getattr(dc, f.name)
            val = data[f.name]
            if is_dataclass(cur) and isinstance(val, dict):
                cls._merge(cur, val)
            else:
                setattr(dc, f.name, val)


__all__ = ["TomlLoader", "EnvOverrides", "ConfigLoader"]
