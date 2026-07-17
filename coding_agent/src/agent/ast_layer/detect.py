"""ast_layer/detect.py — `LangDetector`, `ModulePath` (plan §3.2, §3.6.3)."""
from __future__ import annotations

from pathlib import Path

LANG_BY_EXT: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "tsx",
    ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin",
    ".rb": "ruby", ".php": "php", ".cs": "c_sharp", ".swift": "swift",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp",
    ".sh": "bash", ".bash": "bash",
    ".sql": "sql", ".html": "html", ".css": "css", ".scss": "scss",
    ".md": "markdown", ".mdx": "markdown",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".tf": "hcl",
}

EXTENSIONLESS: dict[str, str] = {
    "Dockerfile": "dockerfile",
    "Makefile":   "make",
}


class LangDetector:
    """Resolve a path (and optional shebang head bytes) to a language id."""

    BY_EXT = LANG_BY_EXT
    EXTENSIONLESS = EXTENSIONLESS

    @classmethod
    def detect(cls, path: Path | str, head_bytes: bytes = b"") -> str | None:
        p = Path(path)
        if p.name in cls.EXTENSIONLESS:
            return cls.EXTENSIONLESS[p.name]
        lang = cls.BY_EXT.get(p.suffix.lower())
        if lang is not None:
            return lang
        return cls._from_shebang(head_bytes)

    @staticmethod
    def _from_shebang(head_bytes: bytes) -> str | None:
        if not head_bytes.startswith(b"#!"):
            return None
        first = head_bytes.split(b"\n", 1)[0].decode("ascii", "ignore")
        if "python" in first:
            return "python"
        if "node" in first:
            return "javascript"
        if "bash" in first or "/sh" in first:
            return "bash"
        return None


class ModulePath:
    """Convert a repo-relative path to its dotted module FQN (§3.6.3)."""

    DEFAULT_ROOTS: tuple[str, ...] = ("src", "lib", "app")

    @classmethod
    def to_module(
        cls, file: str, package_roots: tuple[str, ...] | None = None
    ) -> str:
        roots = package_roots if package_roots is not None else cls.DEFAULT_ROOTS
        parts = list(Path(file).with_suffix("").parts)
        for root in sorted(roots, key=lambda r: -len(r)):
            rp = root.split("/")
            if parts[: len(rp)] == rp:
                parts = parts[len(rp):]
                break
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts)
