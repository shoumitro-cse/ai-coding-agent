"""scripts/scan_secrets.py — scan a workspace for secret-like strings."""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    kind: str


_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("openai_key", re.compile(r"sk-(?!ant-)[A-Za-z0-9]{20,}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("xai_key", re.compile(r"xai-[0-9A-Za-z_-]{20,}")),
    ("github_pat", re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}")),
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]

_EXCLUDED_DIRS = {
    ".agent",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "node_modules",
    "venv",
    ".venv",
}

_EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".npz",
    ".sqlite",
    ".sqlite-wal",
    ".sqlite-shm",
    ".db",
    ".scip",
}

_ALLOWED_EXACT_VALUES = {
    "sk-ant-abcdefghijklmnopqrstuv",
    "sk-abcdefghijklmnopqrstuv12",
    "AKIAABCDEFGHIJKLMNOP",
    "AKIAZZZZZZZZZZZZZZZZ",
    "ghp_abcdefghijklmnopqrstuvwxyz0123",
    "-----BEGIN RSA PRIVATE KEY-----",
}


def _is_excluded(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(part in _EXCLUDED_DIRS or part.startswith(".pytest-of-") for part in rel.parts[:-1]):
        return True
    return path.suffix in _EXCLUDED_SUFFIXES


def scan_file(path: Path) -> list[Finding]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    findings: list[Finding] = []
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            if match.group(0) in _ALLOWED_EXACT_VALUES:
                continue
            line = text.count("\n", 0, match.start()) + 1
            findings.append(Finding(str(path), line, kind))
    return findings


def scan_repo(root: Path) -> list[Finding]:
    root = root.resolve()
    findings: list[Finding] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if _is_excluded(path, root):
            continue
        findings.extend(scan_file(path))
    findings.sort(key=lambda item: (item.path, item.line, item.kind))
    return findings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".", help="workspace root to scan")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    findings = scan_repo(Path(args.root))

    if args.json:
        print(json.dumps([asdict(finding) for finding in findings], indent=2))
    else:
        if findings:
            for finding in findings:
                print(f"{finding.path}:{finding.line}:{finding.kind}")
        else:
            print("No secret-like strings found.")

    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())