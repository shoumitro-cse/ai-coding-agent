"""scripts/reindex.py — rebuild the code index from the CLI."""
from __future__ import annotations

import sys
from pathlib import Path

# Add src/ to path when running directly (no install).
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from agent.config import ConfigLoader  # noqa: E402


def main() -> int:
    cfg = ConfigLoader(Path(".").resolve()).load()
    print(f"Would reindex {cfg.repo_root!r} into {cfg.index.persist_dir!r}")
    print("Indexer is a skeleton — implement agent.index.reindex.Indexer first.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
