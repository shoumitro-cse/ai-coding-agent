"""`python -m agent` entry point.

Per [README §Step 1](../../plan/README.md#stage-a--core-edit-loop-walking-skeleton)
this file's only job is `sys.exit(CLI(sys.argv[1:]).run())`.
"""
from __future__ import annotations

import sys

from agent.cli import CLI


def main(argv: list[str] | None = None) -> int:
    return CLI.main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
