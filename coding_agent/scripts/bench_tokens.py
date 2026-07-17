"""scripts/bench_tokens.py — count tokens in a file (rough)."""
from __future__ import annotations

import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: bench_tokens.py FILE [FILE...]"); return 64
    total = 0
    for f in argv:
        n = len(Path(f).read_text(errors="replace")) // 4
        print(f"{f}\t~{n} tokens"); total += n
    print(f"TOTAL\t~{total} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
