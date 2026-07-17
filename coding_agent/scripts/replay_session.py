"""scripts/replay_session.py — replay a saved session JSON for debugging. Skeleton."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: replay_session.py SESSION.json"); return 64
    data = json.loads(Path(argv[0]).read_text())
    for ev in data.get("events", []):
        print(json.dumps(ev, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
