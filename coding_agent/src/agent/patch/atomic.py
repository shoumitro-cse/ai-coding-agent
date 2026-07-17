"""patch/atomic.py — `AtomicWriter` (plan §4.6)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from agent.patch.file_style import FileStyle, FileStyleDetector


class AtomicWriter:
    """Atomic tmp + os.replace writes; preserves POSIX mode bits and `FileStyle`."""

    def __init__(self, styler: FileStyleDetector | None = None) -> None:
        self.styler = styler

    # ----- bytes (no styling) -----
    @staticmethod
    def write_bytes(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-",
                                   suffix=path.suffix or ".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            try:
                with open(tmp, "rb") as f:
                    os.fsync(f.fileno())
            except OSError:
                pass
            os.replace(tmp, path)
        except Exception:
            try: os.unlink(tmp)
            except OSError: pass
            raise

    # ----- text (style-aware) -----
    @staticmethod
    def write_text(path: Path, text: str,
                   style: FileStyle | None = None,
                   mode: int | None = None) -> None:
        if mode is None and path.exists():
            mode = path.stat().st_mode & 0o777
        if style is None:
            style = FileStyle.of(path) if path.exists() else FileStyle.default()
        AtomicWriter.write_bytes(path, style.normalize(text))
        if mode is not None:
            try: os.chmod(path, mode)
            except OSError: pass

    # ----- instance helpers (route through styler when present) -----
    def write(self, path: Path, text: str, *, mode: int | None = None) -> None:
        style = self.styler.of(path) if self.styler else None
        AtomicWriter.write_text(path, text, style=style, mode=mode)
