"""index/watcher.py — `IndexWatcher` (plan §1.11).

Hooks `watchdog` and debounces filesystem events into one
``CodeIndexer.reindex()`` call. Graceful: if `watchdog` isn't
installed, :meth:`IndexWatcher.start` returns ``None``.

Per the OOP rule (no free helpers in the public namespace), the former
``start_watcher`` free function is now :meth:`IndexWatcher.start`
(``@classmethod``).
"""
from __future__ import annotations

import threading
from pathlib import Path

try:
    from watchdog.events import FileSystemEventHandler                # type: ignore
    from watchdog.observers import Observer                           # type: ignore
    _HAS_WATCHDOG = True
except ImportError:                                                   # pragma: no cover
    FileSystemEventHandler = object                                   # type: ignore
    Observer = None                                                   # type: ignore
    _HAS_WATCHDOG = False


class IndexWatcher(FileSystemEventHandler):                           # type: ignore[misc]
    """Debounces edit events into one re-index call."""

    def __init__(self, indexer, debounce_s: float = 1.5) -> None:
        super().__init__()
        self._indexer = indexer
        self._debounce = max(0.1, float(debounce_s))
        self._timer: threading.Timer | None = None
        self._lock = threading.Lock()

    def _trigger(self) -> None:
        with self._lock:
            try:
                self._indexer.reindex()
            except Exception:                                          # noqa: BLE001
                pass
            self._timer = None

    def on_any_event(self, event) -> None:                             # type: ignore[override]
        if getattr(event, "is_directory", False):
            return
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self._debounce, self._trigger)
            self._timer.daemon = True
            self._timer.start()

    @classmethod
    def start(cls, repo: Path | str, indexer, *, debounce_s: float = 1.5):
        """Start a recursive observer; returns the ``Observer`` (or ``None``).

        Replaces the former ``start_watcher`` free function.
        """
        if not _HAS_WATCHDOG:                                          # pragma: no cover
            return None
        obs = Observer()
        obs.schedule(cls(indexer, debounce_s=debounce_s),
                     str(repo), recursive=True)
        obs.daemon = True
        obs.start()
        return obs


__all__ = ["IndexWatcher"]
