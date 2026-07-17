"""index/compat.py — `CompatibilityChecker` (plan §1.10.1).

The single most-common silent failure: the index was built with the
default `LocalEmbedder` (384 dim) but §2 RAG got rewired to a 768-dim
model without a rebuild. Dense queries then return **garbage** — the
cosine math still works, the results just have no relationship to the
query. Fail closed at startup.

Per the OOP rule (no free helpers in the public namespace), the
former ``assert_index_compatible`` free function is now
:meth:`CompatibilityChecker.assert_compatible` (``@staticmethod``).
"""
from __future__ import annotations


class IndexCompatibilityError(RuntimeError):
    """Raised when the on-disk index disagrees with current code."""


class CompatibilityChecker:
    """Inspect a :class:`VectorStore`'s metadata and refuse to serve
    queries against a stale index."""

    @staticmethod
    def assert_compatible(
        store, *,
        expected_model: str,
        expected_dim: int,
        expected_version: int,
    ) -> None:
        meta = getattr(store, "meta", None)
        if meta is None:
            stats = getattr(store, "stats", None)
            meta = stats() if callable(stats) else {}
        meta = dict(meta or {})

        if not meta:
            # Empty / fresh store — nothing to validate yet.
            return

        if "embed_model" in meta and meta["embed_model"] != expected_model:
            raise IndexCompatibilityError(
                f"index was built with embed_model={meta.get('embed_model')!r}, "
                f"current code expects {expected_model!r} — rebuild required")
        if "embed_dim" in meta and meta["embed_dim"] != expected_dim:
            raise IndexCompatibilityError(
                f"index dim {meta.get('embed_dim')} != expected {expected_dim} — "
                "rebuild required")
        if "index_version" in meta and meta["index_version"] != expected_version:
            raise IndexCompatibilityError(
                f"index_version {meta.get('index_version')} != current "
                f"{expected_version} — rebuild required")


__all__ = ["IndexCompatibilityError", "CompatibilityChecker"]
