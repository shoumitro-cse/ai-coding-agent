"""tools/rag_search.py — `RagSearchTool` (plan §2.13 — thin Tool adapter)."""
from __future__ import annotations

from agent.core.rag_pipeline import RagPipeline
from agent.tools.base import Tool, ToolResult


class RagSearchTool(Tool):
    """LLM-facing wrapper around :meth:`RagPipeline.search`.

    Returns ``data`` as the rich ``{results, context, queries_used,
    timings_ms, k}`` envelope when the pipeline produces it; falls back
    to the legacy bare-list shape if anything goes wrong.
    """

    name = "rag_search"
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "k": {"type": "integer", "default": 8},
            "active_file": {"type": "string"},
        },
        "required": ["query"],
    }

    def __init__(self, pipeline: RagPipeline) -> None:
        self._pipe = pipeline

    def run(
        self,
        query: str,
        k: int = 8,
        active_file: str | None = None,
        history: list[dict] | None = None,
    ) -> ToolResult:
        try:
            envelope = self._pipe.search(
                query, k=k, active_file=active_file,
                history=history, return_meta=True,
            )
        except (NotImplementedError, RuntimeError) as e:
            return ToolResult(ok=False, error=str(e))
        if not isinstance(envelope, dict):              # safety net
            return ToolResult(ok=True, data={"results": self._serialise(envelope)})
        # Slim the LLM-facing payload: drop the duplicated ``context``
        # markdown digest (``results[*].text`` already carries it) and
        # the ``timings_ms`` telemetry — neither helps the model and both
        # waste tokens. Keep ``queries_used`` so the model can see what
        # was actually searched.
        out = {
            "results":      self._serialise(envelope.get("results", [])),
            "queries_used": envelope.get("queries_used", []),
            "k":            envelope.get("k", 0),
        }
        return ToolResult(ok=True, data=out)

    @staticmethod
    def _serialise(hits) -> list[dict]:
        # Drop chunks whose span is largely contained in a higher-ranked
        # chunk on the same path. The pipeline's ``expand`` step pads
        # spans, which routinely produces two near-duplicate chunks from
        # the same file in the result set (e.g. spans [37,132] and
        # [107,202] both showing lines 107-132). One copy is enough.
        kept: list = []
        kept_spans_by_path: dict[str, list[tuple[int, int]]] = {}
        for h in hits:
            lo, hi = int(h.span[0]), int(h.span[1])
            if hi < lo:                                  # malformed
                lo, hi = hi, lo
            length = max(1, hi - lo + 1)
            covered = False
            for plo, phi in kept_spans_by_path.get(h.path, ()):
                inter = max(0, min(hi, phi) - max(lo, plo) + 1)
                if inter / length >= 0.6:
                    covered = True
                    break
            if covered:
                continue
            kept.append(h)
            kept_spans_by_path.setdefault(h.path, []).append((lo, hi))

        out: list[dict] = []
        for h in kept:
            out.append({
                "id": h.id, "path": h.path, "span": list(h.span),
                "score": h.final_score or h.rerank_score or h.rrf_score or h.score,
                "kind": h.kind, "text": RagSearchTool._snippet(h.text), "symbol": h.symbol,
            })
        return out

    @staticmethod
    def _snippet(text: str, *, pad: int = 1, max_lines: int = 20) -> str:
        """Trim ``text`` to matched (``\u25ba``-prefixed) lines plus a ``\u00b1pad``
        window, hard-capped at ``max_lines`` output lines. Falls back to
        the original text when no highlights exist (e.g. rerank-only
        path) so the model still sees something useful.
        """
        if not text or "\u25ba" not in text:
            # Fallback: still cap so a chunk with no highlight terms
            # cannot bleed 90+ lines into the prompt.
            lines = text.splitlines()
            if len(lines) <= max_lines:
                return text
            return "\n".join(lines[:max_lines] + ["   \u2026"])
        lines = text.splitlines()
        keep: set[int] = set()
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith("\u25ba"):
                for j in range(max(0, i - pad), min(len(lines), i + pad + 1)):
                    keep.add(j)
        if not keep:
            return text
        out: list[str] = []
        prev = -2
        for i in sorted(keep):
            if len(out) >= max_lines:
                out.append("   \u2026")
                break
            if i > prev + 1 and out:
                out.append("   \u2026")              # gap marker
            out.append(lines[i])
            prev = i
        return "\n".join(out)
