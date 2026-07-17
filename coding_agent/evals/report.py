"""evals/report.py — `Report`. Aggregate eval-run output to JSON and a
human-readable Markdown table.
"""
from __future__ import annotations

import json
from pathlib import Path


class Report:
    def __init__(self, out_dir: Path) -> None:
        self._dir = Path(out_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def write(self, name: str, data: dict) -> Path:
        p = self._dir / f"{name}.json"
        p.write_text(json.dumps(data, indent=2, default=str))
        md = self._dir / f"{name}.md"
        md.write_text(self._markdown(name, data))
        return p

    # ---------- internals ----------
    def _markdown(self, name: str, data: dict) -> str:
        lines = [
            f"# Eval report: `{name}`",
            "",
            f"- tasks:     **{data.get('n', 0)}**",
            f"- passed:    **{data.get('passed', 0)}**",
            f"- pass_rate: **{data.get('pass_rate', 0.0):.2%}**",
            f"- avg_score: **{data.get('avg_score', 0.0):.2%}**",
            "",
            "| id | score | halted | steps | elapsed_s | error |",
            "|----|------:|--------|------:|----------:|-------|",
        ]
        for o in data.get("outcomes", []):
            err_text = o.get("error") or ""
            err = err_text.splitlines()[0][:60] if err_text else ""
            lines.append(
                f"| {o['id']} | {o['score']:.2f} | {o['halted']} | {o['steps']} | "
                f"{o['elapsed_s']:.2f} | {err} |"
            )
        return "\n".join(lines) + "\n"
