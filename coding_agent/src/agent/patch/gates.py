"""patch/gates.py — `GateRunner` syntax → lint → type → tests pipeline (plan §4.9)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Iterable

Gate = Callable[[Path, list[str]], tuple[bool, str]]


class GateRunner:
    """Compose pre-flight + test gates around an `EditTransaction`."""

    def __init__(self, repo: Path,
                 gates: Iterable[Gate] | None = None,
                 test_cmd: list[str] | None = None,
                 sandbox=None, timeout_s: int = 180) -> None:
        self.repo     = repo
        self.gates    = tuple(gates) if gates is not None else GateRunner.default_gates()
        self.test_cmd = test_cmd
        self.sandbox  = sandbox
        self.timeout  = timeout_s

    # ----- subprocess helper -----
    @staticmethod
    def _run(cmd: list[str], cwd: str, *, timeout: int | None = None
             ) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, cwd=cwd, capture_output=True,
                              text=True, timeout=timeout)

    # ----- individual gates (statics so callers can compose) -----
    @staticmethod
    def gate_syntax(repo: Path, touched: list[str]) -> tuple[bool, str]:
        for rel in touched:
            p = repo / rel
            if not p.exists():
                continue
            if rel.endswith(".py"):
                try:
                    compile(p.read_text(encoding="utf-8", errors="replace"),
                            str(p), "exec")
                except SyntaxError as e:
                    return False, f"python SyntaxError in {rel}: {e}"
        return True, "ok"

    @staticmethod
    def _ruff_violations(repo: Path, paths: list[str]) -> set[str] | None:
        try:
            r = GateRunner._run(["ruff", "check", "--quiet",
                                 "--output-format=concise", *paths],
                                cwd=str(repo))
        except FileNotFoundError:
            return None
        if r.returncode not in (0, 1):
            return None
        out: set[str] = set()
        for line in (r.stdout or "").splitlines():
            s = line.strip()
            if not s or " " not in s:
                continue
            parts = s.split(" ", 2)
            loc = parts[0].rstrip(":")
            code = parts[1] if len(parts) > 1 else ""
            out.add(f"{loc} {code}")
        return out

    @staticmethod
    def gate_lint(repo: Path, touched: list[str]) -> tuple[bool, str]:
        """Block only on *new* lint violations (compare against backup tree)."""
        py = [t for t in touched if t.endswith(".py")]
        if not py:
            return True, "ok"
        after = GateRunner._ruff_violations(repo, py)
        if after is None:
            return True, "ruff-unavailable"
        before: set[str] = set()
        backup_root = repo / ".agent" / "backups"
        if backup_root.is_dir():
            backup_paths = [str(backup_root / rel) for rel in py
                            if (backup_root / rel).is_file()]
            if backup_paths:
                baseline = GateRunner._ruff_violations(repo, backup_paths)
                if baseline is not None:
                    try:
                        prefix = str(backup_root.relative_to(repo)) + "/"
                    except ValueError:
                        prefix = str(backup_root) + "/"
                    before = {v.replace(prefix, "", 1) for v in baseline}
        new = after - before
        if not new:
            return True, "ok"
        sample = "\n".join(sorted(new)[:20])
        return False, f"ruff (new): {sample[:1500]}"

    @staticmethod
    def gate_typecheck(repo: Path, touched: list[str]) -> tuple[bool, str]:
        py = [t for t in touched if t.endswith(".py")]
        if not py:
            return True, "ok"
        try:
            r = GateRunner._run(["mypy", "--no-color-output",
                                 "--no-error-summary", *py], cwd=str(repo))
        except FileNotFoundError:
            return True, "mypy-unavailable"
        if r.returncode == 0:
            return True, "ok"
        return False, f"mypy: {r.stdout.strip()[:1500]}"

    @classmethod
    def default_gates(cls) -> tuple[Gate, ...]:
        return (cls.gate_syntax, cls.gate_lint, cls.gate_typecheck)

    # ----- runners -----
    def pre_flight(self, touched: list[str]) -> tuple[bool, str]:
        for g in self.gates:
            ok, msg = g(self.repo, touched)
            if not ok:
                return False, f"{g.__name__}: {msg}"
        return True, "ok"

    def tests(self, touched: list[str]) -> tuple[bool, str]:
        if not self.test_cmd:
            return True, "no-tests"
        return GateRunner._run_tests(self.repo, self.test_cmd,
                                     timeout_s=self.timeout, sandbox=self.sandbox)

    @staticmethod
    def _run_tests(repo: Path, cmd: list[str], *,
                   timeout_s: int = 180, sandbox=None) -> tuple[bool, str]:
        if sandbox is not None:
            try:
                r = sandbox.run(cmd, timeout=timeout_s)
            except Exception as e:                              # noqa: BLE001
                return False, f"sandbox-error: {e}"
            rc = getattr(r, "returncode", 1)
            if rc == 0:
                return True, "ok"
            out = (getattr(r, "stdout", "") or "")[-2000:] \
                  + (getattr(r, "stderr", "") or "")[-2000:]
            return False, out or "tests failed"
        try:
            r = GateRunner._run(cmd, cwd=str(repo), timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout_s}s"
        except FileNotFoundError:
            return False, f"test command not found: {cmd[0]}"
        if r.returncode == 0:
            return True, "ok"
        out = (r.stdout or "")[-2000:] + (r.stderr or "")[-2000:]
        return False, out
