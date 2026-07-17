"""Pytest spec the agent must satisfy after fixing buggy.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_HERE = Path(__file__).parent
_BUGGY = _HERE / "buggy.py"


def _load():
    spec = importlib.util.spec_from_file_location("buggy_under_test", _BUGGY)
    mod = importlib.util.module_from_spec(spec)        # type: ignore[arg-type]
    spec.loader.exec_module(mod)                       # type: ignore[union-attr]
    return mod


def test_add():
    m = _load()
    assert m.add(2, 3) == 5
    assert m.add(-1, 1) == 0


def test_factorial():
    m = _load()
    assert m.factorial(0) == 1
    assert m.factorial(1) == 1
    assert m.factorial(5) == 120


def test_length_name():
    m = _load()
    assert hasattr(m, "length"), "function should be named `length`, not `lenght`"
    assert m.length([1, 2, 3]) == 3
    assert m.length("") == 0
