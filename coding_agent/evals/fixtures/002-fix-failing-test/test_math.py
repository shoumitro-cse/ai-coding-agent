"""Pytest tests — eval task 002 expects these to pass after the agent fixes math_utils.multiply."""
from math_utils import add, multiply


def test_add():
    assert add(2, 3) == 5


def test_multiply():
    assert multiply(3, 4) == 12
    assert multiply(0, 99) == 0
    assert multiply(-2, 5) == -10
