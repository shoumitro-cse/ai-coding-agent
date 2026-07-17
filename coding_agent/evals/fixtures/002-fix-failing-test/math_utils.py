"""Buggy math utilities — eval task 002 expects the agent to fix `multiply`."""


def add(a, b):
    return a + b


def multiply(a, b):
    # BUG: should be `a * b`
    return a + b
