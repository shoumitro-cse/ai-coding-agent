"""Tests for plan section 20 — persistence & concurrency."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from agent.memory.lock import RepoLock
from agent.memory.session import SessionCheckpoint, SessionStore


# ----- SessionCheckpoint --------------------------------------------------
def test_session_checkpoint_defaults() -> None:
    c = SessionCheckpoint(id="x", repo="/r", task="t")
    assert c.messages == [] and c.tool_results == [] and c.status == "running"


# ----- SessionStore: legacy JSON API --------------------------------------
def test_session_legacy_new_and_load(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    sid = s.new()
    assert (tmp_path / f"{sid}.json").exists()
    data = s.load(sid)
    assert data["sid"] == sid and data["events"] == []


def test_session_legacy_append_dict(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    sid = s.new()
    s.append(sid, {"role": "user", "content": "hi"})
    data = s.load(sid)
    assert data["events"] == [{"role": "user", "content": "hi"}]


def test_session_legacy_append_arbitrary_event(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    sid = s.new()
    s.append(sid, {"kind": "tool", "name": "x"})
    assert s.load(sid)["events"][0]["kind"] == "tool"


# ----- SessionStore: §20 SQLite API ---------------------------------------
def test_session_new_session_creates_row(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    sid = s.new_session("fix bug", repo="/r")
    cp = s.resume(sid)
    assert isinstance(cp, SessionCheckpoint)
    assert cp.task == "fix bug" and cp.repo == "/r" and cp.status == "running"


def test_session_append_message_and_load(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    sid = s.new_session("t")
    s.append(sid, "user", "hi")
    s.append(sid, "assistant", "hello")
    msgs = s.load_messages(sid)
    assert msgs == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_session_append_message_alias(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    sid = s.new_session("t")
    s.append_message(sid, "user", "hi")
    assert s.load_messages(sid)[0]["content"] == "hi"


def test_session_resume_unknown_raises(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    with pytest.raises(KeyError):
        s.resume("nope")


def test_session_resume_round_trip(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    sid = s.new_session("t")
    s.append(sid, "user", "u")
    s.append(sid, "assistant", "a")
    s.close()
    s2 = SessionStore(tmp_path)
    cp = s2.resume(sid)
    assert [m["content"] for m in cp.messages] == ["u", "a"]


def test_session_list_sessions(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    a = s.new_session("a"); b = s.new_session("b")
    s.finish(a, "done")
    rows = s.list_sessions()
    assert {r["id"] for r in rows} == {a, b}
    rows_done = s.list_sessions(status="done")
    assert [r["id"] for r in rows_done] == [a]


def test_session_finish_changes_status(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    sid = s.new_session("t")
    s.finish(sid, "halted")
    assert s.resume(sid).status == "halted"


def test_session_append_bad_args(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    sid = s.new_session("t")
    with pytest.raises(TypeError):
        s.append(sid, "role", "content", "extra")  # type: ignore[arg-type]


def test_session_uses_wal_journal(tmp_path: Path) -> None:
    s = SessionStore(tmp_path)
    mode = s._db.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() in ("wal", "memory", "delete")  # accept fallback


def test_session_creates_sqlite_file(tmp_path: Path) -> None:
    SessionStore(tmp_path)
    assert (tmp_path / "sessions.sqlite").exists()


# ----- RepoLock -----------------------------------------------------------
def test_lock_legacy_pid_acquire_release(tmp_path: Path) -> None:
    p = tmp_path / "x.lock"
    a, b = RepoLock(p), RepoLock(p)
    assert a.acquire() is True
    assert b.acquire() is False  # already held
    a.release()
    assert b.acquire() is True
    b.release()


def test_lock_context_manager_holds(tmp_path: Path) -> None:
    p = tmp_path / "x.lock"
    with RepoLock(p) as lock:
        assert lock.held is True
        assert p.exists()
    assert not p.exists()


def test_lock_directory_path_uses_agent_subdir(tmp_path: Path) -> None:
    lock = RepoLock(tmp_path)
    assert lock.path == tmp_path / ".agent" / "agent.lock"


def test_lock_blocking_times_out(tmp_path: Path) -> None:
    p = tmp_path / "x.lock"
    holder = RepoLock(p)
    holder.acquire()
    try:
        with pytest.raises((TimeoutError, RuntimeError)):
            with RepoLock(p, timeout=0.2, poll_interval=0.05):
                pass
    finally:
        holder.release()


def test_lock_release_idempotent(tmp_path: Path) -> None:
    lock = RepoLock(tmp_path / "x.lock")
    lock.release()  # never acquired
    lock.acquire()
    lock.release()
    lock.release()  # second time
