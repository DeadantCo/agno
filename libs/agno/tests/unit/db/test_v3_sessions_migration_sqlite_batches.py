"""The v3.0.0 sessions copy pages by key and commits per batch (SQLite, sync and async).

Memory is bounded by one batch and a crash keeps every batch committed before it. The run
inserts are idempotent, so a rerun finishes the copy without duplicating anything.
"""

import json
import os
import sqlite3
import tempfile

import pytest

from agno.db.migrations.versions import v3_0_0
from agno.db.sqlite import AsyncSqliteDb, SqliteDb
from agno.session import AgentSession

SESSIONS = 125  # three pages of v3_0_0.BATCH_SIZE (50)
RUNS_PER_SESSION = 2
FAIL_SESSION = "s0110"  # lives in the third page


def _seed_legacy_db(db_file: str) -> None:
    """Create the tables, then give agno_sessions the v2 `runs` column and some rows."""
    SqliteDb(db_file=db_file).upsert_session(AgentSession(session_id="seed", agent_id="a", user_id="u"))
    conn = sqlite3.connect(db_file)
    try:
        conn.execute("DELETE FROM agno_sessions")
        conn.execute("ALTER TABLE agno_sessions ADD COLUMN runs JSON")
        for i in range(SESSIONS):
            runs = [
                {"run_id": f"r{i:04d}_{j}", "agent_id": "a", "status": "COMPLETED", "created_at": 1 + j}
                for j in range(RUNS_PER_SESSION)
            ]
            conn.execute(
                "INSERT INTO agno_sessions (session_id, session_type, agent_id, user_id, runs, created_at) "
                "VALUES (?, 'agent', 'a', 'u', ?, 1700000000)",
                (f"s{i:04d}", json.dumps(runs)),
            )
        conn.commit()
    finally:
        conn.close()


def _count_runs(db_file: str) -> int:
    conn = sqlite3.connect(db_file)
    try:
        return conn.execute("SELECT COUNT(*) FROM agno_runs").fetchone()[0]
    finally:
        conn.close()


@pytest.fixture
def db_file():
    path = os.path.join(tempfile.mkdtemp(), "test.db")
    _seed_legacy_db(path)
    return path


@pytest.fixture
def crash_on_third_page(monkeypatch):
    real = v3_0_0._build_run_rows
    state = {"armed": True}

    def flaky(runs, session_id, user_id, run_data_as_string):
        if state["armed"] and session_id == FAIL_SESSION:
            raise RuntimeError("simulated crash")
        return real(runs, session_id, user_id, run_data_as_string)

    monkeypatch.setattr(v3_0_0, "_build_run_rows", flaky)
    return state


def test_sync_copies_every_run_in_pages(db_file):
    assert v3_0_0._migrate_sqlite_sessions(SqliteDb(db_file=db_file), "agno_sessions") is True
    assert _count_runs(db_file) == SESSIONS * RUNS_PER_SESSION


def test_sync_crash_keeps_committed_batches_and_rerun_finishes(db_file, crash_on_third_page):
    with pytest.raises(RuntimeError):
        v3_0_0._migrate_sqlite_sessions(SqliteDb(db_file=db_file), "agno_sessions")
    assert _count_runs(db_file) == 100 * RUNS_PER_SESSION

    crash_on_third_page["armed"] = False
    v3_0_0._migrate_sqlite_sessions(SqliteDb(db_file=db_file), "agno_sessions")
    assert _count_runs(db_file) == SESSIONS * RUNS_PER_SESSION


@pytest.mark.asyncio
async def test_async_copies_every_run_in_pages(db_file):
    assert await v3_0_0._migrate_async_sqlite_sessions(AsyncSqliteDb(db_file=db_file), "agno_sessions") is True
    assert _count_runs(db_file) == SESSIONS * RUNS_PER_SESSION


@pytest.mark.asyncio
async def test_async_crash_keeps_committed_batches_and_rerun_finishes(db_file, crash_on_third_page):
    with pytest.raises(RuntimeError):
        await v3_0_0._migrate_async_sqlite_sessions(AsyncSqliteDb(db_file=db_file), "agno_sessions")
    assert _count_runs(db_file) == 100 * RUNS_PER_SESSION

    crash_on_third_page["armed"] = False
    await v3_0_0._migrate_async_sqlite_sessions(AsyncSqliteDb(db_file=db_file), "agno_sessions")
    assert _count_runs(db_file) == SESSIONS * RUNS_PER_SESSION
