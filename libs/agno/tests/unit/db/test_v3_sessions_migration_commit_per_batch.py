"""The v3.0.0 Postgres sessions copy must not be one all-or-nothing transaction.

A crash near the end of a large copy should lose at most the current batch; the
insert is ON CONFLICT DO NOTHING, so a rerun can skip what was already copied.
"""

from unittest.mock import MagicMock

from sqlalchemy import Column, MetaData, String, Table

from agno.db.migrations.versions import v3_0_0


def _legacy_rows(count: int):
    return [(f"s{i:04d}", "u", [{"run_id": f"r{i:04d}", "agent_id": "a", "created_at": 1}]) for i in range(count)]


class _FakeSession:
    def __init__(self, rows, fail_on_insert):
        self.rows = rows
        self.fail_on_insert = fail_on_insert
        self.pending = 0
        self.committed = 0
        self.inserts = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.commit()
        else:
            self.rollback()
        return False

    def begin(self):
        return self

    def commit(self):
        self.committed += self.pending
        self.pending = 0

    def rollback(self):
        self.pending = 0

    def execute(self, stmt, params=None, execution_options=None):
        sql = str(stmt)
        result = MagicMock()
        if "SELECT EXISTS" in sql:
            result.scalar.return_value = True
        elif "SELECT session_id" in sql:
            it = iter(self.rows)
            result.fetchmany.side_effect = lambda n: [r for _, r in zip(range(n), it)]
        elif "INSERT" in sql.upper():
            self.inserts += 1
            if self.inserts == self.fail_on_insert:
                raise RuntimeError("simulated crash")
            self.pending += len(params or [])
        return result


def test_postgres_sessions_copy_keeps_completed_batches_after_a_crash(monkeypatch):
    # 200 sessions = 4 batches of 50; the process dies while inserting the 4th batch.
    session = _FakeSession(_legacy_rows(200), fail_on_insert=4)
    db = MagicMock()
    db.db_schema = "ai"
    db._get_table.return_value = Table("agno_runs", MetaData(), Column("run_id", String, primary_key=True))
    db.Session.return_value = session
    monkeypatch.setattr(v3_0_0, "_column_exists", lambda *a, **k: True)

    try:
        v3_0_0._migrate_postgres_sessions(db, "agno_sessions")
    except RuntimeError:
        pass

    # Expected: the 3 batches before the crash (150 runs) are committed.
    assert session.committed == 150, f"{session.committed} of 150 runs from completed batches were kept"
