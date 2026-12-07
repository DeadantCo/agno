import pytest
from sqlalchemy import Column, MetaData, Table
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import JSONB

from agno.filters import EQ, IN
from agno.vectordb.pgvector import PgVector


@pytest.fixture
def table():
    return Table("t", MetaData(), Column("meta_data", JSONB))


def _compile(expr) -> str:
    return str(expr.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))


def _dsl(filter_expr, table):
    pg = PgVector.__new__(PgVector)
    return _compile(pg._dsl_to_sqlalchemy(filter_expr.to_dict(), table))


@pytest.mark.parametrize(
    "value,expected",
    [(True, "'true'"), (False, "'false'")],
)
def test_eq_boolean_renders_lowercase(table, value, expected):
    sql = _dsl(EQ("urgent", value), table)
    assert sql.endswith("= " + expected), sql


def test_in_boolean_renders_lowercase(table):
    sql = _dsl(IN("urgent", [True, False]), table)
    assert "'true'" in sql and "'false'" in sql, sql
    assert "'True'" not in sql and "'False'" not in sql, sql


def test_eq_string_control(table):
    assert _dsl(EQ("priority", "high"), table).endswith("= 'high'")


def test_eq_int_control(table):
    assert _dsl(EQ("count", 5), table).endswith("= '5'")


def test_eq_none_control(table):
    assert _dsl(EQ("x", None), table).endswith("= 'None'")
