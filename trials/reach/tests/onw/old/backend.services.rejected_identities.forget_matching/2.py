import inspect
from unittest.mock import MagicMock

from backend.services.rejected_identities import forget_matching

# LIMIT OF THIS EVIDENCE: the documentation gives neither the row keys, the
# record storage, nor the matching rule. These tests therefore do NOT show that
# matching records are dropped or that non-matching records are kept.


def _fake_connection():
    """Stand-in connection, so that no real database or file is touched."""
    conn = MagicMock()
    cursor = conn.cursor.return_value
    for result in (
        conn.execute.return_value,
        conn.executemany.return_value,
        cursor,
        cursor.execute.return_value,
        cursor.executemany.return_value,
    ):
        result.rowcount = 0  # no rows given, so 0 records affected
        result.fetchall.return_value = []
        result.fetchone.return_value = None
    conn.__enter__.return_value = conn
    return conn


def test_conn_is_optional_and_keyword_only():
    conn = inspect.signature(forget_matching).parameters["conn"]

    assert conn.kind is inspect.Parameter.KEYWORD_ONLY  # follows "*"
    assert conn.default is None  # "conn: Connection | None=None"


def test_returns_an_int_when_no_rows_are_given():
    result = forget_matching([], conn=_fake_connection())

    assert isinstance(result, int)  # "-> int"


def test_issues_no_sql_delete_when_no_rows_are_given():
    conn = _fake_connection()

    forget_matching([], conn=conn)

    # 0 given rows would have hit 0 records, so there is nothing to drop.
    # This only detects deletion done through SQL text on the supplied connection.
    statements = [
        arg.lower()
        for call in conn.mock_calls
        for arg in call.args
        if isinstance(arg, str)
    ]
    assert not any("delete from" in statement for statement in statements)


# NOT SETTLED: the meaning of "would have hit" is not defined, so which keys must be present in a row, and by what rule does a row match a record?
# NOT SETTLED: the returned int is not described, so does it count records dropped, input rows that matched, or something else?
