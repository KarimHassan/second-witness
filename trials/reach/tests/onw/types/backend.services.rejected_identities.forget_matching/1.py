import inspect

from backend.services.rejected_identities import forget_matching


def test_conn_is_keyword_only_and_defaults_to_none():
    # Signature: `*, conn: Connection | None = None`
    conn = inspect.signature(forget_matching).parameters["conn"]
    assert conn.kind is inspect.Parameter.KEYWORD_ONLY  # follows the `*`
    assert conn.default is None  # stated default


def test_rows_is_the_only_required_argument():
    # Signature: `rows` has no default; `conn` does
    params = inspect.signature(forget_matching).parameters
    required = [n for n, p in params.items() if p.default is inspect.Parameter.empty]
    assert required == ["rows"]  # 2 parameters - 1 with a default = 1


def test_no_rows_returns_an_int():
    # Signature: `-> int`; no value is asserted because the meaning of the int is not stated
    result = forget_matching([])
    assert isinstance(result, int)


# NOT SETTLED: which row fields make a row "hit" a record, and how records are created, is not stated; what matching rule and row schema should "Resurrection" use?
# NOT SETTLED: the meaning of the returned int is not stated; is it the number of records deleted, the number of input rows that matched, or something else?
