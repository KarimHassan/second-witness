import inspect

import pytest

from backend.services.rejected_identities import forget_matching

# The documentation does not define the row fields, the matching rule or the
# record store. No test here invents them, so matching and deletion of
# non-empty input are NOT verified by this file.


def test_no_rows_drops_no_records():
    # 0 rows given -> 0 records they would have hit -> 0 records dropped
    result = forget_matching([])
    assert result == 0


def test_no_rows_returns_int():
    # signature: -> int
    result = forget_matching([])
    assert isinstance(result, int)


def test_repeated_call_with_no_rows_still_drops_nothing():
    # first call: 0 dropped; second call: 0 dropped; 0 + 0 = 0
    first = forget_matching([])
    second = forget_matching([])
    assert first + second == 0


def test_conn_is_keyword_only_and_defaults_to_none():
    # signature: (rows, *, conn=None)
    conn = inspect.signature(forget_matching).parameters["conn"]
    assert conn.kind is inspect.Parameter.KEYWORD_ONLY
    assert conn.default is None


def test_conn_cannot_be_passed_positionally():
    # only 1 positional parameter (rows), so a 2nd positional argument is rejected
    with pytest.raises(TypeError):
        forget_matching([], None)


# NOT SETTLED: what makes a row "hit" a record, and which row keys it uses, is not stated; which fields and normalisation decide a match?
# NOT SETTLED: the meaning of the returned int is not stated; is it the number of records dropped or the number of input rows that matched?
