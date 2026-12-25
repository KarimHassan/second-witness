import inspect
from unittest.mock import MagicMock

from backend.services.rejected_identities import forget_matching


def test_signature_matches_documented_interface():
    params = inspect.signature(forget_matching).parameters

    assert list(params) == ["rows", "conn"]
    assert params["conn"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["conn"].default is None


def test_no_rows_hits_no_records():
    # A mock connection keeps the test away from any real database.
    result = forget_matching([], conn=MagicMock())

    assert isinstance(result, int)
    # 0 given rows -> 0 records they would have hit -> 0 to drop
    assert result == 0


# NOT SETTLED: The meaning of the returned int is not stated; does it count records dropped, input rows that matched, or something else?
# NOT SETTLED: The matching rule and record schema are not stated; which row keys identify a record, and how are they compared, for a row to "hit" it?
