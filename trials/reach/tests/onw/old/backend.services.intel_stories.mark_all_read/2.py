# Scope: the documentation gives no way to add or inspect signals, so these tests
# cannot confirm that signals become read or that the count is exact.
# Passing them is not evidence of either.
# Warning: each call marks signals as read in whatever store is configured,
# so run this only against a disposable one.
from backend.services.intel_stories import mark_all_read


def test_returns_integer_count():
    result = mark_all_read()
    # A "number updated" is an integer count; bool is excluded explicitly.
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_count_is_non_negative():
    # A count of updated signals cannot be below 0.
    assert mark_all_read() >= 0


def test_repeat_call_does_not_report_more_updates():
    first = mark_all_read()
    second = mark_all_read()
    # With no signals added in between: second = 0 if only changed signals count,
    # or second = first if every signal counts. Both satisfy second <= first.
    assert 0 <= second <= first


# NOT SETTLED: "number updated" may count only previously unread signals or every live-feed signal; should an immediate second call return 0 or the full total?
