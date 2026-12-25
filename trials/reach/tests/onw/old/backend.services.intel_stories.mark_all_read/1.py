# Limits of this evidence: the documentation gives no way to create or read back
# live-feed signals, so these tests cannot show that any signal was marked as read,
# or that the returned number matches the number updated. They check only the return
# value's type, sign and behaviour on a repeat call.
# Calling the function may change whatever signal store is configured, so run these
# against a disposable one.

from backend.services.intel_stories import mark_all_read


def test_returns_an_integer_count():
    result = mark_all_read()

    # "Returns the number updated", annotated -> int; a bool is not a count
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_count_is_not_negative():
    result = mark_all_read()

    # a number of updated signals is at least 0
    assert result >= 0


def test_repeat_call_does_not_report_more_updates():
    first = mark_all_read()
    second = mark_all_read()

    # With no signals added in between:
    # if every signal is counted, second = first;
    # if only unread signals are counted, second = 0 <= first.
    assert 0 <= second <= first


# NOT SETTLED: "number updated" may count every live-feed signal or only those that were unread before the call; should an immediate second call return 0 or the full total?
