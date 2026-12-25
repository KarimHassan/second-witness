from backend.services.intel_stories import mark_all_read

# Note: these tests call the real function, so they mark signals as read in
# whatever data store the backend is configured to use. Run them against a
# disposable one. The signature and documentation give no way to seed signals,
# so the exact number updated for a known feed is not tested here.


def test_mark_all_read_returns_int():
    result = mark_all_read()

    # "Returns the number updated": a count is an integer, not a bool or None
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_mark_all_read_returns_non_negative_count():
    result = mark_all_read()

    # the smallest possible number of updated signals is 0
    assert result >= 0


def test_mark_all_read_repeat_call_does_not_update_more():
    first = mark_all_read()
    second = mark_all_read()

    # With no signals added between the calls:
    #   if only unread signals are counted, second = 0 <= first
    #   if every signal is counted, second = first <= first
    assert 0 <= second <= first


# NOT SETTLED: whether "the number updated" includes signals that were already read, so should an immediate second call return 0 or the full feed size?
