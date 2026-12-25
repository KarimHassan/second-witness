import numpy as np

from backend.services.intel_stories import mark_all_read

# These tests call the real function, which marks signals as read in whatever
# store the backend is configured to use. Run them against a disposable store.
# The signature gives no way to seed signals, so no exact count is asserted.


def test_returns_an_integer_count():
    result = mark_all_read()
    # "Returns the number updated" and is annotated -> int; bool is not a count
    assert isinstance(result, (int, np.integer))
    assert not isinstance(result, bool)


def test_count_is_not_negative():
    result = mark_all_read()
    # a number of updated signals is at least 0
    assert result >= 0


def test_repeat_call_does_not_update_more_than_first_call():
    first = mark_all_read()
    second = mark_all_read()
    # with no signals added in between, the second call has either
    # 0 unread signals left, or the same total set of signals: second <= first
    assert 0 <= second <= first


# NOT SETTLED: whether "number updated" includes signals that were already read, so should an immediate second call return 0 or the total number of live-feed signals?
