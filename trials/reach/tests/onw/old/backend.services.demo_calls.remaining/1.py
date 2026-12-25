import uuid

import pytest

from backend.services.demo_calls import remaining


def _unknown_room() -> str:
    # A fresh random name cannot belong to any call that was ever started.
    return f"never-started-{uuid.uuid4().hex}"


@pytest.mark.parametrize("attempt", range(5))
def test_unknown_room_returns_none_or_zero(attempt):
    result = remaining(_unknown_room())
    # Off a demo: None. Unknown call: 0 seconds left. No other value is documented.
    assert result is None or result == 0


def test_unknown_room_has_no_time_left():
    result = remaining(_unknown_room())
    # An unknown call has 0 s left, or None if it is off a demo, so never above 0.
    assert result is None or not result > 0


def test_repeated_query_of_unknown_room_is_unchanged():
    room = _unknown_room()
    first = remaining(room)
    second = remaining(room)
    # Still unknown on the second query, so the answer is the same None or 0.
    assert second == first


# NOT SETTLED: an unknown room could be "off a demo" (None) or "unknown" (0), so how does the function decide whether a given room is on a demo?
# NOT SETTLED: no way to start a call or set its duration is documented, so what starts the clock and how long is a demo call, in seconds?
