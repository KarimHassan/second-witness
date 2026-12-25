import uuid

from backend.services.demo_calls import remaining

# The documentation gives no way to start a demo call or to switch demo mode,
# so these tests cover only rooms that were never registered. The countdown for
# a live call and its drop to 0 when the call ends are not tested.


def _unknown_room():
    return f"never-registered-{uuid.uuid4().hex}"


def test_unknown_room_returns_none_or_zero():
    result = remaining(_unknown_room())
    # off a demo -> None; on a demo, unknown room -> 0 seconds left
    assert result is None or result == 0


def test_unknown_room_result_is_stable_across_calls():
    room = _unknown_room()
    first = remaining(room)
    second = remaining(room)
    # an unknown room has no countdown: None -> None, or 0 -> 0
    assert first == second


def test_many_unknown_rooms_never_report_time_left():
    for _ in range(20):
        result = remaining(_unknown_room())
        # no call exists, so seconds left is 0, or None off a demo
        assert result is None or result == 0


# NOT SETTLED: "off a demo" may refer to the whole deployment or to the individual room, and no way to set either is given; what makes a call a demo call, and how is one started?
# NOT SETTLED: an unknown room off a demo matches both "None off a demo" and "0 once it is over or unknown"; which takes precedence?
