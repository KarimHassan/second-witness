import uuid

import pytest

from backend.services.demo_calls import remaining


def _unknown_room():
    return f"unknown-room-{uuid.uuid4().hex}"


def test_unknown_room_returns_none_or_zero():
    result = remaining(_unknown_room())
    # Off a demo: None. On a demo, an unknown call has 0 seconds left.
    assert result is None or result == pytest.approx(0.0)


def test_unknown_room_never_has_time_left():
    result = remaining(_unknown_room())
    # Seconds left on an unknown call = 0, so no positive value is allowed.
    assert result is None or not result > 0


def test_unknown_room_result_is_stable_across_calls():
    room = _unknown_room()
    first = remaining(room)
    second = remaining(room)
    # An unknown call stays unknown: None -> None, or 0 -> 0.
    assert second == first


def test_different_unknown_rooms_give_same_result():
    first = remaining(_unknown_room())
    second = remaining(_unknown_room())
    # Same demo setting, both unknown: both None or both 0.
    assert second == first


# NOT SETTLED: "off a demo" and an active call have no stated setup, so None off a demo and positive seconds on a live call are not separately tested; is "demo" a property of the deployment or of the room, and how is a demo call started?
# NOT SETTLED: an unknown room off a demo matches both "None" and "0"; which takes precedence?
