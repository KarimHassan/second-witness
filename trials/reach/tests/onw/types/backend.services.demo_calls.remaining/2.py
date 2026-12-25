import uuid

from backend.services.demo_calls import remaining


def _unknown_room():
    # A freshly generated name cannot belong to any call that was ever started.
    return f"unknown-room-{uuid.uuid4().hex}"


def test_unknown_room_returns_none_or_zero():
    result = remaining(_unknown_room())
    # Off a demo: None. On a demo, an unknown call has 0 seconds left.
    assert result is None or result == 0


def test_unknown_room_never_reports_time_left():
    results = [remaining(_unknown_room()) for _ in range(5)]
    # Unknown call: 0 seconds on a demo, None otherwise, so never above or below 0.
    assert all(r is None or r == 0 for r in results)


def test_repeated_queries_of_unknown_room_agree():
    room = _unknown_room()
    first = remaining(room)
    second = remaining(room)
    # Asking does not start a call, so the room stays unknown: None stays None, 0 stays 0.
    assert first == second


# NOT SETTLED: "off a demo" does not say what makes something a demo or how that is configured, so the live countdown, the finished-call case and the None case cannot be set up separately; is it a deployment-wide setting or a property of the room, and how is a call started?
# NOT SETTLED: an unknown room off a demo matches both "None off a demo" and "0 once unknown"; which takes precedence?
