import uuid

from src.run_store.runtime import cancel_runs_for_session

# Coverage limit: the documentation gives no way to create or index a run, so
# these tests cover only sessions with no runs. They do not show that any run is
# signalled or counted, including one its launching tool left running.


def _unused_session_id():
    # A fresh random ID cannot own a previously indexed run.
    return f"test-session-{uuid.uuid4().hex}"


def test_session_with_no_runs_returns_zero():
    # 0 indexed runs started, so 0 can accept the signal: expected 0
    assert cancel_runs_for_session(_unused_session_id()) == 0


def test_return_value_is_an_integer_count():
    result = cancel_runs_for_session(_unused_session_id())
    # A count of runs is a plain int, not None or a bool; 0 runs gives 0
    assert type(result) is int
    assert result == 0


def test_repeated_cancel_of_session_with_no_runs_stays_zero():
    session_id = _unused_session_id()
    # First call: 0 runs, so 0 accepted
    assert cancel_runs_for_session(session_id) == 0
    # Second call: still 0 runs, since cancelling starts none, so 0 accepted
    assert cancel_runs_for_session(session_id) == 0


# NOT SETTLED: a run already signalled but not yet stopped may or may not accept again; should a repeat call count it?
# NOT SETTLED: a session may spawn child sessions; do runs started by those children count as runs the parent session started?
