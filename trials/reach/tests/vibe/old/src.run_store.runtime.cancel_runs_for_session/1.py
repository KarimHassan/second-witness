import uuid

from src.run_store.runtime import cancel_runs_for_session

# COVERAGE LIMIT: these tests cover only sessions that started no runs.
# The documentation gives no way to create or index a run, so signalling,
# counting of accepted signals, and runs left running by a launching tool
# are NOT tested. Passing is not evidence that cancellation works.


def _unused_session_id():
    return f"test-session-{uuid.uuid4().hex}"


def test_session_with_no_runs_returns_zero():
    result = cancel_runs_for_session(_unused_session_id())
    # 0 indexed runs, so 0 signals can be accepted: 0
    assert result == 0


def test_return_value_is_an_integer_count():
    result = cancel_runs_for_session(_unused_session_id())
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_repeated_call_for_session_with_no_runs_returns_zero():
    session_id = _unused_session_id()
    first = cancel_runs_for_session(session_id)
    second = cancel_runs_for_session(session_id)
    # 0 runs before each call, so 0 accepted each time: (0, 0)
    assert (first, second) == (0, 0)


# NOT SETTLED: a run already signalled but still running may or may not be counted again; should a repeat call include it in the returned number?
# NOT SETTLED: "runs a session started" may or may not include runs started by its child sessions or by other runs; should those descendants be signalled and counted?
