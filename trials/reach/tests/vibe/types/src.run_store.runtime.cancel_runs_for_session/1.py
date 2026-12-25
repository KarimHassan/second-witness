import uuid

import pytest

from src.run_store.runtime import cancel_runs_for_session

# Coverage is limited: the documentation gives no way to create or index a run,
# so only sessions that started no runs are tested. These tests do not show that
# any run is signalled, or that accepted signals are counted correctly.


def _unused_session_id() -> str:
    return f"test-session-{uuid.uuid4().hex}"


def test_session_with_no_runs_returns_zero():
    # 0 indexed runs started, so 0 runs can accept the signal: count = 0
    assert cancel_runs_for_session(_unused_session_id()) == 0


def test_session_with_no_runs_returns_an_int_count():
    result = cancel_runs_for_session(_unused_session_id())
    # documented return type is int; a count is not a boolean flag
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_repeated_cancellation_of_session_with_no_runs_stays_zero():
    session_id = _unused_session_id()
    # first call: 0 runs accept = 0; second call: still 0 runs = 0
    results = [cancel_runs_for_session(session_id) for _ in range(2)]
    assert results == [0, 0]


@pytest.mark.parametrize(
    "session_id",
    [
        "no-such-session",
        "session with spaces",
        "séance-inconnue",
    ],
)
def test_various_unknown_session_ids_return_zero(session_id):
    # none of these sessions started a run here: 0 accepted signals = 0
    assert cancel_runs_for_session(session_id) == 0


# NOT SETTLED: a run already signalled but not yet stopped may or may not "accept" a second signal; should a repeat call count it again?
