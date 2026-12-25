"""Tests for cancel_runs_for_session, derived from its documentation only.

Coverage limit: the documentation gives no way to create or index a run, so these
tests cover only sessions that started no runs. They do NOT show that live runs
are signalled, that runs left running by their launching tool are included, that
other sessions' runs are left alone, or that accepted signals are counted correctly.
"""

import uuid

import pytest

from src.run_store.runtime import cancel_runs_for_session


def _unused_session_id() -> str:
    # A random ID, so no run can have been started by this session.
    return f"test-session-{uuid.uuid4().hex}"


def test_session_with_no_runs_returns_zero():
    result = cancel_runs_for_session(_unused_session_id())
    # 0 runs started -> 0 signals sent -> 0 accepted
    assert result == 0


def test_return_value_is_an_int():
    result = cancel_runs_for_session(_unused_session_id())
    # Documented return type is int; the count for 0 runs is 0
    assert isinstance(result, int)
    assert not isinstance(result, bool)
    assert result == 0


def test_repeated_cancellation_of_session_with_no_runs_stays_zero():
    session_id = _unused_session_id()
    results = [cancel_runs_for_session(session_id) for _ in range(3)]
    # Each call: 0 runs started -> 0 accepted
    assert results == [0, 0, 0]


@pytest.mark.parametrize(
    "suffix",
    ["plain", "with space", "with-unicode-é", "x" * 64],
)
def test_varied_unused_session_ids_return_zero(suffix):
    result = cancel_runs_for_session(f"{_unused_session_id()}-{suffix}")
    # No runs belong to this new ID -> 0 accepted
    assert result == 0


# NOT SETTLED: whether a run that is still indexed but already finished or already signalled can "accept" again; should a second call on the same session count it?
# NOT SETTLED: whether runs started by a child or delegated session count as runs "a session started"; should cancelling the parent signal and count them?
