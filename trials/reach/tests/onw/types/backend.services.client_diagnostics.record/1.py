import logging

import pytest

from backend.services.client_diagnostics import record


def _diag_lines(caplog):
    return [r.getMessage() for r in caplog.records if "client-diag" in r.getMessage()]


def _events(n):
    return [{"type": "error", "message": f"event number {i}"} for i in range(n)]


@pytest.mark.parametrize("n", [1, 2, 5, 10])
def test_returns_number_of_events_written(n):
    # n events, one line each -> n written
    assert record("session-abc", _events(n)) == n


@pytest.mark.parametrize("n", [1, 2, 5, 10])
def test_logs_one_client_diag_line_per_event(caplog, n):
    caplog.set_level(logging.DEBUG)
    written = record("session-abc", _events(n))
    # n events * 1 line per event = n lines
    assert len(_diag_lines(caplog)) == n
    assert written == n


def test_empty_event_list_writes_nothing(caplog):
    caplog.set_level(logging.DEBUG)
    # 0 events * 1 line per event = 0
    assert record("session-abc", []) == 0
    assert len(_diag_lines(caplog)) == 0


def test_identical_events_are_each_logged(caplog):
    caplog.set_level(logging.DEBUG)
    event = {"type": "error", "message": "same"}
    # 3 events, even if identical, * 1 line each = 3
    assert record("session-abc", [dict(event), dict(event), dict(event)]) == 3
    assert len(_diag_lines(caplog)) == 3


def test_successive_calls_count_only_their_own_events(caplog):
    caplog.set_level(logging.DEBUG)
    # first call: 2 events -> 2; second call: 3 events -> 3 (not cumulative)
    assert record("session-abc", _events(2)) == 2
    assert record("session-abc", _events(3)) == 3
    # 2 + 3 = 5 lines in total
    assert len(_diag_lines(caplog)) == 5
