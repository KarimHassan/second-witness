import logging

import pytest

from backend.services.client_diagnostics import record


def _diag_lines(caplog):
    return [r.getMessage() for r in caplog.records if "client-diag" in r.getMessage()]


def test_single_event_returns_one_and_logs_one_line(caplog):
    caplog.set_level(logging.DEBUG)
    result = record("session-1", [{"kind": "error", "message": "boom"}])
    assert result == 1  # 1 event -> 1 line written
    assert len(_diag_lines(caplog)) == 1  # one line per event


@pytest.mark.parametrize("count", [2, 3, 5])
def test_each_event_gets_its_own_line(caplog, count):
    caplog.set_level(logging.DEBUG)
    events = [{"kind": "info", "message": f"event {i}"} for i in range(count)]
    result = record("session-2", events)
    assert result == count  # count events -> count lines written
    assert len(_diag_lines(caplog)) == count  # count events * 1 line each


def test_identical_events_are_each_logged(caplog):
    caplog.set_level(logging.DEBUG)
    event = {"kind": "warning", "message": "same"}
    result = record("session-3", [dict(event), dict(event), dict(event)])
    assert result == 3  # 3 events, each logged, even though equal
    assert len(_diag_lines(caplog)) == 3  # 3 * 1 = 3


def test_no_events_writes_nothing(caplog):
    caplog.set_level(logging.DEBUG)
    result = record("session-4", [])
    assert result == 0  # 0 events -> 0 lines
    assert len(_diag_lines(caplog)) == 0  # 0 * 1 = 0


def test_successive_calls_count_only_their_own_events(caplog):
    caplog.set_level(logging.DEBUG)
    first = record("session-5", [{"kind": "a"}, {"kind": "b"}])
    second = record("session-5", [{"kind": "c"}])
    assert first == 2  # 2 events in the first call
    assert second == 1  # 1 event in the second call, not cumulative
    assert len(_diag_lines(caplog)) == 3  # 2 + 1 = 3


# NOT SETTLED: "returns how many were written" does not say whether any events can be skipped or capped; should every event in an arbitrarily long or malformed batch be written, and if not, what is the rule?
