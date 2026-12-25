import logging

import pytest

from backend.services.client_diagnostics import record


def _diag_lines(caplog):
    return [r.getMessage() for r in caplog.records if "client-diag" in r.getMessage()]


@pytest.fixture
def diag_log(caplog):
    caplog.set_level(logging.DEBUG)
    return caplog


def test_returns_one_for_single_event(diag_log):
    # 1 event -> 1 line
    assert record("session-a", [{"type": "click"}]) == 1
    assert len(_diag_lines(diag_log)) == 1


def test_returns_count_of_several_events(diag_log):
    events = [{"type": "load"}, {"type": "click"}, {"type": "error"}]
    # 3 events -> 3 lines
    assert record("session-b", events) == 3
    assert len(_diag_lines(diag_log)) == 3


def test_identical_events_are_each_logged(diag_log):
    events = [{"type": "tick"}] * 4
    # 4 events, duplicates included -> 4 lines
    assert record("session-c", events) == 4
    assert len(_diag_lines(diag_log)) == 4


def test_empty_event_list_writes_nothing(diag_log):
    # 0 events -> 0 lines
    assert record("session-d", []) == 0
    assert len(_diag_lines(diag_log)) == 0


def test_multiline_value_still_gives_one_line(diag_log):
    events = [{"type": "error", "message": "first\nsecond\r\nthird"}]
    # 1 event -> 1 physical line, despite the embedded line breaks
    assert record("session-e", events) == 1
    lines = _diag_lines(diag_log)
    assert len(lines) == 1
    assert len(lines[0].splitlines()) == 1


def test_counts_accumulate_per_call_not_across_calls(diag_log):
    # first call: 2 events -> 2
    assert record("session-f", [{"n": 1}, {"n": 2}]) == 2
    # second call: 1 event -> 1 (not 2 + 1)
    assert record("session-f", [{"n": 3}]) == 1
    # total lines: 2 + 1 = 3
    assert len(_diag_lines(diag_log)) == 3
