import logging

import pytest

from backend.services.client_diagnostics import record


def _diag_lines(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if "client-diag" in r.getMessage() or "client-diag" in r.name
    ]


@pytest.mark.parametrize(
    "events, expected",
    [
        ([{"type": "error", "message": "boom"}], 1),  # 1 event -> 1
        ([{"type": "a"}, {"type": "b"}, {"type": "c"}], 3),  # 1 + 1 + 1 = 3
        ([{"type": "tick", "n": i} for i in range(10)], 10),  # 10 events x 1 = 10
    ],
)
def test_returns_number_of_events_written(events, expected):
    assert record("session-1", events) == expected


def test_logs_one_client_diag_line_per_event(caplog):
    caplog.set_level(logging.DEBUG)
    events = [{"type": "a"}, {"type": "b"}, {"type": "c"}]

    written = record("session-1", events)

    assert written == 3  # 3 events x 1 line = 3
    assert len(_diag_lines(caplog)) == 3  # 3 events x 1 line = 3


def test_identical_events_are_each_logged(caplog):
    caplog.set_level(logging.DEBUG)
    events = [{"type": "same"}, {"type": "same"}]

    written = record("session-1", events)

    assert written == 2  # 2 events, duplicates included = 2
    assert len(_diag_lines(caplog)) == 2  # 2 events x 1 line = 2


def test_event_with_newline_is_still_one_line(caplog):
    caplog.set_level(logging.DEBUG)
    events = [{"type": "error", "message": "first\nsecond\r\nthird"}]

    written = record("session-1", events)
    lines = _diag_lines(caplog)

    assert written == 1  # 1 event = 1
    assert len(lines) == 1  # 1 event x 1 line = 1
    assert len(lines[0].splitlines()) == 1  # one event occupies 1 physical line


def test_empty_batch_writes_nothing(caplog):
    caplog.set_level(logging.DEBUG)

    written = record("session-1", [])

    assert written == 0  # 0 events x 1 line = 0
    assert len(_diag_lines(caplog)) == 0  # 0 events x 1 line = 0


# NOT SETTLED: the content of each line is unspecified; should it include the session identifier and every event field, or only selected or redacted values?
