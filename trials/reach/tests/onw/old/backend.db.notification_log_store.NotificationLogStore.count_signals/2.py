import importlib

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from backend.db.notification_log_store import NotificationLogStore


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    s = NotificationLogStore(engine=engine)
    s.clear()
    yield s
    engine.dispose()


def _note(i, type_="signal", ticker="AAPL"):
    return {"id": f"n{i}", "type": type_, "ticker": ticker, "read": False}


def _populate(store):
    rows = [
        ("signal", "AAPL"),
        ("signal", "AAPL"),
        ("signal", "MSFT"),
        ("alert", "AAPL"),
        ("alert", "MSFT"),
        ("alert", "MSFT"),
        ("alert", "MSFT"),
    ]
    for i, (type_, ticker) in enumerate(rows):
        store.append(_note(i, type_, ticker))


def test_count_empty_store_is_zero(store):
    assert store.count_signals() == 0  # nothing appended = 0


def test_count_all(store):
    _populate(store)
    assert store.count_signals() == 7  # 3 signal + 4 alert = 7


@pytest.mark.parametrize(
    "type_, expected",
    [
        ("signal", 3),  # rows 0, 1, 2 = 3
        ("alert", 4),  # rows 3, 4, 5, 6 = 4
        ("absent", 0),  # no rows = 0
    ],
)
def test_count_by_type(store, type_, expected):
    _populate(store)
    assert store.count_signals(type=type_) == expected


@pytest.mark.parametrize(
    "ticker, expected",
    [
        ("AAPL", 3),  # rows 0, 1, 3 = 3
        ("MSFT", 4),  # rows 2, 4, 5, 6 = 4
        ("ZZZZ", 0),  # no rows = 0
    ],
)
def test_count_by_ticker(store, ticker, expected):
    _populate(store)
    assert store.count_signals(ticker=ticker) == expected


@pytest.mark.parametrize(
    "type_, ticker, expected",
    [
        ("signal", "AAPL", 2),  # rows 0, 1 = 2
        ("signal", "MSFT", 1),  # row 2 = 1
        ("alert", "AAPL", 1),  # row 3 = 1
        ("alert", "MSFT", 3),  # rows 4, 5, 6 = 3
    ],
)
def test_count_by_type_and_ticker(store, type_, ticker, expected):
    _populate(store)
    assert store.count_signals(type=type_, ticker=ticker) == expected


def test_count_unread_when_all_new(store):
    _populate(store)
    assert store.count_signals(unread_only=True) == 7  # 7 appended - 0 read = 7


def test_count_unread_after_mark_read(store):
    _populate(store)
    store.mark_read("n0")
    store.mark_read("n4")
    assert store.count_signals(unread_only=True) == 5  # 7 - 2 = 5
    assert store.count_signals() == 7  # reading removes nothing: 7
    assert store.count_signals(type="signal", unread_only=True) == 2  # 3 - n0 = 2
    assert store.count_signals(ticker="MSFT", unread_only=True) == 3  # 4 - n4 = 3
    assert store.count_signals(type="alert", ticker="MSFT", unread_only=True) == 2  # 3 - n4 = 2


def test_count_after_mark_all_read(store):
    _populate(store)
    store.mark_all_read()
    assert store.count_signals(unread_only=True) == 0  # 7 - 7 = 0
    assert store.count_signals() == 7  # all rows remain = 7


def test_count_new_row_after_mark_all_read(store):
    _populate(store)
    store.mark_all_read()
    store.append(_note(7))
    assert store.count_signals(unread_only=True) == 1  # 0 + 1 = 1
    assert store.count_signals() == 8  # 7 + 1 = 8


def test_count_after_clear(store):
    _populate(store)
    store.clear()
    assert store.count_signals() == 0  # all dropped = 0


def test_count_ignores_query_limit(store):
    for i in range(60):
        store.append(_note(i))
    assert len(store.query_signals()) == 50  # min(60, default limit 50) = 50
    assert len(store.query_signals(limit=5)) == 5  # min(60, 5) = 5
    assert store.count_signals() == 60  # 60 appended, no limit = 60
    assert store.count_signals(type="signal", ticker="AAPL", unread_only=True) == 60  # all 60 match


def test_count_is_capped_at_max_rows(store):
    module = importlib.import_module("backend.db.notification_log_store")
    cap = getattr(module, "MAX_NOTIFICATION_LOG_ROWS", None)
    if cap is None:
        pytest.skip("MAX_NOTIFICATION_LOG_ROWS is not exposed by this module")
    for i in range(cap + 3):
        store.append(_note(i))
    assert store.count_signals() == cap  # min(cap + 3, cap) = cap


# NOT SETTLED: ticker matching rule, should a lowercase filter such as "aapl" count rows stored as "AAPL"?
# NOT SETTLED: notification schema, are "id", "type", "ticker" and "read" (assumed by these tests) the keys that identify, filter and mark a notification?
