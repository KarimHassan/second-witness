import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

import backend.db.notification_log_store as store_module
from backend.db.notification_log_store import NotificationLogStore


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    instance = NotificationLogStore(engine=engine)
    instance.clear()
    yield instance
    engine.dispose()


def _add(store, number, signal_type="price", ticker="AAPL"):
    return store.append(
        {
            "id": f"signal-{number}",
            "type": signal_type,
            "ticker": ticker,
            "read": False,
        }
    )


def _populate(store):
    rows = [
        ("price", "AAPL"),
        ("price", "AAPL"),
        ("price", "MSFT"),
        ("news", "AAPL"),
        ("news", "MSFT"),
        ("news", "MSFT"),
        ("news", "MSFT"),
    ]
    for number, (signal_type, ticker) in enumerate(rows):
        _add(store, number, signal_type, ticker)


def test_empty_store_counts_zero(store):
    # no notifications appended
    assert store.count_signals() == 0


def test_counts_all_without_filters(store):
    _populate(store)
    # 3 price + 4 news = 7
    assert store.count_signals() == 7


@pytest.mark.parametrize(
    "filters, expected",
    [
        ({"type": "price"}, 3),  # rows 0, 1, 2
        ({"type": "news"}, 4),  # rows 3, 4, 5, 6
        ({"ticker": "AAPL"}, 3),  # rows 0, 1, 3
        ({"ticker": "MSFT"}, 4),  # rows 2, 4, 5, 6
        ({"type": "price", "ticker": "AAPL"}, 2),  # rows 0, 1
        ({"type": "news", "ticker": "MSFT"}, 3),  # rows 4, 5, 6
    ],
)
def test_counts_matching_filters(store, filters, expected):
    _populate(store)
    assert store.count_signals(**filters) == expected


def test_unmatched_filters_count_zero(store):
    _populate(store)
    # no row has this type or this ticker
    assert store.count_signals(type="volume") == 0
    assert store.count_signals(ticker="TSLA") == 0


def test_count_ignores_query_limit(store):
    for number in range(60):
        _add(store, number)
    # default query limit is 50, but all 60 rows match
    assert store.count_signals() == 60
    assert store.count_signals(type="price") == 60
    assert store.count_signals(ticker="AAPL") == 60
    assert store.count_signals(unread_only=True) == 60


def test_unread_only_excludes_marked_notification(store):
    _populate(store)
    store.mark_read("signal-0")
    # 7 total - 1 read = 6 unread
    assert store.count_signals(unread_only=True) == 6
    # reading does not remove a row
    assert store.count_signals() == 7


def test_unread_only_combines_with_type_and_ticker(store):
    _populate(store)
    store.mark_read("signal-0")
    store.mark_read("signal-4")
    # price rows 0, 1, 2 minus read row 0 = 2
    assert store.count_signals(type="price", unread_only=True) == 2
    # MSFT rows 2, 4, 5, 6 minus read row 4 = 3
    assert store.count_signals(ticker="MSFT", unread_only=True) == 3
    # news MSFT rows 4, 5, 6 minus read row 4 = 2
    assert store.count_signals(type="news", ticker="MSFT", unread_only=True) == 2


def test_mark_all_read_leaves_no_unread_matches(store):
    _populate(store)
    store.mark_all_read()
    # all 7 are read, so 0 unread, and all 7 remain
    assert store.count_signals(unread_only=True) == 0
    assert store.count_signals() == 7


def test_clear_resets_count(store):
    _populate(store)
    store.clear()
    # all rows dropped
    assert store.count_signals() == 0


def test_count_never_exceeds_row_cap(store):
    cap = store_module.MAX_NOTIFICATION_LOG_ROWS
    for number in range(cap + 5):
        _add(store, number)
    # cap + 5 appended, store hard-capped at cap
    assert store.count_signals() == cap


# NOT SETTLED: the notification dict schema is not stated (these tests assume keys "id", "type", "ticker", "read"); which keys do the filters and mark_read use?
# NOT SETTLED: ticker matching could be case-sensitive or case-insensitive; should ticker="aapl" match a stored "AAPL"?
