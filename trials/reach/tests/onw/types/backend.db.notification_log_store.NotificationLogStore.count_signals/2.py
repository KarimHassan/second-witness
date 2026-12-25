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


def _add(store, ident, type_, ticker):
    return store.append(
        {
            "id": ident,
            "type": type_,
            "ticker": ticker,
            "read": False,
            "timestamp": "2024-01-02T00:00:00Z",
        }
    )


def _seed(store):
    _add(store, "n1", "price", "AAPL")
    _add(store, "n2", "price", "MSFT")
    _add(store, "n3", "news", "AAPL")
    _add(store, "n4", "news", "MSFT")
    _add(store, "n5", "price", "AAPL")


def test_empty_store_counts_zero(store):
    # nothing appended: 0
    assert store.count_signals() == 0


def test_counts_all_without_filters(store):
    _seed(store)
    # n1..n5 = 5
    assert store.count_signals() == 5


def test_type_filter(store):
    _seed(store)
    # price: n1, n2, n5 = 3
    assert store.count_signals(type="price") == 3
    # news: n3, n4 = 2
    assert store.count_signals(type="news") == 2


def test_ticker_filter(store):
    _seed(store)
    # AAPL: n1, n3, n5 = 3
    assert store.count_signals(ticker="AAPL") == 3
    # MSFT: n2, n4 = 2
    assert store.count_signals(ticker="MSFT") == 2


def test_type_and_ticker_combine(store):
    _seed(store)
    # price and AAPL: n1, n5 = 2
    assert store.count_signals(type="price", ticker="AAPL") == 2
    # news and MSFT: n4 = 1
    assert store.count_signals(type="news", ticker="MSFT") == 1


def test_no_match_counts_zero(store):
    _seed(store)
    # no row has ticker TSLA: 0
    assert store.count_signals(ticker="TSLA") == 0
    # no row has type "other": 0
    assert store.count_signals(type="other") == 0


def test_unread_only_after_mark_read(store):
    _seed(store)
    store.mark_read("n1")
    store.mark_read("n4")
    # unread: 5 - 2 = 3 (n2, n3, n5)
    assert store.count_signals(unread_only=True) == 3
    # read rows still count without the filter: 5
    assert store.count_signals() == 5


def test_unread_only_combined_with_other_filters(store):
    _seed(store)
    store.mark_read("n1")
    # unread price: n2, n5 = 2
    assert store.count_signals(type="price", unread_only=True) == 2
    # unread AAPL: n3, n5 = 2
    assert store.count_signals(ticker="AAPL", unread_only=True) == 2
    # unread price AAPL: n5 = 1
    assert store.count_signals(type="price", ticker="AAPL", unread_only=True) == 1


def test_mark_all_read_leaves_no_unread(store):
    _seed(store)
    store.mark_all_read()
    # all 5 read: 0 unread
    assert store.count_signals(unread_only=True) == 0
    # total unchanged: 5
    assert store.count_signals() == 5


def test_clear_resets_count(store):
    _seed(store)
    store.clear()
    # all dropped: 0
    assert store.count_signals() == 0


def test_count_ignores_query_limit(store):
    for i in range(60):
        _add(store, f"n{i}", "price", "AAPL")
    # a default read is capped at 50
    assert len(store.query_signals()) == 50
    # 60 appended, limit ignored: 60
    assert store.count_signals() == 60
    # all 60 match both filters
    assert store.count_signals(type="price", ticker="AAPL") == 60


def test_count_is_bounded_by_row_cap(store):
    from backend.db.notification_log_store import MAX_NOTIFICATION_LOG_ROWS

    for i in range(MAX_NOTIFICATION_LOG_ROWS + 3):
        _add(store, f"n{i}", "price", "AAPL")
    # (cap + 3) appended, store hard-capped at cap
    assert store.count_signals() == MAX_NOTIFICATION_LOG_ROWS


# NOT SETTLED: ticker matching case is not stated; should ticker="aapl" count notifications stored as "AAPL"?
