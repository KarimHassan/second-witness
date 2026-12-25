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
    s = NotificationLogStore(engine=engine)
    s.clear()
    yield s
    engine.dispose()


def _add(store, n, type_="price", ticker="AAPL", prefix="a"):
    for i in range(n):
        store.append({"id": f"{prefix}-{i}", "type": type_, "ticker": ticker})


def _mixed(store):
    _add(store, 2, type_="price", ticker="AAPL", prefix="pa")
    _add(store, 3, type_="price", ticker="MSFT", prefix="pm")
    _add(store, 4, type_="news", ticker="AAPL", prefix="na")
    _add(store, 5, type_="news", ticker="MSFT", prefix="nm")


def test_empty_store_counts_zero(store):
    # no rows appended -> 0
    assert store.count_signals() == 0


def test_counts_all_without_filters(store):
    _mixed(store)
    # 2 + 3 + 4 + 5 = 14
    assert store.count_signals() == 14


def test_filters_by_type(store):
    _mixed(store)
    # price: 2 + 3 = 5
    assert store.count_signals(type="price") == 5
    # news: 4 + 5 = 9
    assert store.count_signals(type="news") == 9


def test_filters_by_ticker(store):
    _mixed(store)
    # AAPL: 2 + 4 = 6
    assert store.count_signals(ticker="AAPL") == 6
    # MSFT: 3 + 5 = 8
    assert store.count_signals(ticker="MSFT") == 8


def test_combines_type_and_ticker(store):
    _mixed(store)
    # news and MSFT: the 5 rows of that group
    assert store.count_signals(type="news", ticker="MSFT") == 5


def test_unmatched_filter_counts_zero(store):
    _mixed(store)
    # no row has ticker TSLA -> 0
    assert store.count_signals(ticker="TSLA") == 0


def test_new_notifications_are_unread(store):
    _add(store, 3)
    # 3 appended, none marked read -> 3
    assert store.count_signals(unread_only=True) == 3


def test_unread_only_excludes_read_rows(store):
    _add(store, 4, prefix="old")
    store.mark_all_read()
    _add(store, 3, prefix="new")
    # unread: only the 3 appended after mark_all_read
    assert store.count_signals(unread_only=True) == 3
    # all: 4 + 3 = 7
    assert store.count_signals() == 7


def test_unread_combines_with_type_and_ticker(store):
    _mixed(store)
    store.mark_all_read()
    _add(store, 2, type_="news", ticker="AAPL", prefix="fresh-na")
    _add(store, 1, type_="price", ticker="AAPL", prefix="fresh-pa")
    # unread news AAPL: the 2 fresh rows
    assert store.count_signals(type="news", ticker="AAPL", unread_only=True) == 2
    # unread AAPL: 2 + 1 = 3
    assert store.count_signals(ticker="AAPL", unread_only=True) == 3


def test_ignores_query_limit(store):
    cap = getattr(store_module, "MAX_NOTIFICATION_LOG_ROWS", None)
    if cap is not None and cap < 60:
        pytest.skip("row cap is below the number of rows needed")
    _add(store, 60)
    # a capped read returns 5 of the rows
    assert len(store.query_signals(limit=5)) == 5
    # the count covers all 60, above the default read limit of 50
    assert store.count_signals() == 60


def test_count_respects_hard_cap(store):
    cap = getattr(store_module, "MAX_NOTIFICATION_LOG_ROWS", None)
    if cap is None:
        pytest.skip("row cap constant is not exposed by the module")
    _add(store, cap + 3)
    # cap + 3 appended, store holds at most cap rows -> cap
    assert store.count_signals() == cap


def test_clear_resets_count(store):
    _mixed(store)
    store.clear()
    # every row dropped -> 0
    assert store.count_signals() == 0


# NOT SETTLED: ticker matching by letter case is not defined; should ticker="aapl" count notifications stored as "AAPL"?
