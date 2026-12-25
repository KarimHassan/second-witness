import socket

import pytest

from backend.services.prices import backfill_symbol_history


def _offline(*args, **kwargs):
    raise ConnectionError("network disabled for this test")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Make every fetch fail, which is the documented 'any failure' case."""
    monkeypatch.setattr(socket, "getaddrinfo", _offline)
    monkeypatch.setattr(socket, "create_connection", _offline)
    monkeypatch.setattr(socket.socket, "connect", _offline)
    monkeypatch.setattr(socket.socket, "connect_ex", _offline)

    # Some clients do their networking outside Python's socket module.
    try:
        import curl_cffi.requests as curl_requests
    except ImportError:
        pass
    else:
        monkeypatch.setattr(curl_requests.Session, "request", _offline)
        monkeypatch.setattr(curl_requests.AsyncSession, "request", _offline)

    try:
        import yfinance
    except ImportError:
        pass
    else:
        monkeypatch.setattr(yfinance, "download", _offline)
        monkeypatch.setattr(yfinance.Ticker, "history", _offline)


def test_fetch_failure_returns_zero():
    result = backfill_symbol_history("AAPL")
    # Fetch cannot succeed, and "0 on any failure" -> 0
    assert result == 0
    assert type(result) is int


def test_fetch_failure_with_before_returns_zero():
    result = backfill_symbol_history("AAPL", before="2020-01-02")
    # Fetch cannot succeed -> 0
    assert result == 0
    assert type(result) is int


def test_fetch_failure_with_explicit_lookback_returns_zero():
    result = backfill_symbol_history("MSFT", lookback="1y")
    # Fetch cannot succeed -> 0
    assert result == 0
    assert type(result) is int


def test_repeated_failures_keep_returning_zero():
    results = [backfill_symbol_history("AAPL") for _ in range(3)]
    # Three failed calls, each 0 -> [0, 0, 0]
    assert results == [0, 0, 0]


def test_lookback_and_before_are_keyword_only():
    # The signature has `*` after `symbol`, so a second positional argument is rejected
    with pytest.raises(TypeError):
        backfill_symbol_history("AAPL", "1y")


# NOT SETTLED: the meaning of the returned count is not stated: on an idempotent re-run, should it be the number of closes fetched and written again, or only the number newly stored (possibly 0)?
# NOT SETTLED: `before` is undocumented: is it an exclusive or inclusive upper date bound, and is `lookback` measured back from it or from today?
