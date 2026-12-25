import inspect
import socket

import numpy as np
import pytest

from backend.services.prices import backfill_symbol_history


@pytest.fixture(params=[ConnectionError, TimeoutError, RuntimeError, ValueError])
def offline(request, monkeypatch):
    """Make every outbound route fail, so each call below is a failing backfill."""

    def fail(*args, **kwargs):
        raise request.param("simulated failure: no network in tests")

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, fail)
    for name in ("create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, fail)

    # Some Yahoo clients use libcurl, which does not go through Python sockets.
    try:
        from curl_cffi import requests as curl_requests
    except ImportError:
        pass
    else:
        monkeypatch.setattr(curl_requests.Session, "request", fail)
        monkeypatch.setattr(curl_requests.AsyncSession, "request", fail)

    try:
        import yfinance
    except ImportError:
        pass
    else:
        monkeypatch.setattr(yfinance, "download", fail)
        monkeypatch.setattr(yfinance.Ticker, "history", fail)


def assert_zero_count(result):
    assert isinstance(result, (int, np.integer))
    assert result == 0  # documented: "0 on any failure"


def test_failure_returns_zero_with_default_arguments(offline):
    assert_zero_count(backfill_symbol_history("AAPL"))  # fetch fails -> 0


@pytest.mark.parametrize("symbol", ["MSFT", "BRK-B", "^GSPC", "EURUSD=X", "BTC-USD"])
def test_failure_returns_zero_for_various_yahoo_symbol_forms(offline, symbol):
    assert_zero_count(backfill_symbol_history(symbol))  # fetch fails -> 0


def test_failure_returns_zero_with_before_given(offline):
    assert_zero_count(backfill_symbol_history("AAPL", before="2024-01-02"))  # fetch fails -> 0


def test_repeated_failing_calls_each_return_zero(offline):
    first = backfill_symbol_history("AAPL")
    second = backfill_symbol_history("AAPL")
    assert_zero_count(first)  # failure -> 0
    assert_zero_count(second)  # same failure again -> 0


def test_lookback_and_before_are_keyword_only():
    parameters = inspect.signature(backfill_symbol_history).parameters
    assert parameters["lookback"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["before"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["before"].default is None  # signature: before=None


# NOT SETTLED: the meaning of the successful return value is unstated; does it count all closes fetched or only newly stored ones (so that an identical second run returns 0)?
