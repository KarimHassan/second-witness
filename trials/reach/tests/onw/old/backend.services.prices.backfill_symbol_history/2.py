import inspect
import socket
import sqlite3

import numpy as np
import pytest

from backend.services.prices import backfill_symbol_history


@pytest.fixture(autouse=True)
def no_io(monkeypatch):
    """Make every usual route to the network or a database fail."""

    def refuse(*args, **kwargs):
        raise ConnectionError("I/O disabled for this test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(sqlite3, "connect", refuse)

    # Clients that can bypass Python sockets or pool connections.
    try:
        import curl_cffi
        from curl_cffi import requests as curl_requests
    except ImportError:
        pass
    else:
        monkeypatch.setattr(curl_cffi.Curl, "perform", refuse)
        monkeypatch.setattr(curl_requests.Session, "request", refuse)
        monkeypatch.setattr(curl_requests.AsyncSession, "request", refuse)

    try:
        import requests
    except ImportError:
        pass
    else:
        monkeypatch.setattr(requests.Session, "request", refuse)

    try:
        import httpx
    except ImportError:
        pass
    else:
        monkeypatch.setattr(httpx.Client, "send", refuse)
        monkeypatch.setattr(httpx.AsyncClient, "send", refuse)

    try:
        from sqlalchemy.engine import Engine
    except ImportError:
        pass
    else:
        monkeypatch.setattr(Engine, "connect", refuse)
        monkeypatch.setattr(Engine, "raw_connection", refuse)


def assert_zero_int(result):
    assert isinstance(result, (int, np.integer))
    assert not isinstance(result, bool)
    # "0 on any failure": nothing can be fetched or stored, so the result is 0
    assert result == 0


@pytest.mark.parametrize("symbol", ["AAPL", "BRK-B", "^GSPC", "EURUSD=X", "VOD.L"])
def test_io_failure_returns_zero_for_yahoo_symbol_shapes(symbol):
    # fetch/store fails -> 0
    assert_zero_int(backfill_symbol_history(symbol))


def test_io_failure_with_explicit_lookback_returns_zero():
    # fetch/store fails -> 0
    assert_zero_int(backfill_symbol_history("AAPL", lookback="1y"))


def test_io_failure_with_before_returns_zero():
    # fetch/store fails -> 0
    assert_zero_int(backfill_symbol_history("AAPL", before="2024-01-02"))


def test_repeated_failed_calls_each_return_zero():
    results = [backfill_symbol_history("AAPL") for _ in range(2)]
    # two failed calls -> [0, 0]
    np.testing.assert_array_equal(results, [0, 0])


def test_lookback_and_before_are_keyword_only():
    parameters = inspect.signature(backfill_symbol_history).parameters
    assert parameters["lookback"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["before"].kind is inspect.Parameter.KEYWORD_ONLY


def test_before_defaults_to_none():
    parameters = inspect.signature(backfill_symbol_history).parameters
    assert parameters["before"].default is None


# NOT SETTLED: the meaning of a successful return value; is it the number of closes fetched and upserted, or only of newly inserted rows (so that an identical second call returns 0)?
# NOT SETTLED: the meaning of `before`; what string format does it take, and is a close dated exactly `before` included?
