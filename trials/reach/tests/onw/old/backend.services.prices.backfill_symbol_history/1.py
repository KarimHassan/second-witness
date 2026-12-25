import socket

import pytest

from backend.services.prices import backfill_symbol_history

# Only the failure path is tested. The documentation names no data provider
# interface or storage interface, so a successful backfill, the storage key and
# idempotence of stored rows cannot be checked without guessing at internals.


def _refuse(*args, **kwargs):
    raise OSError("network disabled for this test")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Make every outbound request fail, so each call exercises the failure path."""
    monkeypatch.setattr(socket, "getaddrinfo", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse)

    # libcurl-based clients bypass Python sockets, so point them at a dead proxy.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                 "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)

    try:
        from curl_cffi import requests as curl_requests
    except ImportError:
        pass
    else:
        monkeypatch.setattr(curl_requests.Session, "request", _refuse)
        monkeypatch.setattr(curl_requests.AsyncSession, "request", _refuse)


def _assert_zero(result):
    assert type(result) is int
    assert result == 0  # "0 on any failure": no data reachable, so 0


def test_returns_zero_when_fetch_fails():
    _assert_zero(backfill_symbol_history("AAPL"))


def test_returns_zero_on_failure_with_explicit_before():
    _assert_zero(backfill_symbol_history("AAPL", before="2024-01-02"))


def test_repeated_failed_calls_each_return_zero():
    first = backfill_symbol_history("MSFT")
    second = backfill_symbol_history("MSFT")
    _assert_zero(first)   # failure -> 0
    _assert_zero(second)  # idempotent, and still a failure -> 0


# NOT SETTLED: the meaning of the returned count is not stated; on success, is it the number of closes fetched or only newly stored rows (so that an identical second run returns 0)?
# NOT SETTLED: the format and inclusivity of `before` are not stated; what date string is expected, and is a close on that date included?
