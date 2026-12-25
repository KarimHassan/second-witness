import socket
import sqlite3
import time
import urllib.error
import urllib.request
from datetime import date

import pytest

from src.br_data.cvm_funds import sync_daily


@pytest.fixture
def requested(monkeypatch):
    """Answer every HTTP request with a 404 and record the requested URLs."""
    urls = []

    def no_network(*args, **kwargs):
        raise AssertionError("unintercepted network access")

    def urllib_404(self, fullurl, *args, **kwargs):
        url = getattr(fullurl, "full_url", fullurl)
        urls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", urllib_404)

    try:
        import requests
    except ImportError:
        pass
    else:
        def requests_404(self, request, **kwargs):
            urls.append(request.url)
            response = requests.Response()
            response.status_code = 404
            response.reason = "Not Found"
            response.url = request.url
            response.request = request
            response._content = b""
            response._content_consumed = True
            return response

        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", requests_404)

    try:
        import httpx
    except ImportError:
        pass
    else:
        def httpx_404(self, request, **kwargs):
            urls.append(str(request.url))
            return httpx.Response(404, request=request, content=b"")

        monkeypatch.setattr(httpx.Client, "send", httpx_404)

    return urls


@pytest.fixture
def conn():
    connection = sqlite3.connect(":memory:")
    yield connection
    connection.close()


def is_hist(url):
    return "HIST" in url.upper()


def test_returns_int(requested, conn):
    result = sync_daily(conn, 2026, date(2026, 3, 15))
    assert isinstance(result, int)


def test_404_month_falls_back_to_hist(requested, conn):
    sync_daily(conn, 2026, date(2026, 3, 15))
    assert any(not is_hist(url) for url in requested)
    assert any(is_hist(url) for url in requested)


def test_single_404_month_tries_that_years_hist_once(requested, conn):
    sync_daily(conn, 2026, date(2026, 1, 15))
    hist_2026 = [url for url in requested if is_hist(url) and "2026" in url]
    # January is the only month of 2026 so far: 1 month x 1 fallback = 1
    assert len(hist_2026) == 1


def test_last_two_months_are_requested_again_on_second_run(requested, conn):
    today = date(2026, 3, 15)
    sync_daily(conn, 2026, today)
    first = {url for url in requested if not is_hist(url)}
    requested.clear()
    sync_daily(conn, 2026, today)
    second = {url for url in requested if not is_hist(url)}
    # "last two months are always refreshed": at least 2 distinct monthly URLs
    assert len(first & second) >= 2


# NOT SETTLED: the returned int is not defined; does it count rows written, months fetched or something else?
# NOT SETTLED: "falls back to the yearly HIST archive once" could mean once per month or once per year per run; which is meant when several months of one year 404?
