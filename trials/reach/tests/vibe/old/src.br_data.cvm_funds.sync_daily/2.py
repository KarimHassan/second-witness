import email.message
import io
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

    def fake_open(self, fullurl, data=None, *args, **kwargs):
        url = fullurl if isinstance(fullurl, str) else fullurl.full_url
        urls.append(url)
        raise urllib.error.HTTPError(
            url, 404, "Not Found", email.message.Message(), io.BytesIO(b"")
        )

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_open)

    try:
        import requests
    except ImportError:
        pass
    else:
        def fake_send(self, request, **kwargs):
            urls.append(request.url)
            response = requests.Response()
            response.status_code = 404
            response.reason = "Not Found"
            response.url = request.url
            response.request = request
            response._content = b""
            response._content_consumed = True
            return response

        monkeypatch.setattr(requests.Session, "send", fake_send)

    try:
        import httpx
    except ImportError:
        pass
    else:
        def fake_httpx_send(self, request, **kwargs):
            urls.append(str(request.url))
            return httpx.Response(404, request=request, content=b"")

        monkeypatch.setattr(httpx.Client, "send", fake_httpx_send)

    def no_network(*args, **kwargs):
        raise AssertionError("unexpected real network access")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return urls


@pytest.fixture
def conn():
    connection = sqlite3.connect(":memory:")
    yield connection
    connection.close()


def split_urls(urls):
    monthly = [u for u in urls if "HIST" not in u.upper()]
    hist = [u for u in urls if "HIST" in u.upper()]
    return monthly, hist


def test_returns_int_when_nothing_is_published(conn, requested):
    result = sync_daily(conn, 2024, date(2024, 6, 15))

    assert isinstance(result, int)


def test_404_month_falls_back_to_hist_archive(conn, requested):
    sync_daily(conn, 2024, date(2024, 6, 15))
    monthly, hist = split_urls(requested)

    assert len(monthly) >= 1  # monthly reports are tried
    assert len(hist) >= 1  # every one 404s, so the HIST fallback is used


def test_hist_fallback_is_not_repeated_beyond_once_per_month(conn, requested):
    sync_daily(conn, 2024, date(2024, 6, 15))
    monthly, hist = split_urls(requested)

    # At most one fallback for each distinct month that returned 404.
    assert 1 <= len(hist) <= len(set(monthly))


def test_last_two_months_are_requested_again_on_second_run(conn, requested):
    today = date(2024, 6, 15)
    sync_daily(conn, 2023, today)
    first_monthly, _ = split_urls(requested)
    requested.clear()

    sync_daily(conn, 2023, today)
    second_monthly, _ = split_urls(requested)

    # "Last two months are always refreshed": 2 distinct monthly reports at least.
    assert len(set(second_monthly)) >= 2
    # A refresh asks for reports that the first run also covered.
    assert set(second_monthly) <= set(first_monthly)


# NOT SETTLED: the meaning of the returned int is not given; does it count rows stored, months fetched or files downloaded, and are refreshed data counted again?
# NOT SETTLED: "last two months" and "falls back once" are not defined; does the former include the current month, and is the yearly HIST archive tried once per month or once per year per run?
