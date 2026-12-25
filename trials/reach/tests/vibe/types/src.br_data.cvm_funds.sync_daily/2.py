import io
import re
import socket
import sqlite3
import time
import urllib.error
import urllib.request
import urllib.response
import zipfile
from datetime import date
from email.message import Message

import pytest

from src.br_data.cvm_funds import sync_daily

try:
    import requests
except ImportError:
    requests = None

try:
    import httpx
except ImportError:
    httpx = None


def _csv(month, historical):
    day = f"{month[:4]}-{month[4:]}-02"
    if historical:
        header = "TP_FUNDO;CNPJ_FUNDO;DT_COMPTC;VL_TOTAL;VL_QUOTA;VL_PATRIM_LIQ;CAPTC_DIA;RESG_DIA;NR_COTST"
        row = f"FI;00.000.000/0001-91;{day};1000.00;1.500000;900.00;10.00;5.00;3"
    else:
        header = "TP_FUNDO_CLASSE;CNPJ_FUNDO_CLASSE;ID_SUBCLASSE;DT_COMPTC;VL_TOTAL;VL_QUOTA;VL_PATRIM_LIQ;CAPTC_DIA;RESG_DIA;NR_COTST"
        row = f"FI;00.000.000/0001-91;;{day};1000.00;1.500000;900.00;10.00;5.00;3"
    return (header + "\n" + row + "\n").encode("latin-1")


def _zip(months, historical):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for month in months:
            zf.writestr(f"inf_diario_fi_{month}.csv", _csv(month, historical))
    return buf.getvalue()


class FakeCVM:
    def __init__(self):
        self.monthly = []
        self.yearly = []
        self.missing = set()

    def serve(self, url, method="GET"):
        name = url.split("?")[0].rsplit("/", 1)[-1]
        month = re.search(r"(?<!\d)(\d{6})(?!\d)", name)
        year = re.search(r"(?<!\d)(\d{4})(?!\d)", name)
        if month:
            key = month.group(1)
            if method.upper() != "HEAD":
                self.monthly.append(key)
            if key in self.missing:
                return 404, b""
            return 200, _zip([key], historical=False)
        if year and "HIST" in url.upper():
            key = year.group(1)
            if method.upper() != "HEAD":
                self.yearly.append(key)
            months = [f"{key}{m:02d}" for m in range(1, 13)]
            return 200, _zip(months, historical=True)
        return 404, b""

    def clear(self):
        self.monthly.clear()
        self.yearly.clear()


@pytest.fixture
def cvm(monkeypatch):
    fake = FakeCVM()

    def no_network(*args, **kwargs):
        raise AssertionError("real network access attempted")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(time, "sleep", lambda *_: None)

    def open_url(self, fullurl, data=None, *args, **kwargs):
        if isinstance(fullurl, str):
            url, method = fullurl, "GET"
        else:
            url, method = fullurl.full_url, fullurl.get_method()
        status, body = fake.serve(url, method)
        if status != 200:
            raise urllib.error.HTTPError(url, status, "Not Found", Message(), io.BytesIO(body))
        return urllib.response.addinfourl(io.BytesIO(body), Message(), url, status)

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", open_url)

    if requests is not None:
        def session_request(self, method, url, *args, **kwargs):
            status, body = fake.serve(url, method)
            response = requests.Response()
            response.status_code = status
            response.url = url
            response.reason = "OK" if status == 200 else "Not Found"
            response._content = body
            response._content_consumed = True
            response.raw = io.BytesIO(body)
            return response

        monkeypatch.setattr(requests.sessions.Session, "request", session_request)

    if httpx is not None:
        def client_send(self, request, *args, **kwargs):
            status, body = fake.serve(str(request.url), request.method)
            return httpx.Response(status, content=body, request=request)

        monkeypatch.setattr(httpx.Client, "send", client_send)

    return fake


@pytest.fixture
def conn():
    connection = sqlite3.connect(":memory:")
    yield connection
    connection.close()


def test_returns_an_int(cvm, conn):
    result = sync_daily(conn, 2026, date(2026, 3, 15))
    # Only the annotated type is documented, not what is counted.
    assert isinstance(result, int)


def test_first_sync_fetches_every_month_from_start_year_to_today(cvm, conn):
    sync_daily(conn, 2025, date(2026, 3, 15))
    # 12 months of 2025 + Jan..Mar 2026 = 15 months
    expected = {f"2025{m:02d}" for m in range(1, 13)} | {"202601", "202602", "202603"}
    assert set(cvm.monthly) == expected


def test_no_hist_request_when_every_month_is_available(cvm, conn):
    sync_daily(conn, 2025, date(2026, 3, 15))
    # zero months return 404, so zero fallbacks
    assert cvm.yearly == []


def test_second_sync_refreshes_only_last_two_months(cvm, conn):
    sync_daily(conn, 2025, date(2026, 3, 15))
    cvm.clear()
    sync_daily(conn, 2025, date(2026, 3, 15))
    # 15 months - 13 older ones recorded as done = Feb and Mar 2026
    assert set(cvm.monthly) == {"202602", "202603"}


def test_last_two_months_span_a_year_boundary(cvm, conn):
    sync_daily(conn, 2025, date(2026, 1, 10))
    cvm.clear()
    sync_daily(conn, 2025, date(2026, 1, 10))
    # current month 2026-01 and the month before it, 2025-12
    assert set(cvm.monthly) == {"202512", "202601"}


def test_recent_months_are_not_recorded_as_done(cvm, conn):
    sync_daily(conn, 2026, date(2026, 3, 15))
    cvm.clear()
    sync_daily(conn, 2026, date(2026, 5, 10))
    # first run records only Jan as done; Jan..May minus Jan = Feb..May
    assert set(cvm.monthly) == {"202602", "202603", "202604", "202605"}


def test_missing_month_falls_back_to_yearly_hist_once(cvm, conn):
    cvm.missing = {"202501"}
    sync_daily(conn, 2025, date(2025, 4, 15))
    # one month returns 404, so one request for the 2025 HIST archive
    assert cvm.yearly == ["2025"]


def test_missing_month_does_not_stop_later_months(cvm, conn):
    cvm.missing = {"202501"}
    sync_daily(conn, 2025, date(2025, 4, 15))
    # Jan..Apr 2025 = 4 months, all attempted
    assert set(cvm.monthly) == {"202501", "202502", "202503", "202504"}


# NOT SETTLED: the returned int has no stated meaning; does it count rows written, months fetched, or something else?
# NOT SETTLED: "falls back to the yearly HIST archive once" with several missing months in one year; is the archive downloaded once per year or once per missing month?
