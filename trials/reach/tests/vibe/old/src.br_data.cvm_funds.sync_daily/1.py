import io
import re
import socket
import sqlite3
import urllib.error
import urllib.request
import urllib.response
import zipfile
from datetime import date
from email.message import Message

import pytest

from src.br_data.cvm_funds import sync_daily


def _csv_for(month):
    header = (
        "TP_FUNDO;CNPJ_FUNDO;DT_COMPTC;VL_TOTAL;VL_QUOTA;"
        "VL_PATRIM_LIQ;CAPTC_DIA;RESG_DIA;NR_COTST\n"
    )
    row = (
        f"FI;00.017.024/0001-53;{month[:4]}-{month[4:]}-05;1000.00;"
        "1.234500000000;1000.00;0.00;0.00;10\n"
    )
    return (header + row).encode("latin-1")


def _zip_of(months):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for month in months:
            zf.writestr(f"inf_diario_fi_{month}.csv", _csv_for(month))
    return buf.getvalue()


class FakeCVM:
    def __init__(self):
        self.urls = []
        self.missing_months = set()
        self.hist_missing = False

    def respond(self, url):
        self.urls.append(url)
        name = url.split("?")[0].rsplit("/", 1)[-1]
        monthly = re.search(r"(20\d{2}(?:0[1-9]|1[0-2]))(?!\d)", name)
        if "HIST" in url.upper():
            year = re.search(r"20\d{2}", name)
            if self.hist_missing or year is None:
                return 404, b""
            return 200, _zip_of([f"{year.group()}{m:02d}" for m in range(1, 13)])
        if monthly is None or monthly.group(1) in self.missing_months:
            return 404, b""
        return 200, _zip_of([monthly.group(1)])

    def monthly(self):
        found = []
        for url in self.urls:
            if "HIST" in url.upper():
                continue
            name = url.split("?")[0].rsplit("/", 1)[-1]
            match = re.search(r"(20\d{2}(?:0[1-9]|1[0-2]))(?!\d)", name)
            if match:
                found.append(match.group(1))
        return found

    def hist(self):
        return [u for u in self.urls if "HIST" in u.upper()]


@pytest.fixture
def cvm(monkeypatch):
    fake = FakeCVM()

    def no_network(*args, **kwargs):
        raise AssertionError("real network access attempted")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    def urllib_open(opener, fullurl, data=None, timeout=None):
        url = fullurl if isinstance(fullurl, str) else fullurl.full_url
        status, body = fake.respond(url)
        if status != 200:
            raise urllib.error.HTTPError(url, status, "Not Found", Message(), io.BytesIO())
        return urllib.response.addinfourl(io.BytesIO(body), Message(), url, status)

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", urllib_open)

    try:
        import requests
    except ImportError:
        pass
    else:
        def requests_send(adapter, request, **kwargs):
            response = requests.Response()
            response.status_code, body = fake.respond(request.url)
            response.raw = io.BytesIO(body)
            response.url = request.url
            response.request = request
            return response

        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", requests_send)

    try:
        import httpx
    except ImportError:
        pass
    else:
        def httpx_handle(transport, request):
            status, body = fake.respond(str(request.url))
            return httpx.Response(status, content=body, request=request)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", httpx_handle)

    return fake


@pytest.fixture
def conn():
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    yield connection
    connection.close()


def test_first_sync_requests_every_month_from_start_year(cvm, conn):
    result = sync_daily(conn, 2023, date(2023, 6, 15))

    assert isinstance(result, int)
    # January of start_year through today's month: 01..06
    assert set(cvm.monthly()) == {"202301", "202302", "202303", "202304", "202305", "202306"}


def test_no_hist_request_when_no_month_is_missing(cvm, conn):
    sync_daily(conn, 2023, date(2023, 6, 15))

    # no monthly 404, so no fallback: 0 HIST requests
    assert cvm.hist() == []


def test_second_sync_refreshes_only_last_two_months(cvm, conn):
    sync_daily(conn, 2023, date(2023, 6, 15))
    cvm.urls.clear()

    sync_daily(conn, 2023, date(2023, 6, 15))

    # last two months at 2023-06: 05 and 06; 01..04 are older and done
    assert set(cvm.monthly()) == {"202305", "202306"}


def test_last_two_months_span_year_boundary(cvm, conn):
    sync_daily(conn, 2022, date(2023, 1, 10))
    cvm.urls.clear()

    sync_daily(conn, 2022, date(2023, 1, 10))

    # last two months at 2023-01: 2022-12 and 2023-01
    assert set(cvm.monthly()) == {"202212", "202301"}


def test_recent_months_are_not_recorded_done_until_they_age(cvm, conn):
    sync_daily(conn, 2023, date(2023, 6, 15))
    cvm.urls.clear()

    sync_daily(conn, 2023, date(2023, 8, 15))

    # 05 and 06 were recent in the first run, so were not done; 07 is new or
    # recent; 08 is recent. 01..04 were already done.
    assert set(cvm.monthly()) == {"202305", "202306", "202307", "202308"}

    cvm.urls.clear()
    sync_daily(conn, 2023, date(2023, 8, 15))

    # 05 and 06 are now older than the last two (07, 08) and done
    assert set(cvm.monthly()) == {"202307", "202308"}


def test_missing_month_falls_back_to_that_years_hist_archive_once(cvm, conn):
    cvm.missing_months = {"201902"}

    sync_daily(conn, 2019, date(2019, 6, 15))

    # one 404 month -> exactly 1 HIST request, for year 2019
    assert len(cvm.hist()) == 1
    assert "2019" in cvm.hist()[0].rsplit("/", 1)[-1]


def test_missing_hist_archive_is_tried_only_once(cvm, conn):
    cvm.missing_months = {"201902"}
    cvm.hist_missing = True

    sync_daily(conn, 2019, date(2019, 6, 15))

    # one 404 month, HIST also 404: 1 attempt, no retry
    assert len(cvm.hist()) == 1


# LOOKS WRONG: only the last two months are treated as revisable; I would expect a longer window, because as I recall CVM's dataset notes, M-2 through M-11 are also republished (weekly) with resubmissions, so months recorded as done may go stale.

# NOT SETTLED: the returned int is not defined; does it count rows written, months fetched, or files downloaded, and are refreshed rows counted again?
# NOT SETTLED: "falls back to the yearly HIST archive once" with several missing months in one year; is the archive requested once per missing month or once per year per run?
