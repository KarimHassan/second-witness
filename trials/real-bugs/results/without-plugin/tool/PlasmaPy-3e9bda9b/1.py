import io
from urllib.parse import urlparse

import pytest
import requests
from requests.adapters import HTTPAdapter
from requests.structures import CaseInsensitiveDict

from plasmapy.utils.data.downloader import Downloader

NAME = "example_data.txt"
CONTENT = b"1.0 2.0 3.0\n"
TOKEN = "dummy-token-123"


def make_response(request, status, body=b"", headers=None):
    response = requests.Response()
    response.status_code = status
    response.raw = io.BytesIO(body)
    response.headers = CaseInsensitiveDict(headers or {})
    response.url = request.url
    response.request = request
    response.reason = "OK" if status == 200 else "Error"
    return response


def install_transport(monkeypatch, handler):
    """Replace the HTTP transport used by requests; record every request."""
    sent = []

    def fake_send(adapter, request, **kwargs):
        sent.append(request)
        return handler(request)

    monkeypatch.setattr(HTTPAdapter, "send", fake_send)
    return sent


def unreachable(request):
    raise requests.ConnectionError("network disabled in tests")


def carries_token(request):
    return TOKEN in request.url or any(
        TOKEN in str(value) for value in request.headers.values()
    )


def is_github_host(url):
    host = urlparse(url).hostname
    return any(
        host == domain or host.endswith("." + domain)
        for domain in ("github.com", "githubusercontent.com")
    )


def test_local_file_is_returned_without_requests_when_not_validating(
    tmp_path, monkeypatch
):
    sent = install_transport(monkeypatch, unreachable)
    (tmp_path / NAME).write_bytes(CONTENT)

    result = Downloader(directory=tmp_path, validate=False).get_file(NAME)

    # expected path = directory / filename
    assert result == tmp_path / NAME
    # expected contents = the 12 bytes written above, unchanged
    assert result.read_bytes() == CONTENT
    # no verification and no download, so 0 requests
    assert len(sent) == 0


@pytest.mark.parametrize("validate", [True, False])
def test_local_file_is_returned_when_github_is_unreachable(
    tmp_path, monkeypatch, validate
):
    install_transport(monkeypatch, unreachable)
    (tmp_path / NAME).write_bytes(CONTENT)

    result = Downloader(directory=tmp_path, validate=validate).get_file(NAME)

    # unverifiable local file is used as is: directory / filename
    assert result == tmp_path / NAME
    # contents unchanged
    assert result.read_bytes() == CONTENT


def test_missing_file_is_downloaded_into_directory(tmp_path, monkeypatch):
    sent = install_transport(
        monkeypatch, lambda request: make_response(request, 200, CONTENT)
    )

    result = Downloader(directory=tmp_path, validate=False).get_file(NAME)

    # expected path = directory / filename
    assert result == tmp_path / NAME
    # expected contents = bytes served by the fake repository
    assert result.read_bytes() == CONTENT
    # a file absent locally needs at least 1 request
    assert len(sent) >= 1


def test_downloaded_file_is_reused_on_second_call(tmp_path, monkeypatch):
    sent = install_transport(
        monkeypatch, lambda request: make_response(request, 200, CONTENT)
    )
    downloader = Downloader(directory=tmp_path, validate=False)

    first = downloader.get_file(NAME)
    count_after_first = len(sent)
    second = downloader.get_file(NAME)

    # both calls refer to directory / filename
    assert first == second == tmp_path / NAME
    # second call finds it locally: count + 0 new requests
    assert len(sent) == count_after_first


@pytest.mark.parametrize(
    "filename",
    [
        "subdir/example_data.txt",
        "../example_data.txt",
        "/tmp/example_data.txt",
        "https://example.com/example_data.txt",
    ],
)
def test_path_or_url_raises_value_error(tmp_path, monkeypatch, filename):
    install_transport(
        monkeypatch, lambda request: make_response(request, 200, CONTENT)
    )
    downloader = Downloader(directory=tmp_path, validate=False)

    # not a plain filename, so ValueError
    with pytest.raises(ValueError):
        downloader.get_file(filename)


def test_file_found_nowhere_raises_value_error(tmp_path, monkeypatch):
    install_transport(
        monkeypatch,
        lambda request: make_response(request, 404, b"404: Not Found"),
    )
    downloader = Downloader(directory=tmp_path, validate=False)

    # absent locally and on the repository, so ValueError
    with pytest.raises(ValueError):
        downloader.get_file(NAME)

    # the error page must not be left behind as the resource file
    assert not (tmp_path / NAME).exists()


def test_rate_limited_download_raises_http_error(tmp_path, monkeypatch):
    install_transport(
        monkeypatch,
        lambda request: make_response(
            request,
            403,
            b'{"message": "API rate limit exceeded"}',
            {"X-RateLimit-Remaining": "0"},
        ),
    )
    downloader = Downloader(directory=tmp_path, validate=False)

    # GitHub returned an error (rate limit), so requests.HTTPError
    with pytest.raises(requests.HTTPError):
        downloader.get_file(NAME)


def test_token_is_used_for_github_download(tmp_path, monkeypatch):
    sent = install_transport(
        monkeypatch, lambda request: make_response(request, 200, CONTENT)
    )

    Downloader(directory=tmp_path, validate=False, api_token=TOKEN).get_file(NAME)

    # the token is used for downloads: at least 1 request carries it
    assert any(carries_token(request) for request in sent)
    # it goes to no non-GitHub host: every carrier is a GitHub host
    assert all(
        is_github_host(request.url) for request in sent if carries_token(request)
    )


def test_token_is_not_forwarded_on_redirect_to_other_host(tmp_path, monkeypatch):
    def handler(request):
        if is_github_host(request.url):
            return make_response(
                request, 302, headers={"Location": "https://example.com/data"}
            )
        return make_response(request, 200, CONTENT)

    sent = install_transport(monkeypatch, handler)
    downloader = Downloader(directory=tmp_path, validate=False, api_token=TOKEN)

    try:
        downloader.get_file(NAME)
    except (ValueError, requests.HTTPError):
        pass  # refusing the redirect is acceptable; only leakage is tested

    # number of non-GitHub requests carrying the token = 0
    assert not any(
        carries_token(request)
        for request in sent
        if not is_github_host(request.url)
    )


# LOOKS WRONG: "Files are not verified if ... its rate limit has been exceeded" vs. HTTPError "such as when a rate limit has been exceeded", I would expect the docs to say which operations continue unverified and which raise, because as written they can conflict for a download with validate=True.
