import io
from pathlib import Path
from urllib.parse import urlparse

import pytest
import requests

from plasmapy.utils.data.downloader import Downloader

NAME = "example_data.txt"
LOCAL = b"local contents\n"
REMOTE = b"remote contents\n"


def make_response(request, status, content=b"", headers=None):
    response = requests.Response()
    response.status_code = status
    response.reason = "OK" if status == 200 else "Error"
    response.url = request.url
    response.request = request
    response.headers.update(headers or {})
    response.raw = io.BytesIO(content)
    response._content = content
    response._content_consumed = True
    response.encoding = "utf-8"
    return response


class FakeNetwork:
    """Intercepts every request made through `requests`."""

    def __init__(self):
        self.calls = []
        self.status = 200
        self.content = REMOTE
        self.headers = {}
        self.unreachable = False

    def send(self, request):
        self.calls.append(request)
        if self.unreachable:
            raise requests.ConnectionError("network unreachable")
        return make_response(request, self.status, self.content, self.headers)


@pytest.fixture(autouse=True)
def network(monkeypatch):
    fake = FakeNetwork()

    def send(adapter, request, **kwargs):
        return fake.send(request)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    return fake


def set_rate_limited(network):
    network.status = 403
    network.content = b'{"message": "API rate limit exceeded"}'
    network.headers = {
        "Content-Type": "application/json",
        "X-RateLimit-Limit": "60",
        "X-RateLimit-Remaining": "0",
        "X-RateLimit-Reset": "4102444800",
    }


def test_existing_file_returned_without_validation(tmp_path, network):
    (tmp_path / NAME).write_bytes(LOCAL)
    downloader = Downloader(directory=tmp_path, validate=False)
    network.calls.clear()

    result = downloader.get_file(NAME)

    assert isinstance(result, Path)
    assert result.resolve() == (tmp_path / NAME).resolve()  # directory / filename
    assert result.read_bytes() == LOCAL  # not overwritten
    assert network.calls == []  # no verification or download needed


def test_missing_file_is_downloaded(tmp_path, network):
    downloader = Downloader(directory=tmp_path, validate=False)

    result = downloader.get_file(NAME)

    assert isinstance(result, Path)
    assert result.resolve() == (tmp_path / NAME).resolve()  # directory / filename
    assert result.read_bytes() == REMOTE  # exactly what the server sent
    assert network.calls


def test_downloaded_file_is_reused(tmp_path, network):
    downloader = Downloader(directory=tmp_path, validate=False)
    first = downloader.get_file(NAME)
    network.calls.clear()
    network.content = b"changed remote contents\n"

    second = downloader.get_file(NAME)

    assert second == first
    assert second.read_bytes() == REMOTE  # first download is kept
    assert network.calls == []


@pytest.mark.parametrize(
    "filename",
    [
        "subdir/example_data.txt",
        "../example_data.txt",
        "/tmp/example_data.txt",
        "https://example.com/example_data.txt",
    ],
)
def test_path_or_url_is_rejected(tmp_path, filename):
    downloader = Downloader(directory=tmp_path, validate=False)

    with pytest.raises(ValueError):
        downloader.get_file(filename)


def test_file_found_nowhere_raises_value_error(tmp_path, network):
    downloader = Downloader(directory=tmp_path, validate=False)
    network.status = 404
    network.content = b"404: Not Found"

    with pytest.raises(ValueError):
        downloader.get_file(NAME)

    assert not (tmp_path / NAME).exists()  # error page not saved as data


def test_rate_limit_on_download_raises_http_error(tmp_path, network):
    downloader = Downloader(directory=tmp_path, validate=False)
    set_rate_limited(network)

    with pytest.raises(requests.HTTPError):
        downloader.get_file(NAME)

    assert not (tmp_path / NAME).exists()


def test_local_file_returned_when_api_unreachable(tmp_path, network):
    (tmp_path / NAME).write_bytes(LOCAL)
    network.unreachable = True
    downloader = Downloader(directory=tmp_path, validate=True)

    result = downloader.get_file(NAME)

    assert result.resolve() == (tmp_path / NAME).resolve()
    assert result.read_bytes() == LOCAL  # unverified, so left as is


def test_local_file_returned_when_rate_limited(tmp_path, network):
    (tmp_path / NAME).write_bytes(LOCAL)
    set_rate_limited(network)
    downloader = Downloader(directory=tmp_path, validate=True)

    result = downloader.get_file(NAME)

    assert result.resolve() == (tmp_path / NAME).resolve()
    assert result.read_bytes() == LOCAL  # unverified, so left as is


def test_local_file_not_in_repository_is_returned(tmp_path, network):
    (tmp_path / NAME).write_bytes(LOCAL)
    network.status = 404
    network.content = b'{"message": "Not Found"}'
    network.headers = {"Content-Type": "application/json"}
    downloader = Downloader(directory=tmp_path, validate=True)

    result = downloader.get_file(NAME)

    assert result.resolve() == (tmp_path / NAME).resolve()
    assert result.read_bytes() == LOCAL  # unverified, so left as is


def test_api_token_is_used_only_for_github(tmp_path, network):
    token = "dummy-token-for-testing"
    downloader = Downloader(directory=tmp_path, validate=False, api_token=token)

    downloader.get_file(NAME)

    authorized = [
        call
        for call in network.calls
        if token in call.headers.get("Authorization", "")
    ]
    assert authorized  # token is used for downloads
    for call in authorized:
        host = urlparse(call.url).hostname
        assert host in {"github.com", "api.github.com", "raw.githubusercontent.com"}


# LOOKS WRONG: the default directory is given as `/~//.plasmapy//downloads//`, I would expect `~/.plasmapy/downloads/`, because a leading slash makes `~` a folder under the filesystem root and the doubled slashes look like a markup error.
