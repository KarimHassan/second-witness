import io

import pytest

from requests.utils import guess_filename


class Named:
    def __init__(self, name):
        self.name = name


@pytest.mark.parametrize(
    "filename",
    [
        "report.txt",
        "data.csv",
        "archive.tar.gz",
        "README",
    ],
)
def test_object_named_with_bare_filename(filename):
    # Expected: the name has no directory part, so the filename is the name itself.
    assert guess_filename(Named(filename)) == filename


def test_in_memory_stream_with_name():
    stream = io.BytesIO(b"abc")
    stream.name = "upload.bin"
    # Expected: the only filename the object carries is "upload.bin".
    assert guess_filename(stream) == "upload.bin"


@pytest.mark.parametrize(
    "obj",
    [
        object(),
        42,
        io.BytesIO(b"abc"),
        io.StringIO("abc"),
    ],
)
def test_object_without_any_name_gives_none(obj):
    # Expected: there is nothing to guess from, so the "no result" value is None.
    assert guess_filename(obj) is None


# NOT SETTLED: an object's name may be a full path such as "/tmp/a/report.txt", and should the result be that path or only "report.txt"?
# NOT SETTLED: a name may be a placeholder such as "<stdin>" rather than a real file, and should that be returned as is or give None?
