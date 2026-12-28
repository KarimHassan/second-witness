import io
import os

import pytest

from requests.utils import guess_filename


class Named:
    def __init__(self, name):
        self.name = name


@pytest.mark.parametrize(
    "filename",
    [
        "report.csv",
        "archive.tar.gz",
        "README",
        "my data file.txt",
        "résumé.pdf",
    ],
)
def test_bare_name_is_returned_unchanged(filename):
    # There is no directory part, so the filename is the whole name.
    assert guess_filename(Named(filename)) == filename


@pytest.mark.parametrize(
    "parts, expected",
    [
        (("data", "report.csv"), "report.csv"),  # last of 2 components
        (("home", "user", "results", "run1.json"), "run1.json"),  # last of 4
        (("dir.with.dots", "README"), "README"),  # last of 2
    ],
)
def test_relative_path_gives_final_component(parts, expected):
    assert guess_filename(Named(os.path.join(*parts))) == expected


def test_absolute_path_gives_final_component():
    path = os.path.join(os.sep, "srv", "uploads", "image.png")
    # The final component of <sep>srv<sep>uploads<sep>image.png is image.png.
    assert guess_filename(Named(path)) == "image.png"


def test_file_like_object_with_name():
    stream = io.BytesIO(b"abc")
    stream.name = os.path.join("tmp", "payload.bin")
    # The final component of tmp<sep>payload.bin is payload.bin.
    assert guess_filename(stream) == "payload.bin"


def test_guessing_does_not_consume_the_stream():
    stream = io.BytesIO(b"abc")
    stream.name = "payload.bin"
    guess_filename(stream)
    # No bytes should have been read, so the position stays at 0.
    assert stream.tell() == 0


def test_result_is_str_for_str_name():
    # The signature promises str or None, and a name is available here.
    assert isinstance(guess_filename(Named("notes.txt")), str)


@pytest.mark.parametrize(
    "obj",
    [
        object(),
        io.BytesIO(b"abc"),
        io.StringIO("abc"),
        42,
        None,
    ],
)
def test_object_without_a_name_gives_none(obj):
    # None of these carries any filename information.
    assert guess_filename(obj) is None


def test_non_string_numeric_name_gives_none():
    # An integer name is like a file descriptor, not a filename.
    assert guess_filename(Named(3)) is None


# NOT SETTLED: placeholder names such as "<stdin>" on standard streams, should these return None or the placeholder text?
# NOT SETTLED: a bytes value in obj.name, should it be decoded to str, returned as bytes despite the str | None annotation, or give None?
