import io

import pytest

from pypdf.generic._base import IndirectObject, PdfObject
from pypdf.generic._data_structures import read_object
from pypdf.generic._utils import StreamParsingBudget


class _DummyPdf:
    strict = False


def _read(data, pdf=None, forced_encoding=None, **kwargs):
    return read_object(io.BytesIO(data), pdf, forced_encoding, **kwargs)


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"0", 0),  # literal 0
        (b"123", 123),  # 1*100 + 2*10 + 3 = 123
        (b"-17", -17),  # -(1*10 + 7) = -17
        (b"+17", 17),  # +(1*10 + 7) = 17
    ],
)
def test_integer(data, expected):
    result = _read(data)
    assert isinstance(result, int)
    assert result == expected


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"3.25", 3.25),  # 3 + 25/100 = 3.25
        (b"-.002", -0.002),  # -(2/1000) = -0.002
        (b"4.", 4.0),  # 4 + 0 = 4.0
        (b"+12.5", 12.5),  # 12 + 5/10 = 12.5
    ],
)
def test_real_number(data, expected):
    result = _read(data)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"/Type", "/Type"),  # solidus plus the four name characters
        (b"/A#20B", "/A B"),  # #20 = 2*16 + 0 = 32 = space
        (b"/F#23", "/F#"),  # #23 = 2*16 + 3 = 35 = '#'
    ],
)
def test_name(data, expected):
    result = _read(data)
    assert isinstance(result, PdfObject)
    assert result == expected


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"(Hello)", "Hello"),  # characters between the parentheses
        (b"(a(b)c)", "a(b)c"),  # balanced inner parentheses are kept
        (b"(a\\(b)", "a(b"),  # \( is a literal '('
        (b"(a\\)b)", "a)b"),  # \) is a literal ')'
        (b"(a\\\\b)", "a\\b"),  # \\ is one backslash
        (b"(a\\nb)", "a\nb"),  # \n is line feed
        (b"(a\\tb)", "a\tb"),  # \t is horizontal tab
        (b"(\\101\\102)", "AB"),  # octal 101 = 65 = 'A', 102 = 66 = 'B'
        (b"(ab\\\ncd)", "abcd"),  # backslash-newline continues the line
    ],
)
def test_literal_string(data, expected):
    result = _read(data)
    assert isinstance(result, PdfObject)
    assert result == expected


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"<48656C6C6F>", "Hello"),  # 72, 101, 108, 108, 111
        (b"<48 65\n6c 6C 6f>", "Hello"),  # whitespace and case are ignored
        (b"<414>", "A@"),  # odd digit padded with 0: 0x41=65='A', 0x40=64='@'
    ],
)
def test_hex_string(data, expected):
    result = _read(data)
    assert isinstance(result, PdfObject)
    assert result == expected


def test_forced_encoding_codec_name():
    # octal 303 251 = bytes C3 A9, which is UTF-8 for U+00E9
    assert _read(b"(\\303\\251)", forced_encoding="utf-8") == "\u00e9"


def test_forced_encoding_mapping():
    # byte 65 -> 'x', byte 66 -> 'y'
    assert _read(b"(AB)", forced_encoding={65: "x", 66: "y"}) == "xy"


@pytest.mark.parametrize("data, expected", [(b"true", True), (b"false", False)])
def test_boolean(data, expected):
    result = _read(data)
    assert isinstance(result, PdfObject)
    assert result == expected


def test_null_is_consumed_as_one_object():
    stream = io.BytesIO(b"[null 7]")
    result = read_object(stream, None)
    assert len(result) == 2  # null and 7
    first = list.__getitem__(result, 0)
    assert isinstance(first, PdfObject)
    assert not isinstance(first, (int, float, str, bytes, list, dict))
    assert list.__getitem__(result, 1) == 7


def test_indirect_reference():
    pdf = _DummyPdf()
    result = _read(b"12 3 R", pdf=pdf)
    assert isinstance(result, IndirectObject)
    assert result == IndirectObject(12, 3, pdf)  # object 12, generation 3


def test_empty_array():
    result = _read(b"[]")
    assert isinstance(result, list)
    assert len(result) == 0


def test_array_of_mixed_objects():
    result = _read(b"[1 2.5 /N (s) [3 4]]")
    assert isinstance(result, list)
    assert len(result) == 5  # 1, 2.5, /N, (s), [3 4]
    assert result[0] == 1
    assert result[1] == pytest.approx(2.5)  # 2 + 5/10
    assert result[2] == "/N"
    assert result[3] == "s"
    assert list(result[4]) == [3, 4]


def test_array_of_indirect_references():
    pdf = _DummyPdf()
    result = _read(b"[1 0 R 2 0 R]", pdf=pdf)
    assert len(result) == 2  # six tokens form two references
    assert list.__getitem__(result, 0) == IndirectObject(1, 0, pdf)
    assert list.__getitem__(result, 1) == IndirectObject(2, 0, pdf)


def test_dictionary():
    result = _read(b"<< /Type /Page /Count 3 >>")
    assert isinstance(result, dict)
    assert len(result) == 2  # /Type and /Count
    assert result["/Type"] == "/Page"
    assert result["/Count"] == 3


def test_nested_dictionary_with_reference():
    pdf = _DummyPdf()
    result = _read(b"<</A <</B [1 2]>> /P 5 0 R>>", pdf=pdf)
    assert list(result["/A"]["/B"]) == [1, 2]
    assert dict.__getitem__(result, "/P") == IndirectObject(5, 0, pdf)


def test_stream_object_data():
    result = _read(b"<< /Length 5 >>\nstream\nhello\nendstream\n")
    assert isinstance(result, dict)
    assert result.get_data() == b"hello"  # 5 bytes, as /Length states


def test_comment_before_object_is_skipped():
    assert _read(b"% a comment\n42") == 42  # the comment is not an object


def test_successive_calls_read_successive_objects():
    stream = io.BytesIO(b"/First /Second")
    assert read_object(stream, None) == "/First"
    assert read_object(stream, None) == "/Second"


def test_reading_starts_at_current_position():
    stream = io.BytesIO(b"junk/Name")
    stream.seek(4)  # len(b"junk") = 4
    assert read_object(stream, None) == "/Name"


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"123456", 123456),
        (b"/Name", "/Name"),
        (b"(a long enough string)", "a long enough string"),
    ],
)
def test_budget_does_not_apply_to_scalars(data, expected):
    budget = StreamParsingBudget(remaining_budget=1)
    assert _read(data, parsing_budget=budget) == expected
    assert budget.remaining_budget == 1  # untouched: 1 - 0 = 1


def test_sufficient_budget_is_consumed_cumulatively():
    budget = StreamParsingBudget(remaining_budget=1_000_000)
    first = _read(b"[1 2 3]", parsing_budget=budget)
    after_first = budget.remaining_budget
    second = _read(b"[4 5 6]", parsing_budget=budget)
    assert list(first) == [1, 2, 3]
    assert list(second) == [4, 5, 6]
    assert after_first < 1_000_000
    assert budget.remaining_budget < after_first


@pytest.mark.parametrize(
    "data",
    [
        b"[" + b"1 " * 1000 + b"]",
        b"<<" + b"".join(b"/K%d 1 " % i for i in range(1000)) + b">>",
    ],
)
def test_tiny_budget_limits_containers(data):
    budget = StreamParsingBudget(remaining_budget=1)
    try:
        result = _read(data, parsing_budget=budget)
    except Exception:
        return
    assert len(result) < 1000  # 1000 entries cannot fit in a budget of 1


# NOT SETTLED: the unit of parsing_budget is unstated; does one unit count an element, a token or a byte, and do nested containers themselves cost one?
# NOT SETTLED: forced_encoding as list or dict has no stated meaning for unlisted bytes; what is the list indexed by, and what happens to a byte with no entry?
