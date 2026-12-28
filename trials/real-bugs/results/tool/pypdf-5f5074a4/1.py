import io

import pytest

from pypdf.generic._base import IndirectObject, PdfObject
from pypdf.generic._data_structures import read_object
from pypdf.generic._utils import StreamParsingBudget


class DummyPdf:
    strict = False


def parse(data, pdf=None, forced_encoding=None, **kwargs):
    return read_object(io.BytesIO(data), pdf, forced_encoding, **kwargs)


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"123 ", 123),
        (b"-98 ", -98),
        (b"+17 ", 17),  # a leading plus sign does not change the value
        (b"0 ", 0),
    ],
)
def test_integer(data, expected):
    result = parse(data)
    assert isinstance(result, PdfObject)
    assert isinstance(result, int)
    assert result == expected


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"3.5 ", 3.5),  # 3 + 5/10
        (b"-.002 ", -0.002),  # -2/1000
        (b"4. ", 4.0),  # 4 + 0
        (b"-3.62 ", -3.62),  # -(3 + 62/100)
    ],
)
def test_real_number(data, expected):
    result = parse(data)
    assert isinstance(result, PdfObject)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"/Type ", "/Type"),
        (b"/A#20B ", "/A B"),  # #20 = 2*16 + 0 = 32 = space
        (b"/paired#28#29 ", "/paired()"),  # 0x28 = "(", 0x29 = ")"
    ],
)
def test_name(data, expected):
    result = parse(data)
    assert isinstance(result, PdfObject)
    assert result == expected


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"(Hello) ", "Hello"),
        (b"(a (nested) pair) ", "a (nested) pair"),
        (rb"(a\(b) ", "a(b"),
        (rb"(a\)b) ", "a)b"),
        (rb"(a\\b) ", "a\\b"),
        (rb"(a\nb) ", "a\nb"),
        (rb"(\101) ", "A"),  # 1*64 + 0*8 + 1 = 65 = "A"
        (b"(ab\\\ncd) ", "abcd"),  # backslash-newline is a line continuation
        (b"<48656C6C6F> ", "Hello"),  # 0x48 0x65 0x6C 0x6C 0x6F
        (b"<48 65 6c 6C 6f> ", "Hello"),  # white space and case are ignored
        (b"<414> ", "A@"),  # missing final digit is 0: 0x41, 0x40
    ],
)
def test_string(data, expected):
    result = parse(data)
    assert isinstance(result, PdfObject)
    assert result == expected


def test_forced_encoding_by_codec_name():
    # 0xC3 0xA9 is the UTF-8 form of U+00E9
    result = parse(b"(\xc3\xa9) ", forced_encoding="utf-8")
    assert result == "\u00e9"


@pytest.mark.parametrize("data, expected", [(b"true ", True), (b"false ", False)])
def test_boolean(data, expected):
    result = parse(data)
    assert isinstance(result, PdfObject)
    assert result == expected


def test_null_is_consumed_as_one_object():
    stream = io.BytesIO(b"null")
    result = read_object(stream, None)
    assert isinstance(result, PdfObject)
    assert stream.tell() == 4  # len("null") = 4


def test_leading_comment_is_skipped():
    assert parse(b"% a comment\n42 ") == 42


def test_leading_white_space_is_skipped():
    assert parse(b"  \n42 ") == 42


def test_indirect_reference():
    pdf = DummyPdf()
    result = parse(b"12 0 R ", pdf=pdf)
    assert isinstance(result, IndirectObject)
    assert result == IndirectObject(12, 0, pdf)


def test_two_integers_without_r_are_not_a_reference():
    result = parse(b"12 0 13 ", pdf=DummyPdf())
    assert isinstance(result, int)
    assert result == 12


def test_successive_calls_read_successive_array_objects():
    stream = io.BytesIO(b"[1 2][3 4]")
    assert read_object(stream, None) == [1, 2]
    assert read_object(stream, None) == [3, 4]


def test_array():
    result = parse(b"[1 2.5 /N (s)] ")
    assert isinstance(result, PdfObject)
    assert isinstance(result, list)
    assert result == [1, 2.5, "/N", "s"]


def test_empty_array():
    assert parse(b"[] ") == []


def test_nested_array():
    assert parse(b"[1 [2 [3]] 4] ") == [1, [2, [3]], 4]


def test_array_of_references():
    pdf = DummyPdf()
    result = parse(b"[1 0 R 2 0 R] ", pdf=pdf)
    assert result == [IndirectObject(1, 0, pdf), IndirectObject(2, 0, pdf)]


def test_dictionary():
    result = parse(b"<< /Type /Page /Count 3 /Kids [1 2] /Sub << /A (x) >> >> ")
    assert isinstance(result, PdfObject)
    assert isinstance(result, dict)
    assert set(result.keys()) == {"/Type", "/Count", "/Kids", "/Sub"}
    assert result["/Type"] == "/Page"
    assert result["/Count"] == 3
    assert result["/Kids"] == [1, 2]
    assert result["/Sub"]["/A"] == "x"


def test_content_stream():
    data = b"<< /Length 5 >>\nstream\nhello\nendstream\n"
    result = parse(data, pdf=DummyPdf())
    assert isinstance(result, dict)
    assert result.get_data() == b"hello"  # /Length 5 = len("hello")


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"7 ", 7),
        (b"2.5 ", 2.5),
        (b"/Name ", "/Name"),
        (b"(text) ", "text"),
    ],
)
def test_budget_does_not_apply_to_scalars(data, expected):
    budget = StreamParsingBudget(remaining_budget=0)
    assert parse(data, parsing_budget=budget) == expected
    assert budget.remaining_budget == 0


@pytest.mark.parametrize(
    "data",
    [
        b"[" + b"1 " * 100 + b"] ",
        b"<< " + b"".join(b"/K%d 1 " % i for i in range(100)) + b">> ",
    ],
)
def test_exhausted_budget_stops_containers(data):
    with pytest.raises(Exception):
        parse(data, parsing_budget=StreamParsingBudget(remaining_budget=0))


def test_budget_is_shared_and_consumed_across_calls():
    budget = StreamParsingBudget(remaining_budget=1_000_000)
    assert parse(b"[1 2 3] ", parsing_budget=budget) == [1, 2, 3]
    after_first = budget.remaining_budget
    assert after_first < 1_000_000
    assert parse(b"[1 2 3] ", parsing_budget=budget) == [1, 2, 3]
    assert budget.remaining_budget < after_first


# NOT SETTLED: the unit of the parsing budget is not stated; what does one unit pay for (a byte, a token, an element), and do nested containers or stream data cost extra?
# NOT SETTLED: the meaning of a list or dict forced_encoding is not stated; is it indexed by byte value, and what happens to bytes it does not cover?
