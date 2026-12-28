import pytest

from pypdf._font import Font
from pypdf._text_extraction._text_extractor import TextExtraction
from pypdf.generic import DictionaryObject, FloatObject, NameObject, TextStringObject


def make_extractor():
    extractor = TextExtraction()
    extractor.initialize_extraction()
    resource = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        }
    )
    font = Font.from_font_resource(resource)
    extractor.set_fonts({"/F1": resource}, {"/F1": font})
    extractor.process_operation(b"BT", [])
    extractor.process_operation(b"Tf", [NameObject("/F1"), FloatObject(12)])
    return extractor


def show(extractor, text):
    extractor.process_operation(b"Tj", [TextStringObject(text)])


def extract(items):
    """Feed strings and numeric offsets in the order a TJ array holds them."""
    extractor = make_extractor()
    for item in items:
        if isinstance(item, str):
            show(extractor, item)
        else:
            extractor.process_tj_offset(item)
    extractor.process_operation(b"ET", [])
    return extractor.finish().strip("\r\n")


@pytest.mark.parametrize("offset", [-2000, -2000.0, -5000.0])
def test_large_rightward_gap_adds_one_space(offset):
    # TJ numbers are subtracted from the position, in thousandths of text space.
    # -2000 moves right by 2000/1000 * 12 = 24 units, clearly a word gap.
    assert extract(["Hello", offset, "World"]) == "Hello World"


@pytest.mark.parametrize("offset", [0, -1, -1.0, 1])
def test_negligible_offset_adds_no_space(offset):
    # |offset| <= 1 is at most 1/1000 * 12 = 0.012 units, not a word gap.
    assert extract(["Hel", offset, "lo"]) == "Hello"


@pytest.mark.parametrize("offset", [2000, 5000.0])
def test_large_leftward_offset_adds_no_space(offset):
    # A positive number moves left (2000/1000 * 12 = 24 units), so no gap opens.
    assert extract(["Hello", offset, "World"]) == "HelloWorld"


def test_each_word_gap_adds_its_own_space():
    # Two separate gaps between three words give two spaces.
    assert extract(["one", -2000, "two", -2000, "three"]) == "one two three"


def test_only_the_gap_offset_adds_a_space_in_mixed_array():
    # -1 is kerning (no space); -2000 is a word gap (one space).
    assert extract(["Hel", -1, "lo", -2000, "World"]) == "Hello World"


def test_returns_none():
    extractor = make_extractor()
    show(extractor, "Hello")
    # The signature declares -> None.
    assert extractor.process_tj_offset(-2000.0) is None


# NOT SETTLED: the documentation gives no size for a "word gap"; from what offset (and relative to which space width or font size) should a space be added?
# NOT SETTLED: "count the offset in the text width" gives no sign, unit or scaling; is the width changed by -offset/1000 times the font size, or by something else?
