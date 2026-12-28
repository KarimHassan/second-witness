import pytest
from pypdf._font import Font
from pypdf._text_extraction._text_extractor import TextExtraction
from pypdf.generic import DictionaryObject, FloatObject, NameObject, TextStringObject

FONT_SIZE = 12.0


def make_extractor():
    resource = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        }
    )
    extractor = TextExtraction()
    extractor.initialize_extraction()
    extractor.set_fonts({"/F1": resource}, {"/F1": Font.from_font_resource(resource)})
    extractor.process_operation(b"BT", [])
    extractor.process_operation(b"Tf", [NameObject("/F1"), FloatObject(FONT_SIZE)])
    return extractor


def show(extractor, text):
    extractor.process_operation(b"Tj", [TextStringObject(text)])


def extract(extractor):
    extractor.process_operation(b"ET", [])
    return extractor.finish()


@pytest.mark.parametrize("offset", [-1000, -2000.0, -5000])
def test_large_gap_adds_one_space(offset):
    # TJ offsets are subtracted, in thousandths of text space:
    # -(-1000) / 1000 * 12 = 12 pt forward, a full em (larger offsets give more).
    extractor = make_extractor()
    show(extractor, "Hello")
    extractor.process_tj_offset(offset)
    show(extractor, "World")
    # one word gap between the two strings -> "Hello" + " " + "World"
    assert extract(extractor).strip() == "Hello World"


@pytest.mark.parametrize("offset", [-1, -5.0])
def test_tiny_adjustment_adds_no_space(offset):
    # -(-5) / 1000 * 12 = 0.06 pt, a kerning adjustment and not a word gap
    extractor = make_extractor()
    show(extractor, "Hel")
    extractor.process_tj_offset(offset)
    show(extractor, "lo")
    # "Hel" + "lo" = "Hello"
    assert extract(extractor).strip() == "Hello"


@pytest.mark.parametrize("offset", [1000, 2000.0])
def test_backward_movement_adds_no_space(offset):
    # -(1000) / 1000 * 12 = -12 pt: the position moves back, so there is no gap
    extractor = make_extractor()
    show(extractor, "Hello")
    extractor.process_tj_offset(offset)
    show(extractor, "World")
    # "Hello" + "World" with nothing between
    assert extract(extractor).strip() == "HelloWorld"


def test_each_word_gap_adds_its_own_space():
    extractor = make_extractor()
    show(extractor, "one")
    extractor.process_tj_offset(-2000)  # 2000 / 1000 * 12 = 24 pt gap
    show(extractor, "two")
    extractor.process_tj_offset(-2000)  # 24 pt gap
    show(extractor, "three")
    # 3 words and 2 gaps -> 2 spaces
    assert extract(extractor).strip() == "one two three"


def test_method_returns_none():
    extractor = make_extractor()
    show(extractor, "Hello")
    # the signature declares -> None
    assert extractor.process_tj_offset(-2000) is None


# NOT SETTLED: the documentation gives no size for a "word gap": how negative must the offset be, and relative to what (space width, font size), before a space is added?
# NOT SETTLED: "count the offset in the text width" has no formula: what is added to the width, with which sign and scaling (1/1000, font size, horizontal scaling)?
