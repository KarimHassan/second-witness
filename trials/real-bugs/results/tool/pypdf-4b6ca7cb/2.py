import numpy as np
import pytest

from pypdf.filters import LZWDecode
from pypdf.generic._data_structures import DictionaryObject

CLEAR = 256
EOD = 257


def _width(position):
    """Bit width of the position-th code (1-based) after a clear-table code.

    The PDF default is EarlyChange=1. The k-th data code makes the encoder
    create table entry 257 + k. The code following entry 511, 1023 or 2047
    is one bit wider:
      257 + 254 = 511, so 10 bits start at position 255
      257 + 766 = 1023, so 11 bits start at position 767
      257 + 1790 = 2047, so 12 bits start at position 1791
    """
    if position < 255:
        return 9
    if position < 767:
        return 10
    if position < 1791:
        return 11
    return 12


def _pack(codes):
    """Pack codes MSB first, padding the last byte with zero bits."""
    bits = []
    position = 1
    for code in codes:
        bits.append(format(code, f"0{_width(position)}b"))
        position = 1 if code == CLEAR else position + 1
    stream = "".join(bits)
    stream += "0" * (-len(stream) % 8)
    return bytes(int(stream[i : i + 8], 2) for i in range(0, len(stream), 8))


def _encode(data):
    """Textbook LZW encoder that clears the table before it fills."""
    codes = [CLEAR]
    table = {bytes([i]): i for i in range(256)}
    next_code = 258
    current = b""
    for value in data:
        candidate = current + bytes([value])
        if candidate in table:
            current = candidate
            continue
        codes.append(table[current])
        table[candidate] = next_code
        next_code += 1
        current = bytes([value])
        if next_code >= 4000:
            codes.append(table[current])
            codes.append(CLEAR)
            table = {bytes([i]): i for i in range(256)}
            next_code = 258
            current = b""
    if current:
        codes.append(table[current])
    codes.append(EOD)
    return _pack(codes)


def test_pdf_reference_example():
    # Example from the PDF specification for LZWDecode
    encoded = bytes([0x80, 0x0B, 0x60, 0x50, 0x22, 0x0C, 0x0C, 0x85, 0x01])
    # bytes 45 45 45 45 45 65 45 45 45 66 = "-----A---B"
    assert LZWDecode.decode(encoded) == b"-----A---B"


def test_single_literal():
    # 9-bit codes 256, 65, 257:
    # 100000000 001000001 100000001 + 00000 -> 80 10 60 20
    assert LZWDecode.decode(bytes([0x80, 0x10, 0x60, 0x20])) == b"A"


def test_returns_bytes():
    assert isinstance(LZWDecode.decode(_pack([CLEAR, 65, EOD])), bytes)


def test_code_not_yet_in_table():
    # 65 -> "A"; 258 is the entry being defined = "A" + "A"; total "AAA"
    assert LZWDecode.decode(_pack([CLEAR, 65, 258, EOD])) == b"AAA"


def test_reuse_of_table_entry():
    # "A", "B", then 258 = "AB" -> "ABAB"
    assert LZWDecode.decode(_pack([CLEAR, 65, 66, 258, EOD])) == b"ABAB"


def test_clear_table_resets_entries():
    codes = [CLEAR, 65, 66, CLEAR, 67, 68, 258, EOD]
    # "AB", reset, "CD", then new 258 = "CD" -> "ABCDCD"
    assert LZWDecode.decode(_pack(codes)) == b"ABCDCD"


def test_data_after_eod_is_ignored():
    # EOD ends the data, so the trailing bytes add nothing to "A"
    encoded = _pack([CLEAR, 65, EOD]) + b"\xff\xff\xff"
    assert LZWDecode.decode(encoded) == b"A"


@pytest.mark.parametrize("parms", [None, DictionaryObject()])
def test_default_parameters(parms):
    encoded = _pack([CLEAR, 72, 105, EOD])
    # 72 = "H", 105 = "i"
    assert LZWDecode.decode(encoded, parms) == b"Hi"


@pytest.mark.parametrize("length", [253, 254, 255, 256, 765, 766, 767, 1789, 1790, 1791, 3000])
def test_code_width_growth_with_literals(length):
    data = bytes(i % 256 for i in range(length))
    # one literal code per byte, so the output is exactly these `length` bytes
    encoded = _pack([CLEAR, *data, EOD])
    assert LZWDecode.decode(encoded) == data


def test_all_byte_values_round_trip():
    data = bytes(range(256))  # every value 0..255 once
    assert LZWDecode.decode(_encode(data)) == data


@pytest.mark.parametrize("size", [1, 100, 1000, 20000])
def test_random_round_trip(size):
    rng = np.random.default_rng(size)
    data = rng.integers(0, 256, size=size, dtype=np.uint8).tobytes()
    # lossless compression: decoding returns the original bytes
    assert LZWDecode.decode(_encode(data)) == data


def test_repetitive_round_trip():
    data = b"A" * 50000  # long run, repeatedly uses the not-yet-defined code
    assert LZWDecode.decode(_encode(data)) == data


def test_low_entropy_round_trip_with_table_resets():
    rng = np.random.default_rng(7)
    data = rng.integers(0, 4, size=60000, dtype=np.uint8).tobytes()
    # lossless compression: decoding returns the original bytes
    assert LZWDecode.decode(_encode(data)) == data


# LOOKS WRONG: `data` is documented as "``bytes`` or ``str`` text", I would expect bytes only, because the signature says `bytes` and LZW input is a binary bit stream.

# NOT SETTLED: "Unsupported parameters" are not listed; which values of /EarlyChange, /Predictor and related entries should be applied, ignored or rejected with PdfReadError?
