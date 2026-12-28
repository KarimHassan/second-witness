import numpy as np
import pytest

from pypdf.filters import LZWDecode
from pypdf.generic._data_structures import DictionaryObject

CLEAR = 256
EOD = 257


def pack(codes_and_widths):
    """Pack (code, width) pairs most significant bit first, zero-padding the last byte."""
    bits = "".join(format(code, "0{}b".format(width)) for code, width in codes_and_widths)
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))


def encode(data, early=1):
    """LZW encoder as described for the PDF LZWDecode filter."""
    out = [(CLEAR, 9)]
    table = {bytes([i]): i for i in range(256)}
    next_code, width = 258, 9
    word = b""
    for value in data:
        candidate = word + bytes([value])
        if candidate in table:
            word = candidate
            continue
        out.append((table[word], width))
        table[candidate] = next_code
        next_code += 1
        # The decoder's table lags the encoder's by one entry.
        if next_code > (1 << width) - early and width < 12:
            width += 1
        word = bytes([value])
        if next_code >= 4094:
            out.append((CLEAR, width))
            table = {bytes([i]): i for i in range(256)}
            next_code, width = 258, 9
    if word:
        out.append((table[word], width))
        # The decoder adds one more entry on reading this last code.
        next_code += 1
        if next_code > (1 << width) - early and width < 12:
            width += 1
    out.append((EOD, width))
    return pack(out)


def random_bytes(size, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=size, dtype=np.uint8).tobytes()


def test_pdf_reference_example():
    encoded = bytes([0x80, 0x0B, 0x60, 0x50, 0x22, 0x0C, 0x0C, 0x85, 0x01])
    # PDF Reference LZW example: codes 256 45 258 258 65 259 66 257
    # = "-" + "--" + "--" + "A" + "---" + "B"
    assert LZWDecode.decode(encoded) == b"-----A---B"


def test_returns_bytes():
    # codes: clear, 'A' (65), EOD
    result = LZWDecode.decode(pack([(CLEAR, 9), (65, 9), (EOD, 9)]))
    assert isinstance(result, bytes)
    assert result == b"A"  # code 65 is the single byte 'A'


def test_code_not_yet_in_table():
    encoded = pack([(CLEAR, 9), (65, 9), (258, 9), (EOD, 9)])
    # 'A' (1 byte) + code 258 = previous + previous[0] = "AA" (2 bytes) -> 3 bytes
    assert LZWDecode.decode(encoded) == b"AAA"


def test_clear_code_in_middle_of_stream():
    encoded = pack([(CLEAR, 9), (65, 9), (66, 9), (CLEAR, 9), (67, 9), (68, 9), (258, 9), (EOD, 9)])
    # "A" "B", table reset, "C" "D", then 258 is now "CD" (not "AB")
    assert LZWDecode.decode(encoded) == b"ABCDCD"


def test_data_after_eod_is_ignored():
    encoded = pack([(CLEAR, 9), (65, 9), (EOD, 9), (66, 9), (67, 9)])
    # decoding stops at EOD, so only 'A'
    assert LZWDecode.decode(encoded) == b"A"


@pytest.mark.parametrize(
    "data",
    [
        b"Hello, World!",
        b"a" * 1000,
        b"TOBEORNOTTOBEORTOBEORNOT" * 20,
        bytes(range(256)),
        b"\x00\xff" * 300,
    ],
)
def test_round_trip_default_parameters(data):
    # lossless compression: the expected output is the original input
    assert LZWDecode.decode(encode(data)) == data


@pytest.mark.parametrize("size", list(range(250, 262)) + list(range(760, 780)))
def test_round_trip_near_code_width_changes(size):
    data = random_bytes(size, seed=1)
    # expected output is the original input of length `size`
    assert LZWDecode.decode(encode(data)) == data


def test_round_trip_all_code_widths_and_table_reset():
    data = random_bytes(20000, seed=2)
    # about one code per byte, so more than 4094 - 258 = 3836 entries forces resets
    assert LZWDecode.decode(encode(data)) == data


def test_explicit_early_change_one():
    data = random_bytes(3000, seed=3)
    parms = DictionaryObject({"/EarlyChange": 1})
    # 1 is the PDF default, so the output is the original input
    assert LZWDecode.decode(encode(data, early=1), parms) == data


def test_early_change_zero():
    data = random_bytes(3000, seed=4)
    parms = DictionaryObject({"/EarlyChange": 0})
    # widths increase one code later; the output is still the original input
    assert LZWDecode.decode(encode(data, early=0), parms) == data


def test_empty_parameter_dictionary_uses_defaults():
    data = random_bytes(1500, seed=5)
    # no entries means EarlyChange = 1
    assert LZWDecode.decode(encode(data), DictionaryObject()) == data


def test_decode_parms_as_keyword():
    data = b"keyword argument" * 10
    # same stream, so same original bytes
    assert LZWDecode.decode(data=encode(data), decode_parms=None) == data


# LOOKS WRONG: `data` is documented as "bytes or str", I would expect only bytes, because the signature says `data: bytes` and LZW input is binary.

# NOT SETTLED: Predictor handling: should `decode` undo a /Predictor (with /Columns, /Colors, /BitsPerComponent) given in decode_parms, or return the raw LZW output?
# NOT SETTLED: "Unsupported parameters" are not listed: which keys or values of decode_parms does `decode` support?
