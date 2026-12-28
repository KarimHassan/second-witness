import pytest

from werkzeug.datastructures.headers import Headers
from werkzeug.datastructures.multi import MultiMapping
from werkzeug.sansio.request import Request


def make_request(query_string):
    return Request(
        method="GET",
        scheme="http",
        server=("example.com", 80),
        root_path="",
        path="/search",
        query_string=query_string,
        headers=Headers(),
        remote_addr="127.0.0.1",
    )


def test_returns_multimapping():
    args = make_request(b"key=value").args
    # The documented return type is MultiMapping[str, str].
    assert isinstance(args, MultiMapping)


def test_documented_example():
    args = make_request(b"key=value&a=b").args
    # "key=value&a=b" splits on "&" into 2 pairs, each split on "=".
    assert len(args) == 2  # keys: "key", "a"
    assert args["key"] == "value"  # from "key=value"
    assert args["a"] == "b"  # from "a=b"


def test_keys_and_values_are_str():
    args = make_request(b"page=3").args
    # The return type is str to str, so 3 stays the text "3".
    assert list(args.keys()) == ["page"]  # one pair, one key
    assert isinstance(args["page"], str)
    assert args["page"] == "3"  # text after "="


def test_repeated_key_keeps_all_values_in_order():
    args = make_request(b"a=1&b=2&a=3").args
    assert args.getlist("a") == ["1", "3"]  # 1st and 3rd pairs
    assert args.getlist("b") == ["2"]  # 2nd pair
    assert len(args) == 2  # distinct keys: "a", "b"


def test_missing_key():
    args = make_request(b"a=1").args
    assert "b" not in args  # only "a" was sent
    assert args.get("b") is None  # Mapping.get default
    with pytest.raises(KeyError):
        args["b"]


@pytest.mark.parametrize(
    "query_string, expected",
    [
        (b"q=a%20b", "a b"),  # %20 is byte 0x20, a space
        (b"q=a%26b", "a&b"),  # %26 is "&", data rather than a separator
        (b"q=a%3Db", "a=b"),  # %3D is "="
        (b"q=a%2Bb", "a+b"),  # %2B is a literal "+"
        (b"q=100%25", "100%"),  # %25 is "%"
        (b"q=%C3%A9", "\u00e9"),  # bytes C3 A9 are UTF-8 for U+00E9
        (b"q=%E2%82%AC", "\u20ac"),  # bytes E2 82 AC are UTF-8 for U+20AC
    ],
)
def test_percent_decoding_of_values(query_string, expected):
    args = make_request(query_string).args
    assert len(args) == 1  # one pair, key "q"
    assert args["q"] == expected


def test_percent_decoding_of_keys():
    args = make_request(b"first%20name=Ada").args
    assert args["first name"] == "Ada"  # %20 in the key is a space


@pytest.mark.parametrize(
    "query_string, expected",
    [
        (b"q=%FF", "%FF"),  # FF never occurs in UTF-8, so it stays encoded
        (b"q=a%FFb", "a%FFb"),  # "a", invalid FF kept, "b"
        (b"q=%C3%A9%FF", "\u00e9%FF"),  # C3 A9 is U+00E9, FF stays encoded
        (b"q=%C3", "%C3"),  # lead byte without its continuation is invalid
    ],
)
def test_invalid_bytes_remain_percent_encoded(query_string, expected):
    args = make_request(query_string).args
    assert args["q"] == expected


def test_invalid_byte_does_not_affect_other_parameters():
    args = make_request(b"bad=%FF&good=%C3%A9").args
    assert args["bad"] == "%FF"  # invalid byte stays encoded
    assert args["good"] == "\u00e9"  # valid UTF-8 is still decoded


def test_path_is_not_part_of_args():
    args = make_request(b"x=1").args
    # Only the query string "x=1" is parsed, not the path "/search".
    assert list(args.keys()) == ["x"]
    assert args["x"] == "1"


def test_repeated_access_gives_same_object():
    request = make_request(b"a=1")
    # args is a cached_property, so it is computed once per request.
    assert request.args is request.args


# NOT SETTLED: a literal "+" in the query string (e.g. "q=a+b") could be a space (form encoding) or a plus sign (plain URI decoding); which should args return?
# NOT SETTLED: a parameter with no value (e.g. "flag" or "flag=" in "a=1&flag") could be kept as "" or dropped; which should args do?
