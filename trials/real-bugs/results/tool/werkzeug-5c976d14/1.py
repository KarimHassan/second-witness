import pytest

from werkzeug.datastructures.headers import Headers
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


def test_single_pair():
    args = make_request(b"key=value").args
    # "key=value" is one pair: key -> ["value"]
    assert args.getlist("key") == ["value"]
    # 1 distinct key
    assert list(args.keys()) == ["key"]


def test_documented_example():
    args = make_request(b"key=value&a=b").args
    # split on "&": ("key", "value"), ("a", "b")
    assert args["key"] == "value"
    assert args["a"] == "b"
    # 2 distinct keys
    assert len(args) == 2


def test_repeated_key_keeps_all_values_in_order():
    args = make_request(b"a=1&b=2&a=3").args
    # "a" occurs twice, with "1" then "3"
    assert args.getlist("a") == ["1", "3"]
    # "b" occurs once
    assert args.getlist("b") == ["2"]
    # distinct keys: a, b = 2
    assert len(args) == 2


def test_missing_key():
    args = make_request(b"a=1").args
    # "z" does not occur in the query string
    assert "z" not in args
    assert args.get("z") is None
    assert args.getlist("z") == []


@pytest.mark.parametrize(
    "query_string, expected",
    [
        # %20 = 0x20 = space
        (b"q=hello%20world", "hello world"),
        # %26 = "&", decoded after splitting, so it does not separate pairs
        (b"q=a%26b", "a&b"),
        # %3D = "="
        (b"q=a%3Db", "a=b"),
        # %2B = literal "+"
        (b"q=1%2B1", "1+1"),
        # %25 = "%", decoded once only, so "%2520" -> "%20"
        (b"q=%2520", "%20"),
        # C3 A9 is UTF-8 for U+00E9
        (b"q=caf%C3%A9", "caf\u00e9"),
        # E2 82 AC is UTF-8 for U+20AC
        (b"q=%E2%82%AC", "\u20ac"),
    ],
)
def test_percent_decoding_of_values(query_string, expected):
    args = make_request(query_string).args
    assert args.getlist("q") == [expected]
    # one pair in, one key out
    assert len(args) == 1


def test_percent_decoding_of_keys():
    args = make_request(b"first%20name=Ada").args
    # %20 = space, so the key is "first name"
    assert args.getlist("first name") == ["Ada"]


@pytest.mark.parametrize(
    "query_string, expected",
    [
        # FF is never valid in UTF-8, so it stays as "%FF"
        (b"q=%FF", "%FF"),
        # "x" + invalid FF + "y"
        (b"q=x%FFy", "x%FFy"),
        # two invalid bytes, each stays encoded
        (b"q=%FF%FE", "%FF%FE"),
        # C3 A9 is valid (U+00E9); the following FF is not
        (b"q=%C3%A9%FF", "\u00e9%FF"),
    ],
)
def test_invalid_bytes_remain_percent_encoded(query_string, expected):
    args = make_request(query_string).args
    assert args.getlist("q") == [expected]


def test_invalid_bytes_do_not_affect_other_pairs():
    args = make_request(b"bad=%FF&good=ok").args
    # FF is invalid UTF-8 and stays encoded; "ok" is unchanged
    assert args.getlist("bad") == ["%FF"]
    assert args.getlist("good") == ["ok"]


# NOT SETTLED: "+" in the query string (e.g. "q=a+b"), should it decode to a space (form encoding) or stay a literal "+" (generic URI syntax)?
# NOT SETTLED: a key with a blank value (e.g. "a&b=1" or "a=&b=1"), should "a" be kept with the value "" or be dropped?
