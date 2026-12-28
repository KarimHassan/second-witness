import numpy as np
import pytest

from pygments.lexers.textfmts import HttpLexer


JSON_REQUEST = (
    "POST /items HTTP/1.1\r\n"
    "Host: example.com\r\n"
    "Content-Type: application/json\r\n"
    "\r\n"
    '{"a": 1, "b": [true, null]}\n'
)

XML_RESPONSE = (
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/xml\r\n"
    "\r\n"
    "<root><item>1</item></root>\n"
)

UNTYPED_JSON_BODY = (
    "POST /items HTTP/1.1\r\n"
    "Host: example.com\r\n"
    "\r\n"
    '{"a": 1, "b": [true, null]}\n'
)

UNTYPED_XML_BODY = (
    "HTTP/1.1 200 OK\r\n"
    "Server: demo\r\n"
    "\r\n"
    "<root><item>1</item></root>\n"
)

BARE_REQUEST = "GET / HTTP/1.1\r\n\r\n"

CONTINUED_HEADER = (
    "GET / HTTP/1.1\r\n"
    "X-Long: first\r\n"
    " second\r\n"
    "\r\n"
)

ALL_MESSAGES = [
    JSON_REQUEST,
    XML_RESPONSE,
    UNTYPED_JSON_BODY,
    UNTYPED_XML_BODY,
    BARE_REQUEST,
    CONTINUED_HEADER,
]


def lex(lexer, text):
    return list(lexer.get_tokens_unprocessed(text))


@pytest.mark.parametrize("text", ALL_MESSAGES)
def test_token_values_reassemble_input(text):
    tokens = lex(HttpLexer(), text)
    # Lexing only classifies the text, so joining all values gives the input
    assert "".join(value for _, _, value in tokens) == text


@pytest.mark.parametrize("text", ALL_MESSAGES)
def test_indices_are_positions_in_input(text):
    tokens = lex(HttpLexer(), text)
    lengths = np.array([len(value) for _, _, value in tokens])
    # index of token k = sum of the lengths of tokens 0..k-1; the first is 0
    expected = np.cumsum(lengths) - lengths
    np.testing.assert_array_equal([index for index, _, _ in tokens], expected)


def test_total_length_of_bare_request():
    tokens = lex(HttpLexer(), BARE_REQUEST)
    # "GET"3 + " "1 + "/"1 + " "1 + "HTTP"4 + "/"1 + "1.1"3 + CRLF 2 + CRLF 2 = 18
    assert sum(len(value) for _, _, value in tokens) == 18
    assert tokens[0][0] == 0  # the first token starts at offset 0


def test_explicit_root_stack_matches_default():
    default = lex(HttpLexer(), JSON_REQUEST)
    explicit = list(
        HttpLexer().get_tokens_unprocessed(JSON_REQUEST, stack=("root",))
    )
    # ('root',) is the documented default, so the two results are identical
    assert explicit == default


@pytest.mark.parametrize("first", [JSON_REQUEST, XML_RESPONSE])
@pytest.mark.parametrize(
    "second", [UNTYPED_JSON_BODY, UNTYPED_XML_BODY, BARE_REQUEST]
)
def test_content_type_does_not_leak_into_next_call(first, second):
    reused = HttpLexer()
    lex(reused, first)
    # The content type is reset, so an earlier call has no effect
    assert lex(reused, second) == lex(HttpLexer(), second)


@pytest.mark.parametrize(
    "first, second",
    [(JSON_REQUEST, XML_RESPONSE), (XML_RESPONSE, JSON_REQUEST)],
)
def test_new_content_type_replaces_previous_one(first, second):
    reused = HttpLexer()
    lex(reused, first)
    # Same result as a lexer that has never seen the first message
    assert lex(reused, second) == lex(HttpLexer(), second)


@pytest.mark.parametrize("text", ALL_MESSAGES)
def test_repeated_calls_give_identical_results(text):
    lexer = HttpLexer()
    first = lex(lexer, text)
    # State is reset on every call, so call 2 equals call 1
    assert lex(lexer, text) == first


# NOT SETTLED: a single text holding several HTTP messages (a "session"), should the content type reset and a new message be recognised after the first body, or is everything after the first blank line body?
