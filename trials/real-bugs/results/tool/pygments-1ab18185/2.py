import pytest

from pygments.lexers.textfmts import HttpLexer


JSON_REQUEST = (
    "POST /items HTTP/1.1\n"
    "Host: example.com\n"
    "Content-Type: application/json\n"
    "\n"
    '{"a": 1, "b": [true, null]}\n'
)

XML_RESPONSE = (
    "HTTP/1.1 200 OK\n"
    "Content-Type: text/xml\n"
    "\n"
    '<root attr="1"><child>x</child></root>\n'
)

# These have no Content-Type header, so any type applied to them
# could only have come from an earlier call.
UNTYPED_JSON_BODY = (
    "POST /items HTTP/1.1\n"
    "Host: example.com\n"
    "\n"
    '{"a": 1, "b": [true, null]}\n'
)

UNTYPED_XML_BODY = (
    "HTTP/1.1 200 OK\n"
    "Server: test\n"
    "\n"
    '<root attr="1"><child>x</child></root>\n'
)

CRLF_REQUEST = (
    "GET / HTTP/1.1\r\n"
    "Host: example.com\r\n"
    "\r\n"
)

CONTINUED_HEADER = (
    "GET / HTTP/1.1\n"
    "X-Long: first\n"
    " second\n"
    "\n"
)

ALL_TEXTS = [
    JSON_REQUEST,
    XML_RESPONSE,
    UNTYPED_JSON_BODY,
    UNTYPED_XML_BODY,
    CRLF_REQUEST,
    CONTINUED_HEADER,
]


def lex(lexer, text):
    return list(lexer.get_tokens_unprocessed(text))


@pytest.mark.parametrize("text", ALL_TEXTS)
def test_values_reassemble_the_input(text):
    tokens = lex(HttpLexer(), text)
    # Lexing only labels the text, so joining all values gives the input back.
    assert "".join(value for _, _, value in tokens) == text


@pytest.mark.parametrize("text", ALL_TEXTS)
def test_indices_are_offsets_into_the_input(text):
    tokens = lex(HttpLexer(), text)
    assert tokens
    expected_index = 0  # the first token starts at offset 0
    for index, _, value in tokens:
        # offset = sum of the lengths of all earlier values
        assert index == expected_index
        assert text[index:index + len(value)] == value
        expected_index += len(value)
    # final sum of lengths = length of the input
    assert expected_index == len(text)


@pytest.mark.parametrize("first", [JSON_REQUEST, XML_RESPONSE])
@pytest.mark.parametrize("second", [UNTYPED_JSON_BODY, UNTYPED_XML_BODY])
def test_content_type_does_not_carry_into_next_call(first, second):
    # After a reset, a used lexer behaves like a new one.
    expected = lex(HttpLexer(), second)  # 0 earlier calls
    lexer = HttpLexer()
    lex(lexer, first)  # 1 earlier call that set a content type
    assert lex(lexer, second) == expected


@pytest.mark.parametrize("text", ALL_TEXTS)
def test_repeated_calls_give_identical_results(text):
    lexer = HttpLexer()
    expected = lex(HttpLexer(), text)  # result from a new lexer
    assert lex(lexer, text) == expected  # call 1
    assert lex(lexer, text) == expected  # call 2


def test_alternating_content_types_match_new_lexers():
    lexer = HttpLexer()
    for text in [JSON_REQUEST, XML_RESPONSE, UNTYPED_JSON_BODY,
                 JSON_REQUEST, UNTYPED_XML_BODY]:
        # expected = what a lexer with no history returns for the same text
        assert lex(lexer, text) == lex(HttpLexer(), text)


def test_reset_after_abandoned_call():
    lexer = HttpLexer()
    seen = ""
    stream = lexer.get_tokens_unprocessed(JSON_REQUEST)
    for _, _, value in stream:
        seen += value
        # stop once the Content-Type header has been consumed
        if "application/json" in seen:
            break
    # the next call must start from the same state as a new lexer
    assert lex(lexer, UNTYPED_JSON_BODY) == lex(HttpLexer(), UNTYPED_JSON_BODY)


# NOT SETTLED: "Reset the content-type state" does not say when the reset happens within a session, so should a second message without Content-Type in the same text inherit the first message's type?
