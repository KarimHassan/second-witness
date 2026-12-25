import pytest

from src.session.context_budget import parse_context_limit


def openai_error(limit, used):
    return (
        f"This model's maximum context length is {limit} tokens. "
        f"However, your messages resulted in {used} tokens. "
        "Please reduce the length of the messages."
    )


def anthropic_error(used, limit):
    return f"prompt is too long: {used} tokens > {limit} maximum"


@pytest.mark.parametrize(
    "limit, used",
    [
        (4097, 5000),  # stated limit = 4097; 5000 is the request size
        (8192, 9000),  # stated limit = 8192; 9000 is the request size
        (128000, 130532),  # stated limit = 128000; 130532 is the request size
        (1048576, 1100000),  # stated limit = 1048576; 1100000 is the request size
    ],
)
def test_reads_stated_maximum_context_length(limit, used):
    result = parse_context_limit(openai_error(limit, used))
    assert result == limit
    assert isinstance(result, int)


def test_reads_limit_when_request_size_comes_first():
    # "208310 tokens > 200000 maximum": the limit is the maximum, 200000
    assert parse_context_limit(anthropic_error(208310, 200000)) == 200000


def test_limit_of_exactly_one_thousand_is_returned():
    # 1000 >= 1000, so 1000
    assert parse_context_limit(openai_error(1000, 1500)) == 1000


@pytest.mark.parametrize(
    "limit",
    [
        999,  # 999 < 1000, so None
        512,  # 512 < 1000, so None
    ],
)
def test_limit_below_one_thousand_gives_none(limit):
    # request size is also below 1000, so no number in the text qualifies
    assert parse_context_limit(openai_error(limit, limit)) is None


@pytest.mark.parametrize(
    "text",
    [
        "",  # no limit stated, so None
        "The server is overloaded. Please try again later.",  # no number, so None
        "Invalid API key provided.",  # no number, so None
    ],
)
def test_text_without_a_limit_gives_none(text):
    assert parse_context_limit(text) is None


# NOT SETTLED: the recognised error wordings and number formats are not listed; which provider phrasings must be parsed, and should forms such as "128,000" or "128k" be read?
