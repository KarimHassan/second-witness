import pytest

from src.session.context_budget import parse_context_limit


def test_openai_style_message_returns_stated_limit_not_request_size():
    text = (
        "This model's maximum context length is 128000 tokens. However, your "
        "messages resulted in 130512 tokens. Please reduce the length of the messages."
    )
    # stated maximum = 128000; 130512 is the request size, not the limit
    assert parse_context_limit(text) == 128000


def test_openai_style_message_with_completion_breakdown():
    text = (
        "This model's maximum context length is 8192 tokens. However, you requested "
        "9000 tokens (7000 in the messages, 2000 in the completion)."
    )
    # stated maximum = 8192; 7000 + 2000 = 9000 is the request size
    assert parse_context_limit(text) == 8192


def test_anthropic_style_message_returns_maximum():
    text = "prompt is too long: 208310 tokens > 200000 maximum"
    # stated maximum = 200000; 208310 is the prompt size
    assert parse_context_limit(text) == 200000


@pytest.mark.parametrize("limit", [4096, 16385, 32768, 1048576])
def test_various_stated_limits_are_returned(limit):
    text = f"This model's maximum context length is {limit} tokens."
    # expected value is the stated limit itself
    assert parse_context_limit(text) == limit


def test_result_is_an_int():
    result = parse_context_limit("This model's maximum context length is 4096 tokens.")
    # stated limit = 4096, returned as int
    assert isinstance(result, int)
    assert result == 4096


def test_limit_of_exactly_1000_is_returned():
    text = "This model's maximum context length is 1000 tokens."
    # 1000 >= 1000, so it is returned
    assert parse_context_limit(text) == 1000


@pytest.mark.parametrize("limit", [999, 512, 1])
def test_limit_below_1000_returns_none(limit):
    text = f"This model's maximum context length is {limit} tokens."
    # limit < 1000, so None
    assert parse_context_limit(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Rate limit exceeded. Please try again later.",
        "Invalid API key provided.",
        "The request could not be processed.",
    ],
)
def test_text_without_a_context_limit_returns_none(text):
    # no context limit is stated, so None
    assert parse_context_limit(text) is None


# NOT SETTLED: the documentation names no error formats or number notations, so which provider phrasings and forms such as "128,000" or "128k" must be parsed?
