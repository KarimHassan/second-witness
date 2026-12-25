import pytest

from src.session.context_budget import parse_context_limit


def test_openai_style_maximum_context_length():
    text = (
        "This model's maximum context length is 8192 tokens. However, your "
        "messages resulted in 9500 tokens. Please reduce the length of the messages."
    )
    # stated limit = 8192; 9500 is the request size, not the limit
    assert parse_context_limit(text) == 8192


def test_openai_style_large_limit_with_completion_breakdown():
    text = (
        "This model's maximum context length is 128000 tokens. However, you "
        "requested 130000 tokens (126000 in the messages, 4000 in the completion)."
    )
    # stated limit = 128000; 130000 = 126000 + 4000 is the request
    assert parse_context_limit(text) == 128000


def test_anthropic_style_prompt_too_long():
    text = "prompt is too long: 210000 tokens > 200000 maximum"
    # stated limit = 200000 (the "maximum"); 210000 is the prompt size
    assert parse_context_limit(text) == 200000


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
        "The input is too long for this model.",
    ],
)
def test_text_without_a_stated_limit_returns_none(text):
    # no context limit is stated, so None
    assert parse_context_limit(text) is None


def test_return_type_is_int():
    result = parse_context_limit("This model's maximum context length is 4096 tokens.")
    # stated limit = 4096, returned as an int
    assert isinstance(result, int)
    assert result == 4096


# NOT SETTLED: the recognised wordings and number formats are not listed; which provider messages, and forms such as "200,000" or "128k", must be parsed?
# NOT SETTLED: an error may state several limits (total context, input, output); which one should be returned?
