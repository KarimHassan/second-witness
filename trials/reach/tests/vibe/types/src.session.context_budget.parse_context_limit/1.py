import pytest

from src.session.context_budget import parse_context_limit


def openai_error(limit, used):
    return (
        f"This model's maximum context length is {limit} tokens. "
        f"However, your messages resulted in {used} tokens. "
        "Please reduce the length of the messages."
    )


@pytest.mark.parametrize(
    "limit, used",
    [
        (4097, 5000),      # stated limit = 4097
        (8192, 9000),      # stated limit = 8192
        (128000, 130532),  # stated limit = 128000
    ],
)
def test_reads_stated_maximum_context_length(limit, used):
    result = parse_context_limit(openai_error(limit, used))

    assert result == limit
    assert isinstance(result, int)


def test_reads_limit_rather_than_prompt_size():
    text = "prompt is too long: 210000 tokens > 200000 maximum"

    # 210000 is the prompt size; the stated limit is 200000
    assert parse_context_limit(text) == 200000


def test_limit_of_exactly_1000_is_returned():
    # "at least 1,000" includes 1000
    assert parse_context_limit(openai_error(1000, 1500)) == 1000


@pytest.mark.parametrize("limit", [999, 512, 1])
def test_limit_below_1000_returns_none(limit):
    # each stated limit is < 1000, so the result is None
    assert parse_context_limit(openai_error(limit, 1500)) is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Connection reset by peer.",
        "Invalid API key provided.",
        "The request exceeds the context window. Please shorten your input.",
    ],
)
def test_text_without_a_limit_returns_none(text):
    # no limit is stated, so the result is None
    assert parse_context_limit(text) is None


# NOT SETTLED: an error may state several limits (e.g. total context window and maximum input or output tokens); which one should be returned?
