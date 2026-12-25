import pytest

from src.scheduling.triggers import DEFAULT_TRIGGER_INTERVAL_MS, trigger_interval_ms


def test_once_returns_none():
    # "once" is a one-shot trigger with no recurrence -> None
    assert trigger_interval_ms("once") is None


def test_default_is_positive_integer():
    # The fallback must be a usable cadence so that a misconfigured job still recurs
    assert isinstance(DEFAULT_TRIGGER_INTERVAL_MS, int)
    assert DEFAULT_TRIGGER_INTERVAL_MS > 0


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("interval:1", 1),  # <ms> = 1, the smallest positive integer
        ("interval:1234", 1234),  # <ms> = 1234
        ("interval:5000", 5000),  # <ms> = 5 s * 1000 = 5000
        ("interval:90000", 90000),  # <ms> = 90 s * 1000 = 90000
        ("interval:86400000", 86400000),  # 24 * 60 * 60 * 1000 = 86400000
        ("interval:31536000000", 31536000000),  # 365 * 86400000 = 31536000000
    ],
)
def test_positive_integer_interval_is_returned(spec, expected):
    result = trigger_interval_ms(spec)
    assert result == expected
    assert isinstance(result, int)


@pytest.mark.parametrize(
    "spec",
    [
        "interval:0",  # 0 is not positive -> default
        "interval:-1",  # -1 is not positive -> default
        "interval:-5000",  # -5000 is not positive -> default
        "interval:abc",  # does not parse as an integer -> default
        "interval:1.5",  # not an integer -> default
        "interval:10s",  # does not parse as an integer -> default
        "interval:",  # no integer to parse -> default
    ],
)
def test_invalid_interval_falls_back_to_default(spec):
    # expected = DEFAULT_TRIGGER_INTERVAL_MS
    assert trigger_interval_ms(spec) == DEFAULT_TRIGGER_INTERVAL_MS


@pytest.mark.parametrize(
    "spec",
    [
        "interval",  # bare keyword with no <ms> -> default
        "5000",  # bare number belongs to the other dialect -> default, not 5000
        "*/5 * * * *",  # cron belongs to the other dialect -> default
        "daily",  # unknown -> default
        "every:5000",  # unknown prefix -> default, not 5000
        "not-a-trigger",  # unknown -> default
    ],
)
def test_other_non_empty_spec_falls_back_to_default(spec):
    # expected = DEFAULT_TRIGGER_INTERVAL_MS
    assert trigger_interval_ms(spec) == DEFAULT_TRIGGER_INTERVAL_MS


# LOOKS WRONG: "any other bare/empty/unknown non-empty spec" returns the default, I would expect the empty and None cases to be stated separately, because a spec cannot be both empty and non-empty and so the result for "" and None is unclear.
