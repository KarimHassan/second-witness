import pytest

from src.scheduling.triggers import DEFAULT_TRIGGER_INTERVAL_MS, trigger_interval_ms


def test_default_interval_is_positive_integer():
    # The fallback must give a recurring cadence, so it has to be > 0.
    assert isinstance(DEFAULT_TRIGGER_INTERVAL_MS, int)
    assert DEFAULT_TRIGGER_INTERVAL_MS > 0


def test_once_returns_none():
    # "once" is one-shot, so there is no recurrence: None
    assert trigger_interval_ms("once") is None


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("interval:1", 1),  # <ms> = 1, the smallest positive integer
        ("interval:1000", 1000),  # 1 s * 1000 ms/s = 1000
        ("interval:1234567", 1234567),  # <ms> returned unchanged
        ("interval:86400000", 86400000),  # 24 * 60 * 60 * 1000 = 86400000
        ("interval:31536000000", 31536000000),  # 365 * 86400000 = 31536000000
    ],
)
def test_positive_integer_interval_is_returned_in_ms(spec, expected):
    result = trigger_interval_ms(spec)
    assert result == expected
    assert isinstance(result, int)


@pytest.mark.parametrize(
    "spec",
    [
        "interval:0",  # 0 is not positive: default
        "interval:-1",  # -1 is not positive: default
        "interval:-60000",  # negative: default
        "interval:abc",  # does not parse as an integer: default
        "interval:1.5",  # not an integer: default
        "interval:",  # nothing to parse: default
        "interval:10s",  # unit suffix is not an integer: default
    ],
)
def test_invalid_interval_value_falls_back_to_default(spec):
    # expected = DEFAULT_TRIGGER_INTERVAL_MS (no arithmetic)
    assert trigger_interval_ms(spec) == DEFAULT_TRIGGER_INTERVAL_MS


@pytest.mark.parametrize(
    "spec",
    [
        "",  # empty spec: default
        "60000",  # bare number belongs to the other dialect: default
        "*/5 * * * *",  # cron belongs to the other dialect: default
        "interval",  # bare keyword without ":<ms>": default
        "daily",  # unknown spec: default
        "every:5000",  # unknown prefix: default
    ],
)
def test_other_specs_fall_back_to_default(spec):
    # expected = DEFAULT_TRIGGER_INTERVAL_MS (no arithmetic)
    assert trigger_interval_ms(spec) == DEFAULT_TRIGGER_INTERVAL_MS


# LOOKS WRONG: "any other bare/empty/unknown non-empty spec", expected "any other spec, whether bare, empty or unknown", because an empty spec cannot also be non-empty.

# NOT SETTLED: letter case and surrounding whitespace (e.g. "ONCE" or " once "), should these be normalised before matching or treated as unknown specs that recur at the default interval?
