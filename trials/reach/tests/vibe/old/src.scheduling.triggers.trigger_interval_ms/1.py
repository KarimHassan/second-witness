import pytest

from src.scheduling.triggers import DEFAULT_TRIGGER_INTERVAL_MS, trigger_interval_ms


def test_default_is_a_positive_integer():
    # A "sane cadence" that recurs has to be an integer number of ms above 0.
    assert isinstance(DEFAULT_TRIGGER_INTERVAL_MS, int)
    assert DEFAULT_TRIGGER_INTERVAL_MS > 0


def test_once_has_no_recurrence():
    # "once" is a one-shot trigger, so the expected value is None.
    assert trigger_interval_ms("once") is None


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("interval:1", 1),  # <ms> = 1, the smallest positive integer
        ("interval:250", 250),  # <ms> = 250, returned in ms without scaling
        ("interval:1000", 1000),  # 1 s * 1000 ms/s = 1000
        ("interval:60000", 60000),  # 60 s * 1000 ms/s = 60000
        ("interval:3600000", 3600000),  # 60 min * 60 s * 1000 = 3600000
        ("interval:86400000", 86400000),  # 24 h * 3600 s * 1000 = 86400000
        ("interval:604800000", 604800000),  # 7 d * 86400000 = 604800000
    ],
)
def test_positive_integer_interval_is_returned(spec, expected):
    result = trigger_interval_ms(spec)
    assert result == expected
    assert isinstance(result, int)


@pytest.mark.parametrize(
    "spec",
    [
        "interval:0",  # 0 is not positive, so default
        "interval:-1",  # -1 < 0, so default
        "interval:-60000",  # -60000 < 0, so default
    ],
)
def test_non_positive_interval_falls_back_to_default(spec):
    # Expected: DEFAULT_TRIGGER_INTERVAL_MS
    assert trigger_interval_ms(spec) == DEFAULT_TRIGGER_INTERVAL_MS


@pytest.mark.parametrize(
    "spec",
    [
        "interval:",  # no digits, so default
        "interval:abc",  # not a number, so default
        "interval:1.5",  # not an integer, so default
        "interval:5s",  # unit suffix is not an integer, so default
        "interval:10:20",  # "10:20" is not an integer, so default
    ],
)
def test_unparseable_interval_falls_back_to_default(spec):
    # Expected: DEFAULT_TRIGGER_INTERVAL_MS
    assert trigger_interval_ms(spec) == DEFAULT_TRIGGER_INTERVAL_MS


@pytest.mark.parametrize(
    "spec",
    [
        "60000",  # bare ms string belongs to the other dialect, so default
        "*/5 * * * *",  # cron belongs to the other dialect, so default
        "interval",  # bare keyword without ":<ms>", so default
        "daily",  # unknown spec, so default
        "every:5000",  # unknown prefix, so default
    ],
)
def test_other_non_empty_spec_falls_back_to_default(spec):
    # Expected: DEFAULT_TRIGGER_INTERVAL_MS
    assert trigger_interval_ms(spec) == DEFAULT_TRIGGER_INTERVAL_MS


# LOOKS WRONG: "any other bare/empty/unknown non-empty spec" maps to the default, I would expect the empty case to be stated separately from "non-empty", because a spec cannot be both and this leaves the result for "" unclear.

# NOT SETTLED: case and surrounding whitespace, should specs such as "ONCE" or " once " count as "once" or fall back to the default interval?
