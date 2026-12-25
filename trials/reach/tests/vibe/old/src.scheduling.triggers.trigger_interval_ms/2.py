import pytest

from src.scheduling.triggers import DEFAULT_TRIGGER_INTERVAL_MS, trigger_interval_ms


def test_default_interval_is_a_positive_integer():
    # A sane recurring cadence must be a whole number of ms greater than 0.
    assert isinstance(DEFAULT_TRIGGER_INTERVAL_MS, int)
    assert DEFAULT_TRIGGER_INTERVAL_MS > 0


def test_once_has_no_recurrence():
    # "once" is a one-shot trigger, so there is no interval: None
    assert trigger_interval_ms("once") is None


@pytest.mark.parametrize(
    "schedule, expected",
    [
        ("interval:1", 1),  # <ms> = 1, returned unchanged: 1
        ("interval:250", 250),  # <ms> = 250, returned unchanged: 250
        ("interval:1000", 1000),  # 1 s * 1000 ms/s = 1000
        ("interval:60000", 60000),  # 60 s * 1000 ms/s = 60000
        ("interval:3600000", 3600000),  # 3600 s * 1000 ms/s = 3600000
        ("interval:86400000", 86400000),  # 24 * 3600 * 1000 = 86400000
    ],
)
def test_positive_integer_interval_is_returned_in_ms(schedule, expected):
    result = trigger_interval_ms(schedule)
    assert result == expected
    assert isinstance(result, int)


@pytest.mark.parametrize(
    "schedule",
    [
        "interval:0",  # 0 is not positive: default
        "interval:-1",  # -1 < 0: default
        "interval:-60000",  # -60000 < 0: default
        "interval:",  # no integer to parse: default
        "interval:abc",  # not an integer: default
        "interval:1.5",  # not an integer: default
        "interval:10s",  # not an integer: default
    ],
)
def test_invalid_interval_falls_back_to_default(schedule):
    # expected = DEFAULT_TRIGGER_INTERVAL_MS, as documented
    assert trigger_interval_ms(schedule) == DEFAULT_TRIGGER_INTERVAL_MS


@pytest.mark.parametrize(
    "schedule",
    [
        "",  # empty spec: default
        "interval",  # bare keyword without ":<ms>": default
        "5000",  # bare ms belongs to the other dialect: default, not 5000
        "*/5 * * * *",  # cron belongs to the other dialect: default
        "daily",  # unknown spec: default
        "every:5000",  # unknown prefix: default, not 5000
    ],
)
def test_other_specs_fall_back_to_default(schedule):
    # expected = DEFAULT_TRIGGER_INTERVAL_MS, as documented
    assert trigger_interval_ms(schedule) == DEFAULT_TRIGGER_INTERVAL_MS


# LOOKS WRONG: "any other bare/empty/unknown non-empty spec" is stated, I would expect "any other spec, whether bare, empty or unknown", because a spec cannot be both empty and non-empty.
# NOT SETTLED: the signature accepts None but no rule names it; should None return None (no recurrence) or DEFAULT_TRIGGER_INTERVAL_MS (treated like an empty spec)?
