import pytest

from freqtrade.exchange.exchange import Exchange

LIMIT_RANGE = [5, 10, 20, 50, 100, 500, 1000]


@pytest.mark.parametrize(
    "limit, expected",
    [
        (1, 5),  # entries > 1 start at 5
        (4, 5),  # entries > 4 start at 5
        (6, 10),  # entries > 6 start at 10
        (9, 10),  # entries > 9 start at 10
        (11, 20),  # entries > 11 start at 20
        (21, 50),  # entries > 21 start at 50
        (51, 100),  # entries > 51 start at 100
        (101, 500),  # entries > 101 start at 500
        (501, 1000),  # entries > 501 start at 1000
        (999, 1000),  # entries > 999 start at 1000
    ],
)
def test_returns_next_greater_value_in_range(limit, expected):
    assert Exchange.get_next_limit_in_list(limit, LIMIT_RANGE) == expected


@pytest.mark.parametrize(
    "limit, upper_limit, expected",
    [
        (15, 12, 20),  # next greater than 15 is 20; the range wins over the cap of 12
        (3, 100, 5),  # next greater than 3 is 5; the range wins over the cap of 100
        (60, 70, 100),  # next greater than 60 is 100; the range wins over the cap of 70
        (7, 2, 10),  # next greater than 7 is 10; the range wins over the cap of 2
    ],
)
def test_limit_range_wins_over_upper_limit(limit, upper_limit, expected):
    result = Exchange.get_next_limit_in_list(limit, LIMIT_RANGE, upper_limit=upper_limit)
    assert result == expected


@pytest.mark.parametrize(
    "limit, expected",
    [
        (1, 1),  # no list and no cap, so 1 is unchanged
        (37, 37),  # no list and no cap, so 37 is unchanged
        (5000, 5000),  # no list and no cap, so 5000 is unchanged
    ],
)
def test_without_range_or_upper_limit_returns_limit(limit, expected):
    assert Exchange.get_next_limit_in_list(limit, None) == expected


@pytest.mark.parametrize(
    "limit, upper_limit, expected",
    [
        (50, 100, 50),  # min(50, 100) = 50
        (500, 100, 100),  # min(500, 100) = 100
    ],
)
def test_upper_limit_caps_limit_when_there_is_no_range(limit, upper_limit, expected):
    result = Exchange.get_next_limit_in_list(limit, None, upper_limit=upper_limit)
    assert result == expected


# LOOKS WRONG: "next greater value in the list" reads as strictly greater, but I would expect "greater than or equal", since a limit the API already supports should not need to be raised.

# NOT SETTLED: a limit above every entry in limit_range has no next greater value; should the result be the largest entry, None or the limit itself, and how does range_required change this?
