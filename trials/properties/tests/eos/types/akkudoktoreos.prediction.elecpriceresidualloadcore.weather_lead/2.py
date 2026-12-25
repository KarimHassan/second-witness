import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import weather_lead


def test_day_one_uses_lead_three():
    assert weather_lead(1) == 3  # documented special case: D+1 -> 3


@pytest.mark.parametrize(
    "n, expected",
    [
        (2, 3),  # n + 1 = 2 + 1 = 3
        (3, 4),  # n + 1 = 3 + 1 = 4
        (4, 5),  # n + 1 = 4 + 1 = 5
        (5, 6),  # n + 1 = 5 + 1 = 6
        (7, 8),  # n + 1 = 7 + 1 = 8
        (10, 11),  # n + 1 = 10 + 1 = 11
        (14, 15),  # n + 1 = 14 + 1 = 15
    ],
)
def test_later_days_use_n_plus_one(n, expected):
    assert weather_lead(n) == expected


def test_day_one_and_day_two_share_the_same_lead():
    # D+1 -> 3 (special case); D+2 -> 2 + 1 = 3
    assert weather_lead(1) == weather_lead(2) == 3


def test_lead_increases_by_one_per_day_from_day_two():
    leads = [weather_lead(n) for n in range(2, 16)]
    # n + 1 for n = 2..15 gives 3..16
    assert leads == list(range(3, 17))


@pytest.mark.parametrize("n", [1, 2, 6])
def test_returns_int(n):
    assert isinstance(weather_lead(n), int)  # signature declares -> int
