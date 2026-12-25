import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import weather_lead


def test_day_one_is_special_case():
    # D+1: stated as 3 (not 1 + 1 = 2)
    assert weather_lead(1) == 3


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
    # (n + 1 + 1) - (n + 1) = 1
    for n in range(2, 15):
        assert weather_lead(n + 1) - weather_lead(n) == 1


def test_returns_integer():
    # The signature declares an int return for both branches
    for n in (1, 2, 7):
        assert isinstance(weather_lead(n), int)


# LOOKS WRONG: K is 3 for D+1 but n + 1 otherwise, I would expect one uniform rule or a stated reason for the exception, because D+1 and D+2 both get K = 3.
