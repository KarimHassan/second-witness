import numpy as np
import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import weather_lead


def test_day_one_uses_lead_three():
    assert weather_lead(1) == 3  # D+1 is the stated special case: 3


@pytest.mark.parametrize(
    "n, expected",
    [
        (2, 3),  # n + 1 = 2 + 1 = 3
        (3, 4),  # n + 1 = 3 + 1 = 4
        (4, 5),  # n + 1 = 4 + 1 = 5
        (7, 8),  # n + 1 = 7 + 1 = 8
        (10, 11),  # n + 1 = 10 + 1 = 11
        (14, 15),  # n + 1 = 14 + 1 = 15
    ],
)
def test_other_days_use_n_plus_one(n, expected):
    assert weather_lead(n) == expected


def test_day_one_and_day_two_share_the_same_lead():
    # D+1: stated 3; D+2: 2 + 1 = 3
    assert weather_lead(1) == weather_lead(2) == 3


def test_consecutive_days_from_two_increase_lead_by_one():
    leads = np.array([weather_lead(n) for n in range(2, 15)])
    # (n + 1 + 1) - (n + 1) = 1
    assert np.all(np.diff(leads) == 1)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_returns_an_integer(n):
    # the signature declares an int return value
    assert isinstance(weather_lead(n), (int, np.integer))
