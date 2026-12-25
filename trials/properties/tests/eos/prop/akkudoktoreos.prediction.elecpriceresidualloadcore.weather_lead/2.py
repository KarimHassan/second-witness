import numpy as np
import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import weather_lead


def test_day_ahead_uses_lead_three():
    assert weather_lead(1) == 3  # documented special case for D+1: 3 (not 1 + 1 = 2)


@pytest.mark.parametrize(
    "n, expected",
    [
        (2, 3),  # 2 + 1 = 3
        (3, 4),  # 3 + 1 = 4
        (4, 5),  # 4 + 1 = 5
        (5, 6),  # 5 + 1 = 6
        (7, 8),  # 7 + 1 = 8
        (10, 11),  # 10 + 1 = 11
        (14, 15),  # 14 + 1 = 15
    ],
)
def test_later_days_use_n_plus_one(n, expected):
    assert weather_lead(n) == expected


def test_day_one_and_day_two_share_lead():
    # D+1: documented 3; D+2: 2 + 1 = 3
    assert weather_lead(1) == weather_lead(2) == 3


def test_lead_increases_by_one_per_day_from_day_two():
    leads = [weather_lead(n) for n in range(2, 15)]
    # consecutive difference: ((n + 1) + 1) - (n + 1) = 1
    np.testing.assert_array_equal(np.diff(leads), np.ones(12, dtype=int))


def test_result_is_an_integer():
    for n in (1, 2, 6):
        # the signature declares an int return
        assert isinstance(weather_lead(n), (int, np.integer))
