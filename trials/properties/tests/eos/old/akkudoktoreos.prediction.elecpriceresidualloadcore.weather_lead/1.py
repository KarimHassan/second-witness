import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import weather_lead


def test_d_plus_1_is_special_case():
    # D+1: stated as 3 (not 1 + 1 = 2)
    assert weather_lead(1) == 3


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
def test_other_days_are_n_plus_1(n, expected):
    assert weather_lead(n) == expected


def test_d_plus_1_and_d_plus_2_share_lead():
    # D+1: 3 (special case); D+2: 2 + 1 = 3
    assert weather_lead(1) == weather_lead(2) == 3


def test_lead_increases_by_one_per_day_from_d_plus_2():
    for n in range(2, 15):
        # (n + 1 + 1) - (n + 1) = 1
        assert weather_lead(n + 1) - weather_lead(n) == 1


def test_returns_int():
    for n in (1, 2, 7):
        assert isinstance(weather_lead(n), int)
