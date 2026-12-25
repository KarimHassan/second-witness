import numpy as np
import pytest

from freqtrade.data.metrics import calculate_cagr

# Definition used: CAGR = (final_balance / starting_balance) ** (1 / years) - 1,
# returned as a fraction, with years = days_passed / days_per_year.
# The docstring does not give days_per_year. Only the range of calendar-year
# conventions, 365 to 365.25, is accepted below.


@pytest.mark.parametrize("days", [1, 30, 365, 1000])
def test_unchanged_balance_gives_zero(days):
    # (1000 / 1000) ** (1 / years) - 1 = 1 - 1 = 0
    assert calculate_cagr(days, 1000.0, 1000.0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "days, start, final",
    [
        (365, 1000.0, 2000.0),  # ratio 2000 / 1000 = 2
        (730, 1000.0, 1210.0),  # ratio 1210 / 1000 = 1.21
        (90, 500.0, 550.0),     # ratio 550 / 500 = 1.1
        (1461, 100.0, 50.0),    # ratio 50 / 100 = 0.5
    ],
)
def test_implied_year_length_is_a_calendar_year(days, start, final):
    result = calculate_cagr(days, start, final)
    # (1 + CAGR) ** (days / D) = ratio  =>  D = days * ln(1 + CAGR) / ln(ratio)
    implied = days * np.log1p(result) / np.log(final / start)
    assert 365.0 - 1e-6 <= implied <= 365.25 + 1e-6


def test_one_year_doubling():
    # D=365:    2 ** (365 / 365) - 1    = 1.0
    # D=365.25: 2 ** (365.25 / 365) - 1 = 1.000950...
    result = calculate_cagr(365, 1000.0, 2000.0)
    assert 1.0 - 1e-9 <= result <= 2 ** (365.25 / 365) - 1 + 1e-9


def test_two_years_compounds_rather_than_averages():
    # D=365:    1.21 ** (365 / 730) - 1    = 1.1 - 1 = 0.1
    # D=365.25: 1.21 ** (365.25 / 730) - 1 = 0.100072...
    # A simple average would give 0.21 / 2 = 0.105
    result = calculate_cagr(730, 1000.0, 1210.0)
    assert 0.1 - 1e-9 <= result <= 1.21 ** (365.25 / 730) - 1 + 1e-9


def test_doubling_the_period_with_squared_ratio_gives_same_rate():
    # ratio 1.2 over 200 days; ratio 1.2 ** 2 = 1.44 over 400 days
    # 1.2 ** (D / 200) = 1.44 ** (D / 400)
    short = calculate_cagr(200, 1000.0, 1200.0)
    long = calculate_cagr(400, 1000.0, 1440.0)
    assert long == pytest.approx(short, rel=1e-10)


def test_result_depends_only_on_balance_ratio():
    # 15 / 10 = 1.5 and 150000 / 100000 = 1.5
    small = calculate_cagr(500, 10.0, 15.0)
    large = calculate_cagr(500, 100000.0, 150000.0)
    assert small == pytest.approx(large, rel=1e-10)


def test_log_growth_scales_inversely_with_days():
    # ln(1 + CAGR) = ln(ratio) * D / days, so ln(1 + CAGR) * days is constant
    a = np.log1p(calculate_cagr(100, 1000.0, 1300.0)) * 100
    b = np.log1p(calculate_cagr(900, 1000.0, 1300.0)) * 900
    assert a == pytest.approx(b, rel=1e-10)


def test_loss_is_negative_and_above_minus_one():
    # D=365: 0.5 ** 1 - 1 = -0.5; D=365.25: 0.5 ** (365.25 / 365) - 1 = -0.500237...
    result = calculate_cagr(365, 1000.0, 500.0)
    assert 0.5 ** (365.25 / 365) - 1 - 1e-9 <= result <= -0.5 + 1e-9


def test_gain_and_inverse_loss_are_reciprocal():
    # (1 + g) = 2 ** (D / 300) and (1 + l) = 0.5 ** (D / 300), so their product is 1
    gain = calculate_cagr(300, 100.0, 200.0)
    loss = calculate_cagr(300, 200.0, 100.0)
    assert (1 + gain) * (1 + loss) == pytest.approx(1.0, rel=1e-10)


# LOOKS WRONG: the request refers to a documented equation and cited definitions, but the docstring only says "Calculate CAGR"; I would expect a formula such as (final / start) ** (1 / years) - 1, so these tests rely on that standard definition.
# NOT SETTLED: the number of days in a year is not stated; should days_passed be divided by 365, 365.25 or another value to get years?
