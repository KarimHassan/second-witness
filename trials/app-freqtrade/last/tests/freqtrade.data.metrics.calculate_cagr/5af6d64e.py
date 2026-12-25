import numpy as np
import pytest

from freqtrade.data.metrics import calculate_cagr


def implied_year_length(days, start, final):
    # CAGR: 1 + r = (final / start) ** (year_length / days)
    # so year_length = days * ln(1 + r) / ln(final / start)
    rate = calculate_cagr(days, start, final)
    return days * np.log1p(rate) / np.log(final / start)


@pytest.mark.parametrize("days", [1, 30, 365, 1000])
@pytest.mark.parametrize("balance", [0.5, 1000.0, 250000.0])
def test_unchanged_balance_has_zero_growth(days, balance):
    # (balance / balance) ** (1 / years) - 1 = 1 - 1 = 0
    assert calculate_cagr(days, balance, balance) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("days", [100, 365, 1000])
def test_gain_gives_positive_rate(days):
    # 1500 / 1000 = 1.5 > 1, so 1.5 ** (1 / years) - 1 > 0
    assert calculate_cagr(days, 1000.0, 1500.0) > 0


@pytest.mark.parametrize("days", [100, 365, 1000])
def test_loss_gives_rate_between_minus_one_and_zero(days):
    # 0 < 600 / 1000 = 0.6 < 1, so -1 < 0.6 ** (1 / years) - 1 < 0
    rate = calculate_cagr(days, 1000.0, 600.0)
    assert -1 < rate < 0


@pytest.mark.parametrize("final", [500.0, 900.0, 1100.0, 3000.0])
def test_result_depends_only_on_balance_ratio(final):
    # (7 * final) / (7 * 1000) = final / 1000
    expected = calculate_cagr(500, 1000.0, final)
    assert calculate_cagr(500, 7000.0, 7 * final) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("final", [800.0, 1300.0])
def test_same_growth_over_twice_the_time_compounds_to_same_total(final):
    # (1 + r_400) ** 2 = ((final / 1000) ** (1 / (2 * years))) ** 2 = 1 + r_200
    short = calculate_cagr(200, 1000.0, final)
    long = calculate_cagr(400, 1000.0, final)
    assert (1 + long) ** 2 == pytest.approx(1 + short, rel=1e-9)


def test_constant_growth_rate_is_independent_of_period_length():
    # Growth of 10% per 300 days: over 900 days, 1000 * 1.1 ** 3 = 1331
    one_period = calculate_cagr(300, 1000.0, 1100.0)
    three_periods = calculate_cagr(900, 1000.0, 1331.0)
    assert three_periods == pytest.approx(one_period, rel=1e-9)


@pytest.mark.parametrize(
    "days, start, final",
    [
        (100, 1000.0, 1200.0),
        (730, 1000.0, 5000.0),
        (1500, 250.0, 100.0),
        (45, 10.0, 9.0),
    ],
)
def test_annualisation_uses_one_consistent_year_length(days, start, final):
    # The year length is not documented, but it must not vary between inputs
    reference = implied_year_length(500, 1000.0, 2000.0)
    assert reference > 0
    assert implied_year_length(days, start, final) == pytest.approx(reference, rel=1e-9)


def test_higher_final_balance_gives_higher_rate():
    rates = [calculate_cagr(500, 1000.0, f) for f in (500.0, 900.0, 1000.0, 1100.0, 2000.0)]
    assert np.all(np.diff(rates) > 0)


# NOT SETTLED: the number of days in a year is not given, so should `days_passed` be annualised with 365, 365.25, 252 or another figure?
