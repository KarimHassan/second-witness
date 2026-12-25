import datetime as dt

import numpy as np
import pytest

from backend.services.portfolio_compare import correlation

N = 60  # many weeks, so that any minimum sample size is comfortably met


def _week(i):
    # consecutive Fridays, one observation per week
    return (dt.date(2023, 1, 6) + dt.timedelta(weeks=i)).isoformat()


def _line(values, start=0):
    return [(_week(start + i), float(v)) for i, v in enumerate(values)]


def _alternating(first, second, n=N):
    return [first if i % 2 == 0 else second for i in range(n)]


def _irregular(seed, n=N):
    # positive values, so they are valid whether read as levels or as returns
    rng = np.random.default_rng(seed)
    return 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, n))


def test_identical_lines_have_correlation_one():
    a = _line(_irregular(1))
    # Pearson(x, x) = cov(x, x) / var(x) = 1
    assert correlation(a, list(a)) == pytest.approx(1.0, abs=1e-9)


def test_lines_moving_together_have_correlation_one():
    a = _line(_alternating(100, 110))
    b = _line(_alternating(40, 50))
    # values and week-on-week changes each take two states, in phase: r = +1
    assert correlation(a, b) == pytest.approx(1.0, abs=1e-9)


def test_lines_moving_oppositely_have_correlation_minus_one():
    a = _line(_alternating(100, 110))
    b = _line(_alternating(50, 40))
    # values and week-on-week changes each take two states, out of phase: r = -1
    assert correlation(a, b) == pytest.approx(-1.0, abs=1e-9)


def test_correlation_is_symmetric():
    a = _line(_irregular(2))
    b = _line(_irregular(3))
    # cov(x, y) = cov(y, x), so r(a, b) = r(b, a)
    assert correlation(a, b) == pytest.approx(correlation(b, a), abs=1e-12)


def test_result_is_a_float_within_pearson_bounds():
    result = correlation(_line(_irregular(4)), _line(_irregular(5)))
    assert isinstance(result, float)
    # Cauchy-Schwarz: -1 <= r <= 1
    assert -1.0 - 1e-12 <= result <= 1.0 + 1e-12


def test_positive_rescaling_of_one_line_does_not_change_result():
    x = _irregular(6)
    y = _irregular(7)
    # returns are unchanged by a change of units, and Pearson is scale invariant
    expected = correlation(_line(x), _line(y))
    assert correlation(_line(x), _line(8.0 * y)) == pytest.approx(expected, abs=1e-9)


def test_weeks_only_one_line_has_after_the_overlap_are_ignored():
    x = _irregular(8)
    y = _irregular(9)
    expected = correlation(_line(x), _line(y))
    longer = _line(x) + _line([500, 20, 900], start=N)
    # shared weeks are still 0..N-1
    assert correlation(longer, _line(y)) == pytest.approx(expected, abs=1e-12)
    assert correlation(_line(y), longer) == pytest.approx(expected, abs=1e-12)


def test_weeks_only_one_line_has_before_the_overlap_are_ignored():
    x = _irregular(10)
    y = _irregular(11)
    expected = correlation(_line(x, start=5), _line(y, start=5))
    longer = _line([500, 20, 900, 30, 700]) + _line(x, start=5)
    # shared weeks are still 5..N+4
    assert correlation(longer, _line(y, start=5)) == pytest.approx(expected, abs=1e-12)


def test_weeks_are_matched_by_label_not_by_position():
    pattern = _alternating(100, 110, N + 1)
    a = _line(pattern[:N])
    b = _line(pattern[1:], start=1)
    # on every shared week a and b hold the same value, so r = +1
    # (matching by list position would give r = -1)
    assert correlation(a, b) == pytest.approx(1.0, abs=1e-9)


def test_no_shared_weeks_gives_none():
    a = _line(_irregular(12))
    b = _line(_irregular(13), start=N + 10)
    # zero shared observations: Pearson is undefined
    assert correlation(a, b) is None


def test_constant_line_gives_none():
    a = _line([2.0] * N)
    b = _line(_irregular(14))
    # variance of a is 0 (as values or as returns), so r = 0 / 0 is undefined
    assert correlation(a, b) is None

# NOT SETTLED: whether each float is already a weekly return or a price/value level from which returns are derived (and if so, simple or log, and across gaps how); which should the inputs be?
# NOT SETTLED: what the string labels are (week-ending date, any daily date, ISO week) and how few shared weeks give None; what format and minimum sample are intended?
