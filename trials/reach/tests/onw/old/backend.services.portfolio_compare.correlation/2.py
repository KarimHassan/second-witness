import datetime

import numpy as np
import pytest

from backend.services.portfolio_compare import correlation

# The documentation does not say whether the floats are weekly returns or weekly
# levels from which returns are derived. Each expected value below is the same
# under either reading. Keys are ISO dates of consecutive Fridays.

N = 60


def _weeks(n, start=0):
    first = datetime.date(2023, 1, 6)  # a Friday
    return [(first + datetime.timedelta(weeks=start + i)).isoformat() for i in range(n)]


def _line(values, start=0):
    return list(zip(_weeks(len(values), start), [float(v) for v in values]))


def _varied(n=N, seed=1):
    rng = np.random.default_rng(seed)
    return list(rng.uniform(90.0, 110.0, n))


def test_identical_lines_have_correlation_one():
    a = _line(_varied())
    # r(x, x) = var(x) / (sd(x) * sd(x)) = 1
    assert correlation(a, list(a)) == pytest.approx(1.0, abs=1e-9)


def test_positive_multiple_has_correlation_one():
    values = _varied()
    a = _line(values)
    b = _line([3.0 * v for v in values])
    # As returns: r(x, 3x) = 3 var(x) / (sd(x) * 3 sd(x)) = 1
    # As levels: 3v_t / 3v_(t-1) - 1 = v_t / v_(t-1) - 1, identical returns, r = 1
    assert correlation(a, b) == pytest.approx(1.0, abs=1e-9)


def test_opposite_alternating_lines_have_correlation_minus_one():
    a = _line([100.0 if i % 2 == 0 else 110.0 for i in range(N)])
    b = _line([110.0 if i % 2 == 0 else 100.0 for i in range(N)])
    # As returns: b = 210 - a, so r = -1
    # As levels: a's returns alternate +0.1, -0.0909...; b's alternate
    # -0.0909..., +0.1. Two-valued and exactly out of phase, so r = -1
    assert correlation(a, b) == pytest.approx(-1.0, abs=1e-9)


def test_weeks_held_by_only_one_line_are_ignored():
    common = _varied()
    # a has 5 extra weeks before the shared span, b has 5 extra weeks after it
    a = _line([500.0, 3.0, 250.0, 7.0, 900.0] + common, start=0)
    b = _line(common + [4.0, 800.0, 2.0, 600.0, 9.0], start=5)
    # Over the shared weeks the lines are identical, so r = 1
    assert correlation(a, b) == pytest.approx(1.0, abs=1e-9)


def test_correlation_is_symmetric():
    a = _line(_varied(seed=2))
    b = _line(_varied(seed=3))
    # Pearson: r(x, y) = r(y, x)
    assert correlation(a, b) == pytest.approx(correlation(b, a), abs=1e-12)


def test_correlation_lies_between_minus_one_and_one():
    a = _line(_varied(seed=4))
    b = _line(_varied(seed=5))
    # Cauchy-Schwarz: |cov(x, y)| <= sd(x) * sd(y), so |r| <= 1
    result = correlation(a, b)
    assert -1.0 - 1e-12 <= result <= 1.0 + 1e-12


def test_no_shared_weeks_returns_none():
    a = _line(_varied(seed=6), start=0)
    b = _line(_varied(seed=7), start=N + 10)
    # 0 shared weeks, so there is nothing to correlate
    assert correlation(a, b) is None


def test_constant_line_returns_none():
    a = _line([100.0] * N)
    b = _line(_varied())
    # sd(a) = 0 under either reading, so r = cov / (0 * sd(b)) is undefined
    assert correlation(a, b) is None


# NOT SETTLED: whether each float is already a weekly return or a price/value level (and if a level, whether returns are simple or log and how a missing week is bridged), so which is it?
# NOT SETTLED: the form of the string key and the fewest shared weeks that give a number, so are keys week-ending dates or ISO week labels, and below what count is the result None?
