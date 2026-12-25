import math

import pytest

from backend.services.portfolio_compare import correlation

# Consecutive Fridays, one entry per week.
WEEKS = ["2024-01-05", "2024-01-12", "2024-01-19", "2024-01-26", "2024-02-02"]

# The documentation does not say whether the floats are returns or levels.
# The expected values below are the same under either reading.


def line(values, weeks=WEEKS):
    return list(zip(weeks, values))


def test_identical_lines_have_correlation_one():
    a = line([100.0, 102.0, 101.0, 105.0, 103.0])
    # x == y, so cov(x, y) = var(x) and r = var(x) / var(x) = 1
    assert correlation(a, list(a)) == pytest.approx(1.0)


def test_scaled_line_has_correlation_one():
    a = line([100.0, 102.0, 101.0, 105.0, 103.0])
    b = line([200.0, 204.0, 202.0, 210.0, 206.0])
    # b = 2a. As returns: y = 2x, so r = 1.
    # As levels: every ratio b[t]/b[t-1] equals a[t]/a[t-1], so y = x and r = 1.
    assert correlation(a, b) == pytest.approx(1.0)


def test_opposite_alternating_lines_have_correlation_minus_one():
    a = line([1.0, 2.0, 1.0, 2.0, 1.0])
    b = line([2.0, 1.0, 2.0, 1.0, 2.0])
    # As returns: y = 3 - x, so r = -1.
    # As levels: x = [1, -0.5, 1, -0.5], y = [-0.5, 1, -0.5, 1],
    # so y = 0.5 - x and r = -1.
    assert correlation(a, b) == pytest.approx(-1.0)


def test_weeks_only_one_line_has_are_ignored():
    a = line([1.0, 2.0, 1.0, 2.0, 1.0]) + [("2024-02-09", 50.0)]
    b = line([2.0, 1.0, 2.0, 1.0, 2.0]) + [("2024-02-16", 70.0)]
    # The five shared weeks give r = -1, as in the test above.
    # The later unshared weeks must not enter the calculation.
    assert correlation(a, b) == pytest.approx(-1.0)


def test_argument_order_does_not_matter():
    a = line([100.0, 102.0, 101.0, 105.0, 103.0])
    b = line([50.0, 49.0, 51.0, 52.0, 50.5])
    # Pearson r(x, y) = r(y, x)
    assert correlation(a, b) == pytest.approx(correlation(b, a))


def test_result_is_within_pearson_bounds():
    a = line([100.0, 102.0, 101.0, 105.0, 103.0])
    b = line([50.0, 49.0, 51.0, 52.0, 50.5])
    # Pearson r always lies in [-1, 1]
    result = correlation(a, b)
    assert -1.0 - 1e-12 <= result <= 1.0 + 1e-12


def test_lines_with_no_shared_week_have_no_correlation():
    a = line([100.0, 102.0, 101.0, 105.0, 103.0])
    other_weeks = ["2025-03-07", "2025-03-14", "2025-03-21", "2025-03-28", "2025-04-04"]
    b = line([100.0, 102.0, 101.0, 105.0, 103.0], other_weeks)
    # Zero shared weeks: there are no pairs to correlate
    assert correlation(a, b) is None


def test_constant_line_has_no_defined_correlation():
    a = line([100.0, 102.0, 101.0, 105.0, 103.0])
    b = line([5.0, 5.0, 5.0, 5.0, 5.0])
    # var(y) = 0 under either reading, so r = cov / 0 is undefined
    result = correlation(a, b)
    assert result is None or math.isnan(result)

# NOT SETTLED: whether each float is already a weekly return or a line level (price or value), Are returns to be computed by the function, and if so are they simple or log returns?
