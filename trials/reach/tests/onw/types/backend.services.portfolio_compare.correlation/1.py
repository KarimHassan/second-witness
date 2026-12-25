import numpy as np
import pytest

from backend.services.portfolio_compare import correlation

WEEKS = [
    "2024-01-05",
    "2024-01-12",
    "2024-01-19",
    "2024-01-26",
    "2024-02-02",
    "2024-02-09",
    "2024-02-16",
]


def line(values, weeks=WEEKS):
    return list(zip(weeks, values))


def test_identical_lines_correlate_perfectly():
    a = line([100.0, 103.0, 101.0, 108.0, 104.0])
    # A non-constant series against itself: r = cov(x, x) / var(x) = 1
    assert correlation(a, list(a)) == pytest.approx(1.0)


def test_positively_scaled_line_correlates_perfectly():
    a = line([100.0, 103.0, 101.0, 108.0, 104.0])
    b = line([200.0, 206.0, 202.0, 216.0, 208.0])
    # b = 2a. As returns, a positive scale keeps r = 1.
    # As levels, b has the same weekly returns as a, so r = 1.
    assert correlation(a, b) == pytest.approx(1.0)


def test_opposite_alternating_lines_correlate_negatively():
    a = line([100.0, 110.0, 100.0, 110.0, 100.0])
    b = line([110.0, 100.0, 110.0, 100.0, 110.0])
    # As returns: b = 210 - a, so r = -1.
    # As levels: a returns +1/10, -1/11, +1/10, -1/11
    #            b returns -1/11, +1/10, -1/11, +1/10, so r = -1.
    assert correlation(a, b) == pytest.approx(-1.0)


def test_value_is_pearson_correlation():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 1.0, 4.0, 3.0, 5.0])

    # Inputs read as returns: both means are 3
    # dx = -2, -1, 0, 1, 2; dy = -1, -2, 1, 0, 2
    # r = (2 + 2 + 0 + 0 + 4) / sqrt(10 * 10) = 0.8
    from_returns = 0.8
    # Inputs read as levels, simple returns:
    # x: 1, 1/2, 1/3, 1/4; y: -1/2, 3, -1/4, 2/3
    from_simple = np.corrcoef(x[1:] / x[:-1] - 1, y[1:] / y[:-1] - 1)[0, 1]
    # Inputs read as levels, log returns: ln(v[t] / v[t-1])
    from_log = np.corrcoef(np.diff(np.log(x)), np.diff(np.log(y)))[0, 1]

    result = correlation(line(x.tolist()), line(y.tolist()))

    assert any(
        result == pytest.approx(expected)
        for expected in (from_returns, from_simple, from_log)
    )


def test_argument_order_does_not_matter():
    a = line([1.0, 2.0, 3.0, 4.0, 5.0])
    b = line([2.0, 1.0, 4.0, 3.0, 5.0])
    # Pearson is symmetric: r(a, b) = r(b, a)
    assert correlation(a, b) == pytest.approx(correlation(b, a))


def test_result_is_within_pearson_range():
    a = line([5.0, 9.0, 4.0, 8.0, 6.0, 7.0, 3.0])
    b = line([2.0, 3.0, 7.0, 4.0, 9.0, 5.0, 6.0])
    result = correlation(a, b)
    # Pearson r always lies in [-1, 1]
    assert -1.0 - 1e-12 <= result <= 1.0 + 1e-12


def test_weeks_held_by_only_one_line_are_ignored():
    shared = WEEKS[1:6]
    a_shared = line([1.0, 2.0, 3.0, 4.0, 5.0], shared)
    b_shared = line([2.0, 1.0, 4.0, 3.0, 5.0], shared)
    a_extra = [(WEEKS[0], 50.0)] + a_shared
    b_extra = b_shared + [(WEEKS[6], 80.0)]
    # Only the five shared weeks count, so the extra entries change nothing
    assert correlation(a_extra, b_extra) == pytest.approx(
        correlation(a_shared, b_shared)
    )


def test_no_shared_weeks_gives_none():
    a = line([1.0, 3.0, 2.0], WEEKS[:3])
    b = line([2.0, 1.0, 4.0], WEEKS[3:6])
    # No week is in both lines, so there are no pairs to correlate
    assert correlation(a, b) is None


# NOT SETTLED: whether each float in `a` and `b` is already a weekly return or a line's level (and then whether returns are simple or log, and how a missing week is bridged), so what do the inputs hold and how are returns derived from them?
