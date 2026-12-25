import re
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import TailCurve

KNEE = 40.0
BASE = 10.0
INTERCEPT = 0.1
GROWTH = 0.05
VERY_LOW = -1000.0


class StubTree:
    """Stands in for the fitted tree and returns preset prices, one per row."""

    def __init__(self, prices):
        self.prices = prices

    def predict(self, X):
        if np.isscalar(self.prices):
            return np.full(len(X), float(self.prices))
        assert len(X) == len(self.prices)
        return np.array(self.prices, dtype=float)


def make_curve(prices):
    return TailCurve(StubTree(prices), KNEE, BASE, INTERCEPT, GROWTH)


@lru_cache(maxsize=None)
def input_columns():
    """Find the input columns at run time, because the outline does not name them.

    Returns (all columns, residual load column).
    """
    curve = make_curve(VERY_LOW)
    columns = []
    for _ in range(10):
        frame = pd.DataFrame({name: [0.0] for name in columns}, index=[0])
        try:
            curve.predict(frame)
            break
        except KeyError as error:
            new = [n for n in re.findall(r"'([^']*)'", str(error)) if n not in columns]
            if not new:
                pytest.fail(f"cannot determine the input columns: {error}")
            columns.extend(new)
        except IndexError:
            columns.append(f"column_{len(columns)}")

    # The residual load is the column which lifts the price off the very low tree.
    for candidate in columns:
        frame = pd.DataFrame({name: [60.0 if name == candidate else 0.0] for name in columns})
        if np.asarray(curve.predict(frame))[0] > VERY_LOW:
            return tuple(columns), candidate
    pytest.fail(f"no residual load column found among {columns}")


def make_X(residuals, other=0.0):
    columns, residual_column = input_columns()
    n = len(residuals)
    data = {name: np.broadcast_to(np.asarray(other, dtype=float), n).copy() for name in columns}
    data[residual_column] = np.asarray(residuals, dtype=float)
    return pd.DataFrame(data)


def test_upper_branch_follows_the_exponential_line():
    result = make_curve(1.0).predict(make_X([45.0, 50.0, 60.0]))
    expected = [
        14.190675,  # 10 * exp(0.1 + 0.05 * (45 - 40)) = 10 * exp(0.35)
        18.221188,  # 10 * exp(0.1 + 0.05 * (50 - 40)) = 10 * exp(0.60)
        30.041660,  # 10 * exp(0.1 + 0.05 * (60 - 40)) = 10 * exp(1.10)
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_tree_wins_where_it_is_above_the_line():
    result = make_curve(25.0).predict(make_X([50.0, 60.0]))
    expected = [
        25.0,  # max(25, 10 * exp(0.6) = 18.221188)
        30.041660,  # max(25, 10 * exp(1.1) = 30.041660)
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_tree_is_unchanged_below_the_knee():
    prices = [-3.0, 0.0, 2.5, 4.0]  # all below the knee, so returned as they are
    result = make_curve(prices).predict(make_X([-10.0, 0.0, 20.0, 39.0]))
    np.testing.assert_allclose(result, prices)


def test_mixed_rows_are_treated_individually():
    result = make_curve([5.0, 5.0, 40.0]).predict(make_X([30.0, 50.0, 60.0]))
    expected = [
        5.0,  # 30 < 40: tree
        18.221188,  # max(5, 10 * exp(0.6))
        40.0,  # max(40, 10 * exp(1.1) = 30.041660)
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_line_does_not_depend_on_hour_or_weekday():
    X = make_X([50.0, 50.0, 50.0], other=[0.0, 3.0, 6.0])
    result = make_curve(1.0).predict(X)
    np.testing.assert_allclose(result, [18.221188] * 3, rtol=1e-6)  # 10 * exp(0.6)


def test_predict_tree_returns_tree_everywhere():
    prices = [1.0, 2.0, 3.0]  # no upper branch, even above the knee
    result = make_curve(prices).predict_tree(make_X([30.0, 50.0, 100.0]))
    np.testing.assert_allclose(result, prices)


def test_curve_is_monotone_and_not_below_a_monotone_tree():
    residuals = np.linspace(0.0, 80.0, 81)
    prices = list(np.floor(residuals / 10.0) * 4.0)  # non-decreasing step function
    curve = make_curve(prices)
    X = make_X(residuals)
    result = np.asarray(curve.predict(X))
    assert np.all(np.diff(result) >= -1e-9)
    assert np.all(result >= np.asarray(curve.predict_tree(X)) - 1e-9)


# LOOKS WRONG: "above it never flatter than its own line", I would expect "above it never below its own line", because max(tree, line) is flat wherever a flat tree lies above the rising line.
# LOOKS WRONG: "The curve is monotone in the residual load" is stated without conditions, I would expect it to require a non-decreasing tree, base >= 0 and growth >= 0, because max(tree, line) is otherwise not necessarily monotone.

# NOT SETTLED: the column names and order of X are only referred to as `_curve_X`; which columns must a caller supply, and which one holds the residual load in GW?
