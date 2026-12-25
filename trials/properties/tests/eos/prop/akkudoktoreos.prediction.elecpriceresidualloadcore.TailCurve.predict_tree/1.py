import re

import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import TailCurve

KNEE = 40.0
BASE = 10.0
INTERCEPT = 0.1
GROWTH = 0.05


class StubTree:
    """Tree stand-in that returns one constant, or one given price per row."""

    def __init__(self, prices):
        self.prices = prices

    def predict(self, X):
        if np.isscalar(self.prices):
            return np.full(len(X), float(self.prices))
        return np.array(self.prices, dtype=float)


def make_curve(prices):
    return TailCurve(StubTree(prices), KNEE, BASE, INTERCEPT, GROWTH)


def find_columns():
    """Find the columns of X, which the documentation does not list.

    Missing names are taken from the lookup errors. The residual load column is the
    one that lifts the price above a low constant tree when it is raised on its own.
    """
    curve = TailCurve(StubTree(1.0), KNEE, 1.0, 0.0, 0.5)
    columns = []
    for _ in range(30):
        try:
            curve.predict(pd.DataFrame({name: [0.0] for name in columns}, index=[0]))
            break
        except (KeyError, AttributeError) as error:
            names = re.findall(r"'([^']+)'", str(error))
            ignored = {"object", "str", "string", "DataFrame", "Series", *columns}
            new = [name for name in dict.fromkeys(names) if name not in ignored]
            if not new:
                raise
            columns.extend(new)
    for name in columns:
        X = pd.DataFrame({other: [0.0] for other in columns})
        X[name] = 60.0
        # line at r = 60: 1 * exp(0 + 0.5 * 20) = 22026, far above the tree price of 1
        if curve.predict(X)[0] > 2.0:
            return columns, name
    pytest.fail(f"could not identify the residual load column among {columns}")


def make_X(residual):
    columns, residual_name = find_columns()
    X = pd.DataFrame({name: np.zeros(len(residual)) for name in columns})
    X[residual_name] = np.array(residual, dtype=float)
    return X


def test_upper_branch_follows_line_when_tree_is_lower():
    result = make_curve(5.0).predict(make_X([41.0, 50.0, 60.0]))
    expected = [
        11.618342,  # 10 * exp(0.1 + 0.05 * 1) = 10 * exp(0.15)
        18.221188,  # 10 * exp(0.1 + 0.05 * 10) = 10 * exp(0.6)
        30.041660,  # 10 * exp(0.1 + 0.05 * 20) = 10 * exp(1.1)
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_tree_wins_above_knee_when_higher_than_line():
    result = make_curve(100.0).predict(make_X([41.0, 50.0, 60.0]))
    # max(100, 11.62), max(100, 18.22), max(100, 30.04)
    np.testing.assert_allclose(result, [100.0, 100.0, 100.0])


def test_maximum_is_taken_row_by_row():
    result = make_curve(25.0).predict(make_X([60.0, 41.0, 50.0]))
    # max(25, 30.041660), max(25, 11.618342), max(25, 18.221188)
    np.testing.assert_allclose(result, [30.041660, 25.0, 25.0], rtol=1e-6)


def test_below_knee_tree_is_unchanged():
    result = make_curve(5.0).predict(make_X([10.0, 30.0, 39.0]))
    # the line at r = 30 is 10 * exp(-0.4) = 6.70 > 5, but it must not apply below the knee
    np.testing.assert_allclose(result, [5.0, 5.0, 5.0])


def test_negative_tree_price_below_knee_is_kept():
    result = make_curve(-2.0).predict(make_X([0.0, 20.0]))
    # below the knee the tree is unchanged, also for negative prices
    np.testing.assert_allclose(result, [-2.0, -2.0])


def test_negative_tree_price_above_knee_is_replaced_by_line():
    result = make_curve(-2.0).predict(make_X([50.0]))
    # max(-2, 10 * exp(0.6)) = 18.221188
    np.testing.assert_allclose(result, [18.221188], rtol=1e-6)


def test_predict_tree_returns_tree_everywhere():
    result = make_curve([1.0, 2.0, 3.0]).predict_tree(make_X([20.0, 50.0, 60.0]))
    # no upper branch, so exactly the tree prices
    np.testing.assert_allclose(result, [1.0, 2.0, 3.0])


def test_curve_is_monotone_for_monotone_tree():
    residual = np.linspace(0.0, 80.0, 81)
    tree = np.linspace(-3.0, 20.0, 81)
    result = make_curve(tree).predict(make_X(residual))
    # non-decreasing tree and increasing line give a non-decreasing maximum
    assert np.all(np.diff(result) >= -1e-9)


def test_curve_is_nowhere_below_tree():
    residual = [0.0, 30.0, 45.0, 55.0, 70.0]
    tree = [-5.0, 8.0, 50.0, 1.0, 45.0]
    result = make_curve(tree).predict(make_X(residual))
    assert np.all(result >= np.array(tree) - 1e-9)


def test_line_does_not_depend_on_hour_or_weekday():
    X = make_X([50.0, 50.0])
    for name in X.columns:
        if "hour" in name.lower() or "weekday" in name.lower():
            X[name] = [1, 5]
    result = make_curve(5.0).predict(X)
    # both rows: 10 * exp(0.6) = 18.221188
    np.testing.assert_allclose(result, [18.221188, 18.221188], rtol=1e-6)


# LOOKS WRONG: "above the knee never flatter than its own line", expected a curve whose slope is at least the line's, but max(tree(r), line) is flat wherever a constant tree segment lies above the line.
# LOOKS WRONG: "the curve is monotone in the residual load", expected this only for a tree that is itself monotone, since max(tree, line) falls where a falling tree lies above the line and nothing given constrains the tree.
# NOT SETTLED: the columns of X are only referred to as "see _curve_X", so which column or combination gives the residual load, and in what unit, should be documented for `predict`.
