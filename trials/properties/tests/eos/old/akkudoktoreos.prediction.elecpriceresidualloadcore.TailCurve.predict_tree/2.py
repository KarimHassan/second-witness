import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import TailCurve


class FixedTree:
    """Stand-in regressor that returns one preset price (ct/kWh) per row."""

    def __init__(self, prices):
        self.prices = np.asarray(prices, dtype=float)

    def predict(self, X):
        assert len(X) == len(self.prices)
        return self.prices.copy()


class LoadTree:
    """Stand-in regressor: price = 0.1 * residual load (first column)."""

    def predict(self, X):
        return 0.1 * np.asarray(X, dtype=float)[:, 0]


def make_X(residual_gw):
    n = len(residual_gw)
    return pd.DataFrame(
        {
            "residual_gw": np.asarray(residual_gw, dtype=float),
            "hour": np.arange(n) % 24,
            "weekday": np.arange(n) % 7,
        }
    )


def make_curve(tree, knee_gw=40.0, base=10.0, intercept=0.0, growth=0.1):
    return TailCurve(tree, knee_gw=knee_gw, base=base, intercept=intercept, growth=growth)


def test_predict_tree_returns_tree_prices_below_knee():
    curve = make_curve(FixedTree([3.0, 5.0, 7.0]))
    result = curve.predict_tree(make_X([10.0, 20.0, 30.0]))
    # all loads < 40 GW, so the tree prices come back unchanged
    np.testing.assert_allclose(result, [3.0, 5.0, 7.0])


def test_predict_tree_omits_upper_branch_above_knee():
    curve = make_curve(FixedTree([1.0, 2.0]))
    result = curve.predict_tree(make_X([50.0, 60.0]))
    # the upper branch would give 10*exp(0.1*10) = 27.18 and 10*exp(0.1*20) = 73.89;
    # predict_tree must return the tree values 1.0 and 2.0
    np.testing.assert_allclose(result, [1.0, 2.0])


def test_predict_tree_keeps_tree_prices_above_the_line():
    curve = make_curve(FixedTree([100.0, 200.0]))
    result = curve.predict_tree(make_X([50.0, 60.0]))
    # tree values 100 and 200 exceed the line (27.18, 73.89) and are returned as they are
    np.testing.assert_allclose(result, [100.0, 200.0])


def test_predict_tree_preserves_negative_and_zero_prices():
    curve = make_curve(FixedTree([-5.0, 0.0, -0.5]))
    result = curve.predict_tree(make_X([-10.0, 45.0, 80.0]))
    # plain tree output: no clipping and no replacement by the upper branch
    np.testing.assert_allclose(result, [-5.0, 0.0, -0.5])


def test_predict_tree_preserves_row_order_with_mixed_loads():
    curve = make_curve(LoadTree())
    result = curve.predict_tree(make_X([70.0, 10.0, 55.0, 25.0]))
    # 0.1*70 = 7.0, 0.1*10 = 1.0, 0.1*55 = 5.5, 0.1*25 = 2.5
    np.testing.assert_allclose(result, [7.0, 1.0, 5.5, 2.5])


@pytest.mark.parametrize(
    "knee_gw, base, intercept, growth",
    [
        (0.0, 10.0, 0.0, 0.1),
        (40.0, 1000.0, 2.0, 0.5),
        (100.0, 10.0, -1.0, 0.0),
    ],
)
def test_predict_tree_does_not_depend_on_line_parameters(knee_gw, base, intercept, growth):
    curve = make_curve(LoadTree(), knee_gw, base, intercept, growth)
    result = curve.predict_tree(make_X([20.0, 60.0]))
    # 0.1*20 = 2.0, 0.1*60 = 6.0 for every choice of line
    np.testing.assert_allclose(result, [2.0, 6.0])


def test_predict_tree_returns_one_value_per_row():
    curve = make_curve(LoadTree())
    result = curve.predict_tree(make_X([10.0, 20.0, 30.0, 40.5, 50.0]))
    # 5 input rows give a one-dimensional array of 5 prices
    assert isinstance(result, np.ndarray)
    assert result.shape == (5,)


# LOOKS WRONG: "above it never flatter than its own line", I would expect only "never below its line", because max(tree, line) is flatter than the line wherever a flat tree lies above it.
# LOOKS WRONG: "The curve is monotone in the residual load", I would expect this only for a non-decreasing tree and growth >= 0, because neither is stated as a requirement and max() does not make an arbitrary tree monotone.
# NOT SETTLED: the columns of X (only "see _curve_X") and the interface of `tree` are not given; which column names, order and units must X have, and which method of `tree` is called?
