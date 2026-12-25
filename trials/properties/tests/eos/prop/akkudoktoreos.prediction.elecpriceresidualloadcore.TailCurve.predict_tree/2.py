import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import TailCurve


class LinearTree:
    """Stand-in tree: price = 2 + 0.5 * (first column), in ct/kWh."""

    def predict(self, X):
        return 2.0 + 0.5 * np.asarray(X, dtype=float)[:, 0]


class DecreasingTree:
    """Stand-in tree: price = 50 - 0.5 * (first column), in ct/kWh."""

    def predict(self, X):
        return 50.0 - 0.5 * np.asarray(X, dtype=float)[:, 0]


def make_X(residual, hour=12, weekday=2):
    n = len(residual)
    return pd.DataFrame(
        {
            "residual_load_gw": np.asarray(residual, dtype=float),
            "hour": np.full(n, hour),
            "weekday": np.full(n, weekday),
        }
    )


def make_curve(tree=None, knee_gw=40.0, base=10.0, intercept=0.0, growth=0.1):
    return TailCurve(
        tree if tree is not None else LinearTree(),
        knee_gw=knee_gw,
        base=base,
        intercept=intercept,
        growth=growth,
    )


def test_returns_one_dimensional_numpy_array_with_one_price_per_row():
    result = make_curve().predict_tree(make_X([10.0, 30.0, 50.0, 70.0]))
    assert isinstance(result, np.ndarray)
    assert result.shape == (4,)


def test_below_knee_returns_tree_prices():
    result = make_curve().predict_tree(make_X([0.0, 10.0, 30.0]))
    # 2 + 0.5*0 = 2; 2 + 0.5*10 = 7; 2 + 0.5*30 = 17
    np.testing.assert_allclose(result, [2.0, 7.0, 17.0])


def test_above_knee_returns_tree_prices_without_upper_branch():
    result = make_curve().predict_tree(make_X([50.0, 60.0, 80.0]))
    # tree: 2 + 0.5*50 = 27; 2 + 0.5*60 = 32; 2 + 0.5*80 = 42
    # the line would be higher at 60: 10*exp(0 + 0.1*20) = 73.9, and at 80: 10*exp(4) = 546.0
    np.testing.assert_allclose(result, [27.0, 32.0, 42.0])


def test_tree_that_falls_above_knee_is_left_unchanged():
    result = make_curve(tree=DecreasingTree()).predict_tree(make_X([40.0, 60.0, 80.0]))
    # 50 - 0.5*40 = 30; 50 - 0.5*60 = 20; 50 - 0.5*80 = 10
    np.testing.assert_allclose(result, [30.0, 20.0, 10.0])


def test_negative_tree_prices_are_preserved():
    result = make_curve().predict_tree(make_X([-20.0, -10.0]))
    # 2 + 0.5*(-20) = -8; 2 + 0.5*(-10) = -3
    np.testing.assert_allclose(result, [-8.0, -3.0])


def test_row_order_is_preserved():
    result = make_curve().predict_tree(make_X([70.0, 10.0, 50.0]))
    # 2 + 35 = 37; 2 + 5 = 7; 2 + 25 = 27
    np.testing.assert_allclose(result, [37.0, 7.0, 27.0])


@pytest.mark.parametrize(
    "knee_gw, base, intercept, growth",
    [
        (20.0, 10.0, 0.0, 0.1),
        (40.0, 100.0, 1.0, 0.2),
        (55.0, 5.0, -0.5, 0.05),
    ],
)
def test_upper_branch_parameters_do_not_affect_tree_prices(knee_gw, base, intercept, growth):
    curve = make_curve(knee_gw=knee_gw, base=base, intercept=intercept, growth=growth)
    result = curve.predict_tree(make_X([30.0, 60.0]))
    # 2 + 0.5*30 = 17; 2 + 0.5*60 = 32, whatever the line is
    np.testing.assert_allclose(result, [17.0, 32.0])


def test_input_frame_is_not_modified():
    X = make_X([10.0, 60.0])
    original = X.copy()
    make_curve().predict_tree(X)
    pd.testing.assert_frame_equal(X, original)


# LOOKS WRONG: "above it never flatter than its own line" is stated, I would expect "never below its own line", because max(tree, line) is flat where a flat tree lies above the line.
# LOOKS WRONG: "The curve is monotone in the residual load" is stated, I would expect this only for a non-decreasing tree and growth >= 0, because max(tree, line) can otherwise fall and the constructor states neither condition.
# NOT SETTLED: the columns of X are only referred to as "see _curve_X"; which column names, order and units must a caller supply?
