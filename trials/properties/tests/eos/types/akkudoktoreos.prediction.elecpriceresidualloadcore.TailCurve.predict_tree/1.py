import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import TailCurve


class StubTree:
    """Deterministic tree: price = slope * residual load + offset (ct/kWh).

    The residual load is read as the largest value in each row. All test residual
    loads exceed any hour (<= 23) or weekday (<= 6), so column order does not matter.
    """

    def __init__(self, slope=0.1, offset=0.0):
        self.slope = slope
        self.offset = offset

    def predict(self, X):
        r = np.asarray(X, dtype=float).max(axis=1)
        return self.slope * r + self.offset


def make_X(residuals, hour=12, weekday=2):
    n = len(residuals)
    return pd.DataFrame(
        {
            "residual_gw": np.asarray(residuals, dtype=float),
            "hour": np.full(n, hour),
            "weekday": np.full(n, weekday),
        }
    )


def make_curve(tree, knee_gw=40.0, base=10.0, intercept=0.0, growth=0.1):
    return TailCurve(tree, knee_gw, base, intercept, growth)


def test_below_knee_returns_tree_prices():
    curve = make_curve(StubTree())
    result = curve.predict_tree(make_X([25.0, 30.0, 35.0]))
    # 0.1*25 = 2.5, 0.1*30 = 3.0, 0.1*35 = 3.5
    np.testing.assert_allclose(result, [2.5, 3.0, 3.5])


def test_above_knee_upper_branch_is_not_applied():
    curve = make_curve(StubTree())
    result = curve.predict_tree(make_X([50.0, 60.0, 80.0]))
    # tree: 0.1*50 = 5, 0.1*60 = 6, 0.1*80 = 8
    # (the line would give 10*e^1 = 27.18, 10*e^2 = 73.89, 10*e^4 = 545.98)
    np.testing.assert_allclose(result, [5.0, 6.0, 8.0])


def test_rows_on_both_sides_of_knee_keep_their_order():
    curve = make_curve(StubTree())
    result = curve.predict_tree(make_X([70.0, 25.0, 55.0, 35.0]))
    # 0.1*70 = 7, 0.1*25 = 2.5, 0.1*55 = 5.5, 0.1*35 = 3.5
    np.testing.assert_allclose(result, [7.0, 2.5, 5.5, 3.5])


def test_tree_above_the_line_is_returned_unchanged():
    curve = make_curve(StubTree(offset=1000.0))
    result = curve.predict_tree(make_X([50.0, 60.0]))
    # 0.1*50 + 1000 = 1005, 0.1*60 + 1000 = 1006
    np.testing.assert_allclose(result, [1005.0, 1006.0])


def test_falling_tree_is_not_made_monotone():
    curve = make_curve(StubTree(slope=-0.1, offset=10.0))
    result = curve.predict_tree(make_X([30.0, 50.0, 70.0]))
    # 10 - 0.1*30 = 7, 10 - 0.1*50 = 5, 10 - 0.1*70 = 3
    np.testing.assert_allclose(result, [7.0, 5.0, 3.0])


def test_negative_tree_prices_are_preserved():
    curve = make_curve(StubTree(offset=-10.0))
    result = curve.predict_tree(make_X([30.0, 60.0]))
    # 0.1*30 - 10 = -7, 0.1*60 - 10 = -4
    np.testing.assert_allclose(result, [-7.0, -4.0])


@pytest.mark.parametrize(
    "knee_gw, base, intercept, growth",
    [
        (26.0, 10.0, 0.0, 0.1),
        (40.0, 500.0, 2.0, 0.5),
        (90.0, 1.0, -1.0, 0.01),
    ],
)
def test_result_does_not_depend_on_line_parameters(knee_gw, base, intercept, growth):
    curve = make_curve(StubTree(), knee_gw, base, intercept, growth)
    result = curve.predict_tree(make_X([30.0, 60.0]))
    # 0.1*30 = 3, 0.1*60 = 6
    np.testing.assert_allclose(result, [3.0, 6.0])


def test_returns_one_dimensional_array_with_one_price_per_row():
    curve = make_curve(StubTree())
    result = curve.predict_tree(make_X([30.0, 45.0, 60.0, 75.0, 90.0]))
    assert isinstance(result, np.ndarray)
    assert result.shape == (5,)


def test_input_frame_is_not_modified():
    curve = make_curve(StubTree())
    X = make_X([30.0, 60.0])
    original = X.copy()
    curve.predict_tree(X)
    pd.testing.assert_frame_equal(X, original)


# LOOKS WRONG: "The curve is monotone in the residual load", I would expect this only if the tree is itself monotone, because max(tree(r), increasing line) can still fall where a falling tree lies above the line.
# LOOKS WRONG: "above it never flatter than its own line", I would expect "never below its own line", because max(tree, line) is flat wherever a flat tree lies above the line.

# NOT SETTLED: the column names and order of X are only referred to as "see _curve_X", so which columns must a caller supply for residual load, hour and weekday?
