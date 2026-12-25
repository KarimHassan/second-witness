import numpy as np
import pandas as pd
import pytest

from akkudoktoreos.prediction.elecpriceresidualloadcore import TailCurve


class StubTree:
    """Tree stand-in with known prices in ct/kWh, one per row, in row order."""

    def __init__(self, prices):
        self.prices = np.asarray(prices, dtype=float)

    def predict(self, X, *args, **kwargs):
        assert len(X) == len(self.prices)
        return self.prices.copy()


def make_X(n):
    # The stub ignores the contents; only the number of rows matters here.
    return pd.DataFrame({"residual_load_gw": np.linspace(10.0, 90.0, n)})


def test_predict_tree_returns_tree_prices_unchanged():
    prices = [8.5, 3.25, 12.0, 0.0, 7.75]  # ct/kWh, deliberately unsorted
    curve = TailCurve(StubTree(prices), knee_gw=50.0, base=10.0, intercept=0.0, growth=0.05)

    result = curve.predict_tree(make_X(5))

    # plain tree prices: same values, same order, no scaling
    np.testing.assert_allclose(result, [8.5, 3.25, 12.0, 0.0, 7.75])


def test_predict_tree_returns_one_dimensional_array_with_one_price_per_row():
    curve = TailCurve(StubTree([1.0, 2.0, 3.0]), knee_gw=50.0, base=10.0, intercept=0.0, growth=0.05)

    result = curve.predict_tree(make_X(3))

    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)  # 3 rows -> 3 prices


def test_predict_tree_single_row():
    curve = TailCurve(StubTree([6.4]), knee_gw=50.0, base=10.0, intercept=0.0, growth=0.05)

    result = curve.predict_tree(make_X(1))

    np.testing.assert_allclose(result, [6.4])  # the tree's only price


def test_predict_tree_omits_upper_branch_when_all_rows_are_above_knee():
    # All r in [10, 90] GW exceed knee 0 GW. With growth >= 0 the line is at least
    # 100 * exp(0 + 0.1 * (10 - 0)) = 100 * e = 271.8 ct/kWh, far above the tree.
    curve = TailCurve(StubTree([5.0, 6.0, 7.0]), knee_gw=0.0, base=100.0, intercept=0.0, growth=0.1)

    result = curve.predict_tree(make_X(3))

    np.testing.assert_allclose(result, [5.0, 6.0, 7.0])  # tree only, not max(tree, line)


def test_predict_tree_keeps_negative_prices():
    # The line base * exp(...) is positive for base > 0, so it must not lift these.
    curve = TailCurve(StubTree([-4.0, -0.5]), knee_gw=0.0, base=10.0, intercept=0.0, growth=0.05)

    result = curve.predict_tree(make_X(2))

    np.testing.assert_allclose(result, [-4.0, -0.5])  # tree prices, sign preserved


@pytest.mark.parametrize(
    "knee_gw, base, intercept, growth",
    [
        (0.0, 1.0, 0.0, 0.0),
        (50.0, 10.0, 0.5, 0.05),
        (200.0, 100.0, 2.0, 0.2),
    ],
)
def test_predict_tree_does_not_depend_on_upper_branch_parameters(knee_gw, base, intercept, growth):
    curve = TailCurve(StubTree([4.0, 9.0, 2.0]), knee_gw, base, intercept, growth)

    result = curve.predict_tree(make_X(3))

    np.testing.assert_allclose(result, [4.0, 9.0, 2.0])  # same tree, same prices


# LOOKS WRONG: "above the knee never flatter than its own line", but max(tree(r), line(r)) is expected to be flat wherever a flat tree step lies above the line, because a maximum does not enforce a minimum slope.
# LOOKS WRONG: "the curve is monotone in the residual load", but this needs a non-decreasing tree, growth >= 0 and base >= 0, none of which is stated as a requirement or guarantee on the constructor's inputs.

# NOT SETTLED: the columns of X are only referred to as "see _curve_X", so which column names, order and units must a caller supply?
