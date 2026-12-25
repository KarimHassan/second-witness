import numpy as np
import pandas as pd
import pytest

from src.quantlib.microstructure import kyles_lambda


def test_exact_linear_relation_with_intercept():
    flow = [1.0, 2.0, 3.0, 4.0]
    dp = [2.5, 3.0, 3.5, 4.0]  # 2 + 0.5 * flow
    assert kyles_lambda(dp, flow) == pytest.approx(0.5)  # slope = 0.5


def test_noisy_data_gives_ols_slope():
    flow = [1.0, 2.0, 3.0, 4.0]
    dp = [1.0, 3.0, 2.0, 5.0]
    # mean flow = 2.5, mean dp = 2.75
    # Sxy = 2.625 - 0.125 - 0.375 + 3.375 = 5.5
    # Sxx = 2.25 + 0.25 + 0.25 + 2.25 = 5
    assert kyles_lambda(dp, flow) == pytest.approx(1.1)  # 5.5 / 5


def test_non_zero_mean_flow_is_not_fit_through_origin():
    flow = [10.0, 11.0, 12.0]
    dp = [5.0, 5.2, 5.4]
    # Sxy = (-1)(-0.2) + 0 + (1)(0.2) = 0.4; Sxx = 2
    assert kyles_lambda(dp, flow) == pytest.approx(0.2)  # 0.4 / 2


def test_negative_slope():
    flow = [-2.0, 0.0, 2.0]
    dp = [3.0, 1.0, -1.0]
    # Sxy = (-2)(2) + 0 + (2)(-2) = -8; Sxx = 8
    assert kyles_lambda(dp, flow) == pytest.approx(-1.0)  # -8 / 8


def test_two_observations():
    flow = [-100.0, 300.0]
    dp = [-0.5, 1.5]
    # (1.5 - (-0.5)) / (300 - (-100)) = 2 / 400
    assert kyles_lambda(dp, flow) == pytest.approx(0.005)


def test_integer_inputs():
    flow = np.array([0, 1, 2])
    dp = np.array([0, 0, 1])
    # Sxy = (-1)(-1/3) + 0 + (1)(2/3) = 1; Sxx = 2
    assert kyles_lambda(dp, flow) == pytest.approx(0.5)  # 1 / 2


def test_pandas_series_with_shared_index():
    index = pd.date_range("2020-01-01", periods=4)
    flow = pd.Series([1.0, 2.0, 3.0, 4.0], index=index)
    dp = pd.Series([1.0, 3.0, 2.0, 5.0], index=index)
    assert kyles_lambda(dp, flow) == pytest.approx(1.1)  # 5.5 / 5


def test_returns_python_float():
    result = kyles_lambda(np.array([1.0, 2.0, 4.0]), np.array([1.0, 2.0, 3.0]))
    assert isinstance(result, float)
    # Sxy = (-1)(-4/3) + 0 + (1)(5/3) = 3; Sxx = 2
    assert result == pytest.approx(1.5)  # 3 / 2


def test_constant_price_changes_give_zero_slope():
    # every dp deviation is 0, so Sxy = 0
    assert kyles_lambda([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "flow",
    [
        [0.0, 0.0, 0.0],
        [5.0, 5.0, 5.0],
        [0.1, 0.1, 0.1],
        [-0.7] * 7,
        [1e9 + 0.1] * 6,
    ],
)
def test_constant_flow_returns_zero(flow):
    dp = [float(i * i) for i in range(len(flow))]
    assert kyles_lambda(dp, flow) == 0.0  # no variation, documented 0.0


def test_small_but_varying_flow_is_identified():
    flow = [1e-6, 2e-6, 3e-6]
    dp = [2e-6, 4e-6, 6e-6]  # 2 * flow
    assert kyles_lambda(dp, flow) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "dp, flow",
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, 2.0, 3.0]),
    ],
)
def test_mismatched_shapes_raise(dp, flow):
    with pytest.raises(ValueError):
        kyles_lambda(dp, flow)


@pytest.mark.parametrize("values", [[], [1.0]])
def test_fewer_than_two_observations_raise(values):
    with pytest.raises(ValueError):
        kyles_lambda(values, values)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_price_change_raises(bad):
    with pytest.raises(ValueError):
        kyles_lambda([1.0, bad, 3.0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_order_flow_raises(bad):
    with pytest.raises(ValueError):
        kyles_lambda([1.0, 2.0, 3.0], [1.0, bad, 3.0])


# LOOKS WRONG: the through-origin slope bias is stated as alpha * mean(flow) / var(flow), but it should be alpha * mean(flow) / mean(flow**2), because that slope is sum(x*y) / sum(x**2) = lambda + alpha * mean(x) / mean(x**2) for noise-free data.

# NOT SETTLED: pandas Series with differing or reordered indexes could be paired by position or by label; which should the function do?
