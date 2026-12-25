import numpy as np
import pandas as pd
import pytest

from src.quantlib.microstructure import kyles_lambda


def test_exact_linear_relation_recovers_slope():
    flow = [1.0, 2.0, 3.0, 4.0]
    # dP = 2 + 0.5 * flow
    dp = [2.5, 3.0, 3.5, 4.0]
    # slope = 0.5
    assert kyles_lambda(dp, flow) == pytest.approx(0.5)


def test_noisy_data_gives_ols_slope():
    flow = [1, 2, 3, 4, 5]
    dp = [2, 4, 5, 4, 5]
    # mean flow = 3, mean dp = 4
    # Sxy = (-2)(-2) + (-1)(0) + 0(1) + 1(0) + 2(1) = 6
    # Sxx = 4 + 1 + 0 + 1 + 4 = 10; slope = 6 / 10 = 0.6
    assert kyles_lambda(dp, flow) == pytest.approx(0.6)


def test_fit_includes_intercept():
    flow = [1.0, 2.0, 3.0]
    dp = [12.0, 14.0, 16.0]
    # dp = 10 + 2 * flow, so slope = 2
    # a fit through the origin would give (12 + 28 + 48) / 14 = 6.2857
    assert kyles_lambda(dp, flow) == pytest.approx(2.0)


def test_signed_order_flow():
    flow = [-100.0, 50.0, 200.0, -150.0]
    dp = [-0.9, 0.6, 2.1, -1.4]
    # mean flow = 0
    # Sxy = 90 + 30 + 420 + 210 = 750
    # Sxx = 10000 + 2500 + 40000 + 22500 = 75000; slope = 0.01
    assert kyles_lambda(dp, flow) == pytest.approx(0.01)


def test_negative_slope_is_preserved():
    # dp = 4 - flow, so slope = -1
    assert kyles_lambda([3.0, 2.0, 1.0], [1.0, 2.0, 3.0]) == pytest.approx(-1.0)


def test_two_observations():
    # slope = (1 - (-3)) / (10 - (-10)) = 4 / 20 = 0.2
    assert kyles_lambda([1.0, -3.0], [10.0, -10.0]) == pytest.approx(0.2)


def test_constant_price_changes_give_zero_slope():
    # dp does not vary, so Sxy = 0
    assert kyles_lambda([0.5, 0.5, 0.5], [1.0, -2.0, 4.0]) == pytest.approx(0.0, abs=1e-12)


def test_small_magnitude_varying_flow_is_identified():
    # dp = 1e9 * flow, so slope = 1e9
    result = kyles_lambda([1.0, 2.0, 3.0], [1e-9, 2e-9, 3e-9])
    assert result == pytest.approx(1e9)


def test_large_flow_offset():
    # flow deviations = -1, 0, 1; dp deviations = -2, 0, 2
    # slope = 4 / 2 = 2
    result = kyles_lambda([0.0, 2.0, 4.0], [1e9, 1e9 + 1, 1e9 + 2])
    assert result == pytest.approx(2.0)


@pytest.mark.parametrize("container", [list, tuple, np.array, pd.Series])
def test_accepted_input_types(container):
    # dp = 1 + 3 * flow, so slope = 3
    dp = container([4.0, 7.0, 10.0])
    flow = container([1.0, 2.0, 3.0])
    result = kyles_lambda(dp, flow)
    assert isinstance(result, float)
    assert result == pytest.approx(3.0)


@pytest.mark.parametrize(
    "flow",
    [
        [0.0, 0.0, 0.0],
        [5.0, 5.0, 5.0],
        [-7.0, -7.0, -7.0],
        [0.1, 0.1, 0.1],
        [0.1] * 10,
        [1e8 + 0.1] * 7,
    ],
)
def test_non_varying_flow_returns_zero(flow):
    dp = [float(i) for i in range(len(flow))]
    # no variation in flow: documented return value is 0.0
    assert kyles_lambda(dp, flow) == 0.0


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        kyles_lambda([1.0, 2.0, 3.0], [1.0, 2.0])


@pytest.mark.parametrize("n", [0, 1])
def test_fewer_than_two_observations_raise(n):
    with pytest.raises(ValueError):
        kyles_lambda([1.0] * n, [1.0] * n)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_price_change_raises(bad):
    with pytest.raises(ValueError):
        kyles_lambda([1.0, bad, 3.0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_order_flow_raises(bad):
    with pytest.raises(ValueError):
        kyles_lambda([1.0, 2.0, 3.0], [1.0, bad, 3.0])


# LOOKS WRONG: the through-origin slope bias is stated as alpha * mean(flow) / var(flow), I would expect alpha * mean(flow) / (var(flow) + mean(flow)^2), because that slope is sum(x*y) / sum(x^2).

# NOT SETTLED: pandas Series with differing or reordered indexes could be paired by label or by position; which should the function use?
