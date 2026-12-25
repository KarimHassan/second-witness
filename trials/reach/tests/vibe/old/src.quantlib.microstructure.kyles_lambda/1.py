import numpy as np
import pandas as pd
import pytest

from src.quantlib.microstructure import kyles_lambda


def test_exact_linear_relation_through_origin():
    flow = [1.0, 2.0, 3.0, 4.0]
    dp = [2.0, 4.0, 6.0, 8.0]
    # dP = 2 * flow exactly, so lambda = 2
    assert kyles_lambda(dp, flow) == pytest.approx(2.0)


def test_intercept_is_fitted():
    flow = [1.0, 2.0, 3.0]
    dp = [7.0, 9.0, 11.0]
    # dP = 5 + 2 * flow, so lambda = 2
    # (a fit through the origin would give 58/14)
    assert kyles_lambda(dp, flow) == pytest.approx(2.0)


def test_noisy_data_zero_mean_flow():
    flow = [-2.0, -1.0, 0.0, 1.0, 2.0]
    dp = [-3.0, -1.0, 0.0, 2.0, 2.0]
    # means are 0 and 0; Sxy = 6+1+0+2+4 = 13; Sxx = 10; lambda = 1.3
    assert kyles_lambda(dp, flow) == pytest.approx(1.3)


def test_noisy_data_nonzero_means():
    flow = [1.0, 2.0, 3.0, 6.0]
    dp = [2.0, 1.0, 4.0, 5.0]
    # means 3 and 3; dx = [-2,-1,0,3]; dy = [-1,-2,1,2]
    # Sxy = 2+2+0+6 = 10; Sxx = 4+1+0+9 = 14; lambda = 10/14
    assert kyles_lambda(dp, flow) == pytest.approx(10.0 / 14.0)


def test_negative_slope_is_preserved():
    flow = [10.0, -10.0, 30.0, -30.0]
    dp = [-5.0, 5.0, -15.0, 15.0]
    # dP = -0.5 * flow, so lambda = -0.5
    assert kyles_lambda(dp, flow) == pytest.approx(-0.5)


def test_two_observations():
    flow = [100.0, 300.0]
    dp = [1.0, 2.0]
    # lambda = (2 - 1) / (300 - 100) = 0.005
    assert kyles_lambda(dp, flow) == pytest.approx(0.005)


def test_constant_price_changes_give_zero_slope():
    # dy = 0 everywhere, so Sxy = 0 and lambda = 0
    assert kyles_lambda([3.0, 3.0, 3.0], [1.0, 2.0, 5.0]) == pytest.approx(0.0, abs=1e-12)


def test_large_flow_offset():
    flow = [1e9, 1e9 + 1.0, 1e9 + 2.0]
    dp = [0.0, 3.0, 6.0]
    # dP rises 3 per unit of flow, so lambda = 3
    assert kyles_lambda(dp, flow) == pytest.approx(3.0)


def test_small_but_varying_flow_is_identified():
    flow = [1e-9, 2e-9, 3e-9]
    dp = [1.0, 2.0, 3.0]
    # lambda = 1 / 1e-9 = 1e9
    assert kyles_lambda(dp, flow) == pytest.approx(1e9)


@pytest.mark.parametrize(
    "flow",
    [
        [0.0, 0.0, 0.0],
        [5.0, 5.0, 5.0],
        [0.1, 0.1, 0.1],
        [-0.7] * 7,
        [123456.789] * 11,
    ],
)
def test_non_varying_flow_returns_zero(flow):
    dp = np.arange(len(flow), dtype=float)
    # flow has no variation, so the documented result is 0.0
    assert kyles_lambda(dp, flow) == 0.0


@pytest.mark.parametrize("container", [list, tuple, np.array, pd.Series])
def test_accepted_input_types_and_float_return(container):
    flow = container([1.0, 2.0, 3.0, 6.0])
    dp = container([2.0, 1.0, 4.0, 5.0])
    result = kyles_lambda(dp, flow)
    # same data as the nonzero-means case: lambda = 10/14
    assert isinstance(result, float)
    assert result == pytest.approx(10.0 / 14.0)


def test_inputs_are_not_modified():
    flow = np.array([1.0, 2.0, 3.0])
    dp = np.array([7.0, 9.0, 11.0])
    kyles_lambda(dp, flow)
    np.testing.assert_array_equal(flow, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(dp, [7.0, 9.0, 11.0])


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        kyles_lambda([1.0, 2.0, 3.0], [1.0, 2.0])


@pytest.mark.parametrize("data", [[], [1.0]])
def test_fewer_than_two_observations_raises(data):
    with pytest.raises(ValueError):
        kyles_lambda(data, data)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_price_change_raises(bad):
    with pytest.raises(ValueError):
        kyles_lambda([1.0, bad, 3.0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_order_flow_raises(bad):
    with pytest.raises(ValueError):
        kyles_lambda([1.0, 2.0, 3.0], [1.0, bad, 3.0])


# LOOKS WRONG: the through-origin slope bias is stated as alpha * mean(flow) / var(flow), expected alpha * mean(flow) / mean(flow**2), because the origin fit is sum(x*y)/sum(x**2) and mean(x**2) = var(x) + mean(x)**2.

# NOT SETTLED: pandas Series with differing indexes could be paired by position or aligned by label; which should the function do?
