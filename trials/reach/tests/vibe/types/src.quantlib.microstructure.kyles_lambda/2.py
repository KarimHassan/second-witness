import numpy as np
import pandas as pd
import pytest

from src.quantlib.microstructure import kyles_lambda


def test_exact_linear_relation_with_intercept():
    flow = [1.0, 2.0, 3.0, 4.0]
    dp = [2.5, 4.5, 6.5, 8.5]  # 0.5 + 2 * flow
    assert kyles_lambda(dp, flow) == pytest.approx(2.0)  # lambda = 2


def test_noisy_data_gives_ols_slope():
    flow = [1.0, 2.0, 3.0, 4.0, 5.0]
    dp = [2.0, 4.0, 5.0, 4.0, 5.0]
    # mean flow=3, mean dp=4; Sxy = 4+0+0+0+2 = 6; Sxx = 4+1+0+1+4 = 10
    assert kyles_lambda(dp, flow) == pytest.approx(0.6)  # 6/10


def test_nonzero_mean_flow_is_not_fit_through_origin():
    flow = [10.0, 11.0, 12.0]
    dp = [0.0, -0.5, -1.0]  # 5 - 0.5 * flow
    assert kyles_lambda(dp, flow) == pytest.approx(-0.5)  # slope = -0.5


def test_negative_slope_is_preserved():
    flow = [-2.0, 0.0, 2.0]
    dp = [3.0, 1.0, -1.0]  # 1 - 1 * flow
    assert kyles_lambda(dp, flow) == pytest.approx(-1.0)


def test_first_argument_is_price_changes():
    dp = [3.0, 6.0, 9.0]
    flow = [1.0, 2.0, 3.0]
    assert kyles_lambda(dp, flow) == pytest.approx(3.0)  # dp = 3 * flow, not 1/3


def test_two_observations():
    flow = [100.0, -50.0]
    dp = [0.30, -0.15]
    # (0.30 - (-0.15)) / (100 - (-50)) = 0.45 / 150 = 0.003
    assert kyles_lambda(dp, flow) == pytest.approx(0.003)


def test_constant_price_changes_give_zero_slope():
    assert kyles_lambda([2.0, 2.0, 2.0], [1.0, 5.0, 9.0]) == pytest.approx(0.0, abs=1e-12)  # Sxy = 0


def test_small_scale_flow_that_varies_is_identified():
    flow = [1e-9, 2e-9, 3e-9]
    dp = [1.0, 2.0, 3.0]
    assert kyles_lambda(dp, flow) == pytest.approx(1e9)  # 1 / 1e-9


def test_large_offset_flow_that_varies_is_identified():
    flow = [1e9, 1e9 + 1, 1e9 + 2]
    dp = [0.0, 2.0, 4.0]
    assert kyles_lambda(dp, flow) == pytest.approx(2.0)  # 2 per unit of flow


@pytest.mark.parametrize("value,n", [(0.0, 3), (5.0, 4), (0.1, 3), (-0.7, 7), (1e6 + 0.1, 10)])
def test_constant_flow_returns_zero(value, n):
    dp = [float(i * i) for i in range(n)]
    assert kyles_lambda(dp, [value] * n) == 0.0  # no variation in flow -> 0.0


@pytest.mark.parametrize("convert", [list, tuple, np.array, pd.Series])
def test_accepted_input_types(convert):
    flow = convert([1.0, 2.0, 4.0])
    dp = convert([1.0, 3.0, 7.0])  # -1 + 2 * flow
    result = kyles_lambda(dp, flow)
    assert isinstance(result, float)
    assert result == pytest.approx(2.0)


def test_integer_inputs():
    # flow mean=1, dp mean=1/3; Sxy = (-1)(-1/3) + 0 + (1)(2/3) = 1; Sxx = 2
    assert kyles_lambda([0, 0, 1], [0, 1, 2]) == pytest.approx(0.5)


def test_inputs_are_not_modified():
    flow = np.array([1.0, 2.0, 3.0])
    dp = np.array([2.0, 4.0, 7.0])
    kyles_lambda(dp, flow)
    np.testing.assert_array_equal(flow, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(dp, [2.0, 4.0, 7.0])


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        kyles_lambda([1.0, 2.0, 3.0], [1.0, 2.0])


@pytest.mark.parametrize("n", [0, 1])
def test_fewer_than_two_observations_raise(n):
    with pytest.raises(ValueError):
        kyles_lambda([1.0] * n, [1.0] * n)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("position", ["price", "flow"])
def test_non_finite_values_raise(bad, position):
    dp = [1.0, 2.0, 3.0]
    flow = [1.0, 2.0, 4.0]
    (dp if position == "price" else flow)[1] = bad
    with pytest.raises(ValueError):
        kyles_lambda(dp, flow)


# LOOKS WRONG: the through-origin slope bias is given as alpha * mean(flow) / var(flow), but expected alpha * mean(flow) / mean(flow^2), because the no-intercept slope is sum(flow*dP) / sum(flow^2), where mean(flow^2) = var(flow) + mean(flow)^2.
# NOT SETTLED: two pandas Series with differing indexes could be paired by label or by position; which should be used?
