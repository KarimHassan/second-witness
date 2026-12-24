import numpy as np
import pandas as pd
import pytest

from pyet.radiation import abtew

# PE = k * Rs / lambda, with Rs in MJ m-2 d-1 and lambda in MJ kg-1, gives mm d-1.
# lambda = 2.501 - 0.002361 * tmean (FAO-56, Annex 3, eq. 3-1).
# RTOL allows for rounding differences in the latent heat coefficients.
RTOL = 1e-3


def _series(values):
    index = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_default_k_over_range_of_temperatures():
    tmean = _series([-10.0, 0.0, 10.0, 20.0, 30.0])
    rs = _series([5.0, 10.0, 15.0, 20.0, 25.0])
    expected = [
        1.049667,  # 0.53*5  = 2.65;  lambda = 2.52461; 2.65/2.52461
        2.119152,  # 0.53*10 = 5.30;  lambda = 2.50100; 5.30/2.50100
        3.209022,  # 0.53*15 = 7.95;  lambda = 2.47739; 7.95/2.47739
        4.319866,  # 0.53*20 = 10.60; lambda = 2.45378; 10.60/2.45378
        5.452293,  # 0.53*25 = 13.25; lambda = 2.43017; 13.25/2.43017
    ]
    result = abtew(tmean, rs)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=RTOL)


def test_returns_series_with_same_daily_index():
    tmean = _series([10.0, 20.0, 30.0])
    rs = _series([15.0, 20.0, 25.0])
    result = abtew(tmean, rs)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)


def test_custom_k():
    result = abtew(_series([20.0]), _series([20.0]), k=1.0)
    # 1.0*20 = 20; lambda = 2.45378; 20/2.45378
    np.testing.assert_allclose(result.to_numpy(), [8.150690], rtol=RTOL)


def test_result_is_proportional_to_k():
    tmean = _series([5.0, 25.0])
    rs = _series([8.0, 22.0])
    base = abtew(tmean, rs, k=0.5)
    doubled = abtew(tmean, rs, k=1.0)
    # PE is linear in k, so k = 1.0 gives twice the value of k = 0.5
    np.testing.assert_allclose(doubled.to_numpy(), 2.0 * base.to_numpy(), rtol=1e-10)


def test_zero_radiation_gives_zero():
    result = abtew(_series([15.0]), _series([0.0]))
    # 0.53*0/lambda = 0
    np.testing.assert_allclose(result.to_numpy(), [0.0], atol=1e-12)


def test_negative_values_are_clipped_by_default():
    result = abtew(_series([20.0, 20.0]), _series([-2.0, 20.0]))
    # -1.06/2.45378 = -0.431987, clipped to 0; 10.60/2.45378 = 4.319866
    np.testing.assert_allclose(result.to_numpy(), [0.0, 4.319866], rtol=RTOL)


def test_negative_values_are_kept_when_clip_zero_false():
    result = abtew(_series([20.0, 20.0]), _series([-2.0, 20.0]), clip_zero=False)
    # 0.53*(-2) = -1.06; -1.06/2.45378 = -0.431987; 10.60/2.45378 = 4.319866
    np.testing.assert_allclose(result.to_numpy(), [-0.431987, 4.319866], rtol=RTOL)


def test_inputs_are_not_modified():
    tmean = _series([10.0, 20.0])
    rs = _series([-2.0, 20.0])
    tmean_before = tmean.copy()
    rs_before = rs.copy()
    abtew(tmean, rs)
    pd.testing.assert_series_equal(tmean, tmean_before)
    pd.testing.assert_series_equal(rs, rs_before)


# LOOKS WRONG: the docstring with `\frac` and `\lambda` is shown without an r prefix, I would expect a raw string, because `\f` is otherwise read as a form feed and corrupts the equation.

# NOT SETTLED: lambda is not defined in the documentation; should it follow 2.501 - 0.002361*tmean (assumed by these tests, since tmean has no other role in the equation) or another formulation?
