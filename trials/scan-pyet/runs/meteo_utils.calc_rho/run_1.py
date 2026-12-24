import numpy as np
import pandas as pd
import pytest

from pyet.meteo_utils import calc_rho

# FAO-56 (Allen et al., 1998), Annex 3:
#   rho = 3.486 * P / T_Kv
#   T_Kv = T_K / (1 - 0.378 * ea / P)
# so rho = 3.486 * (P - 0.378 * ea) / T_K
# Expected values use T_K = T + 273.155. RTOL covers offsets of 273.15 and 273.16.
RTOL = 1e-4

# (pressure, tmean, ea, expected)
CASES = [
    # 3.486 * (101.3 - 0) / 293.155 = 353.1318 / 293.155 = 1.204590
    (101.3, 20.0, 0.0, 1.204590),
    # 3.486 * (101.3 - 0.756) / 293.155 = 350.496384 / 293.155 = 1.195600
    (101.3, 20.0, 2.0, 1.195600),
    # 3.486 * (80 - 0.3024) / 278.155 = 277.825834 / 278.155 = 0.998817
    (80.0, 5.0, 0.8, 0.998817),
    # 3.486 * (101.3 - 1.512) / 308.155 = 347.860968 / 308.155 = 1.128851
    (101.3, 35.0, 4.0, 1.128851),
    # 3.486 * (90 - 0.0756) / 263.155 = 313.476458 / 263.155 = 1.191224
    (90.0, -10.0, 0.2, 1.191224),
]


@pytest.mark.parametrize("pressure, tmean, ea, expected", CASES)
def test_scalar_values(pressure, tmean, ea, expected):
    assert calc_rho(pressure, tmean, ea) == pytest.approx(expected, rel=RTOL)


def test_numpy_array_inputs():
    pressure, tmean, ea, expected = (np.array(column) for column in zip(*CASES))
    result = calc_rho(pressure, tmean, ea)
    assert np.shape(result) == expected.shape
    np.testing.assert_allclose(result, expected, rtol=RTOL)


def test_series_inputs_keep_daily_index():
    index = pd.date_range("2020-01-01", periods=len(CASES), freq="D")
    pressure, tmean, ea, expected = (
        pd.Series(column, index=index) for column in zip(*CASES)
    )
    result = calc_rho(pressure, tmean, ea)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, index)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), rtol=RTOL)


def test_humid_air_is_less_dense_than_dry_air():
    dry = calc_rho(101.3, 25.0, 0.0)
    humid = calc_rho(101.3, 25.0, 3.0)
    # humid / dry = 1 - 0.378 * 3 / 101.3 = 1 - 1.134 / 101.3 = 0.988805
    assert humid / dry == pytest.approx(0.988805, rel=1e-6)


def test_dry_air_density_is_proportional_to_pressure():
    # With ea = 0, rho = 3.486 * P / T_K, so the ratio is 100 / 80 = 1.25
    ratio = calc_rho(100.0, 15.0, 0.0) / calc_rho(80.0, 15.0, 0.0)
    assert ratio == pytest.approx(1.25, rel=1e-9)


# NOT SETTLED: the docstring does not define T_KV or its Kelvin offset; should T_K be T + 273.15 or FAO-56's T + 273.16? (These tests accept either.)
