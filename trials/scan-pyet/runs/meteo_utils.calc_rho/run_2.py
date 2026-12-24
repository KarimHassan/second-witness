import numpy as np
import pandas as pd
import pytest

from pyet.meteo_utils import calc_rho

# FAO-56 (Allen et al., 1998), Annex 3, equations 3-5 and 3-6:
#   rho = 3.486 * P / T_KV
#   T_KV = (273.16 + T) / (1 - 0.378 * ea / P)
# which gives rho = 3.486 * (P - 0.378 * ea) / (273.16 + T).
# rel=1e-4 allows for rounding of the Kelvin offset (273.15 or 273.16).
REL = 1e-4

CASES = [
    # 3.486 * (101.3 - 0.378*2.0) / 293.16 = 3.486 * 100.544 / 293.16 = 1.195580
    (101.3, 20.0, 2.0, 1.195580),
    # 3.486 * (81.8 - 0.378*1.5) / 298.16 = 3.486 * 81.233 / 298.16 = 0.949753
    (81.8, 25.0, 1.5, 0.949753),
    # 3.486 * (101.3 - 0.378*0.25) / 263.16 = 3.486 * 101.2055 / 263.16 = 1.340638
    (101.3, -10.0, 0.25, 1.340638),
    # 3.486 * (95.0 - 0.378*4.0) / 308.16 = 3.486 * 93.488 / 308.16 = 1.057565
    (95.0, 35.0, 4.0, 1.057565),
]


@pytest.mark.parametrize("pressure, tmean, ea, expected", CASES)
def test_scalar_values(pressure, tmean, ea, expected):
    assert calc_rho(pressure, tmean, ea) == pytest.approx(expected, rel=REL)


def test_dry_air():
    # 3.486 * 101.3 / 293.16 = 353.1318 / 293.16 = 1.204570
    assert calc_rho(101.3, 20.0, 0.0) == pytest.approx(1.204570, rel=REL)


def test_humid_air_is_less_dense_than_dry_air():
    assert calc_rho(101.3, 30.0, 4.0) < calc_rho(101.3, 30.0, 0.5)


def test_density_decreases_with_temperature():
    assert calc_rho(101.3, 30.0, 1.0) < calc_rho(101.3, 10.0, 1.0)


def test_density_scales_with_pressure_at_constant_vapour_fraction():
    # Halving both P and ea keeps ea/P and T_KV fixed, so rho halves.
    full = calc_rho(100.0, 15.0, 1.6)
    half = calc_rho(50.0, 15.0, 0.8)
    assert half == pytest.approx(full / 2, rel=1e-10)


def test_numpy_array_input():
    pressure, tmean, ea, expected = (np.array(col) for col in zip(*CASES))
    result = calc_rho(pressure, tmean, ea)
    np.testing.assert_allclose(result, expected, rtol=REL)


def test_series_input_preserves_index_and_values():
    index = pd.date_range("2020-01-01", periods=len(CASES), freq="D")
    pressure, tmean, ea, expected = (
        pd.Series(col, index=index) for col in zip(*CASES)
    )
    result = calc_rho(pressure, tmean, ea)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, index)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), rtol=REL)


# LOOKS WRONG: the constant is stated as 3.486, but I would expect about 3.484 from equation 3-5, rho = P / (T_KV * R), because 1 / 0.287 = 3.4843 (FAO-56 itself prints 3.486, so the tests use it).
