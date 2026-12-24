import numpy as np
import pandas as pd
import pytest

from pyet.meteo_utils import calc_rho

# Equation 3-5 (Allen et al., 1998): rho = 3.486 * P / T_KV
# Equation 3-6, virtual temperature: T_KV = T_K / (1 - 0.378 * ea / P)
# with T_K = T + 273.16, so rho = 3.486 * (P - 0.378 * ea) / (T + 273.16)
# rel=1e-4 also accepts T_K = T + 273.15.
REL = 1e-4


@pytest.mark.parametrize(
    "pressure, tmean, ea, expected",
    [
        # 3.486 * (101.3 - 0.378 * 1.5) / 293.16 = 351.155238 / 293.16 = 1.197828
        (101.3, 20.0, 1.5, 1.197828),
        # 3.486 * (80 - 0.378 * 0.2) / 263.16 = 278.616458 / 263.16 = 1.058734
        (80.0, -10.0, 0.2, 1.058734),
        # 3.486 * (95 - 0.378 * 4) / 308.16 = 325.899168 / 308.16 = 1.057565
        (95.0, 35.0, 4.0, 1.057565),
    ],
)
def test_scalar_values(pressure, tmean, ea, expected):
    assert calc_rho(pressure, tmean, ea) == pytest.approx(expected, rel=REL)


def test_dry_air():
    # 3.486 * 101.3 / 293.16 = 353.1318 / 293.16 = 1.204570
    assert calc_rho(101.3, 20.0, 0.0) == pytest.approx(1.204570, rel=REL)


def test_humid_air_is_less_dense_than_dry_air():
    assert calc_rho(101.3, 30.0, 4.0) < calc_rho(101.3, 30.0, 0.0)


def test_density_decreases_with_temperature():
    assert calc_rho(101.3, 30.0, 1.0) < calc_rho(101.3, 10.0, 1.0)


def test_density_increases_with_pressure():
    assert calc_rho(101.3, 20.0, 1.0) > calc_rho(80.0, 20.0, 1.0)


def test_numpy_array_input():
    result = calc_rho(
        np.array([101.3, 80.0, 95.0]),
        np.array([20.0, -10.0, 35.0]),
        np.array([1.5, 0.2, 4.0]),
    )
    # Same arithmetic as in test_scalar_values
    expected = np.array([1.197828, 1.058734, 1.057565])
    np.testing.assert_allclose(result, expected, rtol=REL)


def test_series_input_keeps_index():
    index = pd.date_range("2020-01-01", periods=3, freq="D")
    result = calc_rho(
        pd.Series([101.3, 80.0, 95.0], index=index),
        pd.Series([20.0, -10.0, 35.0], index=index),
        pd.Series([1.5, 0.2, 4.0], index=index),
    )
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    # Same arithmetic as in test_scalar_values
    np.testing.assert_allclose(
        result.to_numpy(), [1.197828, 1.058734, 1.057565], rtol=REL
    )


# LOOKS WRONG: the Notes give rho = 3.486 P / T_KV without defining T_KV or showing ea, I would expect T_KV = (T + 273.16) / (1 - 0.378 ea / P) to be stated, because otherwise the role of the ea argument is undocumented.
# LOOKS WRONG: the constant is given as 3.486, I would expect about 3.484 from 1000 / 287.058 (specific gas constant of dry air in J/kg/K), although 3.486 is what the cited source prints.
# LOOKS WRONG: the docstring is shown without an r prefix but contains \frac, I would expect a raw string, because Python reads \f as a form feed and corrupts the equation.
