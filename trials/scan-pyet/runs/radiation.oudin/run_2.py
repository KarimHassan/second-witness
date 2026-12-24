import numpy as np
import pandas as pd
import pytest

from pyet.radiation import oudin

# At 21.6 degC, lambda = 2.501 - 0.002361 * 21.6 = 2.45000 MJ/kg, so the
# constant and temperature-dependent definitions of lambda give the same value.
T_REF = 21.6
LAM_REF = 2.45
LAT = np.radians(-20.0)


def _series(values, start="2019-09-03"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def _ra(index, lat):
    """Extraterrestrial radiation [MJ m-2 d-1], FAO-56 equations 21 and 23-25."""
    j = np.asarray(index.dayofyear, dtype=float)
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)  # eq. 23
    dec = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)  # eq. 24
    ws = np.arccos(-np.tan(lat) * np.tan(dec))  # eq. 25
    return (24 * 60 / np.pi * 0.0820 * dr
            * (ws * np.sin(lat) * np.sin(dec)
               + np.cos(lat) * np.cos(dec) * np.sin(ws)))


def test_fao56_example_8_anchor():
    result = oudin(_series([T_REF]), LAT)
    # FAO-56 example 8: 20 deg S, 3 September, Ra = 32.2 MJ m-2 d-1
    # PET = 32.2 * (21.6 + 5) / (2.45 * 100) = 856.52 / 245 = 3.496 mm/d
    assert result.iloc[0] == pytest.approx(3.496, rel=3e-3)


@pytest.mark.parametrize("lat_deg", [-45.0, -20.0, 0.0, 30.0, 52.0])
@pytest.mark.parametrize("start", ["2019-01-15", "2019-04-15",
                                   "2019-07-15", "2019-10-15"])
def test_equation_across_latitudes_and_seasons(lat_deg, start):
    tmean = _series([T_REF] * 3, start)
    lat = np.radians(lat_deg)
    result = oudin(tmean, lat)
    # PET = Ra * (21.6 + 5) / (2.45 * 100) = Ra * 26.6 / 245
    expected = _ra(tmean.index, lat) * 26.6 / (LAM_REF * 100)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=2e-3)


@pytest.mark.parametrize("temp", [-2.0, 5.0, 15.0, 30.0])
def test_other_temperatures_within_lambda_definitions(temp):
    tmean = _series([temp])
    result = oudin(tmean, LAT).iloc[0]
    numerator = _ra(tmean.index, LAT)[0] * (temp + 5) / 100  # Ra * (T + 5) / 100
    at_constant = numerator / 2.45  # constant lambda
    at_variable = numerator / (2.501 - 0.002361 * temp)  # lambda(T)
    low, high = sorted([at_constant, at_variable])
    assert low * 0.998 <= result <= high * 1.002


def test_series_output_keeps_index():
    tmean = _series([10.0, 15.0, 20.0])
    result = oudin(tmean, LAT)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)


def test_below_threshold_is_zero_by_default():
    result = oudin(_series([-6.0, -10.0, -30.0]), LAT)
    # T + 5 < 0 for every value, so PET = 0
    np.testing.assert_allclose(result.to_numpy(), [0.0, 0.0, 0.0], atol=1e-12)


def test_clip_zero_false_keeps_negative_values():
    tmean = _series([-10.0])
    result = oudin(tmean, LAT, clip_zero=False).iloc[0]
    numerator = _ra(tmean.index, LAT)[0] * (-10 + 5) / 100  # Ra * -5 / 100
    at_constant = numerator / 2.45
    at_variable = numerator / 2.52461  # 2.501 - 0.002361 * -10
    low, high = sorted([at_constant, at_variable])
    assert low * 1.002 <= result <= high * 0.998


def test_clip_zero_does_not_change_positive_values():
    tmean = _series([0.0, 10.0, 25.0])
    clipped = oudin(tmean, LAT, clip_zero=True)
    unclipped = oudin(tmean, LAT, clip_zero=False)
    np.testing.assert_allclose(clipped.to_numpy(), unclipped.to_numpy())


def test_k1_is_the_divisor():
    tmean = _series([T_REF])
    result = oudin(tmean, LAT, k1=200)
    # PET = Ra * 26.6 / (2.45 * 200) = Ra * 26.6 / 490
    expected = _ra(tmean.index, LAT) * 26.6 / 490
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=2e-3)


def test_k2_is_the_temperature_offset():
    tmean = _series([T_REF])
    result = oudin(tmean, LAT, k2=8)
    # PET = Ra * (21.6 + 8) / (2.45 * 100) = Ra * 29.6 / 245
    expected = _ra(tmean.index, LAT) * 29.6 / 245
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=2e-3)


def test_k2_moves_the_zero_threshold():
    result = oudin(_series([-7.0]), LAT, k2=5)
    # -7 + 5 = -2 < 0, so PET = 0
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)
    result = oudin(_series([-7.0]), LAT, k2=10)
    # -7 + 10 = 3 > 0, so PET > 0
    assert result.iloc[0] > 0


# LOOKS WRONG: the Notes say PET = 0 when T + 5 <= 0, I would expect this to be conditional on clip_zero=True, because clip_zero=False implies negative values are returned.
# LOOKS WRONG: the Notes equation hard-codes 5 and 100, I would expect k2 and k1 in the formula and the condition, because both are adjustable parameters.
# LOOKS WRONG: the Returns section repeats the clip_zero entry, I would expect it only under Parameters, because it is an input and not a return value.
# NOT SETTLED: the latent heat of vaporization is not defined; should lambda be a constant 2.45 MJ/kg or depend on temperature (2.501 - 0.002361 * tmean)?
