import numpy as np
import pandas as pd
import pytest

from pyet.radiation import makkink

# Definitions used (FAO-56, Allen et al. 1998):
#   es    = 0.6108 * exp(17.27 T / (T + 237.3))        [kPa]
#   Delta = 4098 * es / (T + 237.3)**2                 [kPa/degC]
#   P     = 101.3 * ((293 - 0.0065 z) / 293)**5.26     [kPa]
#   gamma = 0.000665 * P                               [kPa/degC]
#   PET   = k * Delta / (Delta + gamma) * Rs / lambda  [mm/d]
# The documentation does not say which lambda is used, so both
# lambda = 2.45 and lambda = 2.501 - 0.002361 T [MJ/kg] are accepted.


def series(values):
    index = pd.date_range("2001-06-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def check(result, numerator, tmean):
    """Check result against numerator / lambda, where numerator is in MJ m-2 d-1."""
    constant = numerator / 2.45
    variable = numerator / (2.501 - 0.002361 * tmean)
    tol = 2e-3 * abs(constant)
    assert min(constant, variable) - tol <= result <= max(constant, variable) + tol


def test_reference_value_at_20_degrees():
    # es = 0.6108*exp(345.4/257.3) = 2.338283
    # Delta = 4098*2.338283/257.3**2 = 0.144740
    # gamma = 0.000665*101.3 = 0.067365
    # numerator = 0.65*0.144740/(0.144740+0.067365)*20 = 8.871187
    # PET = 8.871187/2.45 = 3.6209 (or /2.45378 = 3.6153)
    result = makkink(series([20.0]), series([20.0]), pressure=series([101.3]))
    check(result.iloc[0], 8.871187, 20.0)


def test_reference_value_at_25_degrees():
    # es = 0.6108*exp(431.75/262.3) = 3.167777
    # Delta = 4098*3.167777/262.3**2 = 0.188682
    # numerator = 0.65*0.188682/(0.188682+0.067365)*15 = 7.184824
    # PET = 7.184824/2.45 = 2.9326 (or /2.441975 = 2.9422)
    result = makkink(series([25.0]), series([15.0]), pressure=series([101.3]))
    check(result.iloc[0], 7.184824, 25.0)


def test_reference_value_at_15_degrees():
    # es = 0.6108*exp(259.05/252.3) = 1.705347
    # Delta = 4098*1.705347/252.3**2 = 0.109787
    # numerator = 0.65*0.109787/(0.109787+0.067365)*10 = 4.028265
    # PET = 4.028265/2.45 = 1.6442 (or /2.465585 = 1.6338)
    result = makkink(series([15.0]), series([10.0]), pressure=series([101.3]))
    check(result.iloc[0], 4.028265, 15.0)


def test_elevation_sets_pressure():
    # P = 101.3*(286.5/293)**5.26 = 90.0247
    # gamma = 0.000665*90.0247 = 0.059866
    # numerator = 0.65*0.144740/(0.144740+0.059866)*20 = 9.196304
    # PET = 9.196304/2.45 = 3.7536 (or /2.45378 = 3.7478)
    result = makkink(series([20.0]), series([20.0]), elevation=1000.0)
    check(result.iloc[0], 9.196304, 20.0)


def test_custom_k():
    # numerator = 8.871187*0.61/0.65 = 8.325268
    # PET = 8.325268/2.45 = 3.3981 (or /2.45378 = 3.3928)
    result = makkink(
        series([20.0]), series([20.0]), pressure=series([101.3]), k=0.61
    )
    check(result.iloc[0], 8.325268, 20.0)


def test_multi_day_series_is_elementwise_and_keeps_index():
    # numerators are those of the three reference tests above
    tmean = series([20.0, 25.0, 15.0])
    result = makkink(
        tmean, series([20.0, 15.0, 10.0]), pressure=series([101.3] * 3)
    )
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    check(result.iloc[0], 8.871187, 20.0)
    check(result.iloc[1], 7.184824, 25.0)
    check(result.iloc[2], 4.028265, 15.0)


def test_proportional_to_radiation():
    # PET is linear in Rs with no offset: PET(24)/PET(8) = 24/8 = 3
    result = makkink(
        series([18.0, 18.0]), series([8.0, 24.0]), pressure=series([101.3] * 2)
    )
    np.testing.assert_allclose(result.iloc[1], 3 * result.iloc[0], rtol=1e-10)


def test_negative_values_clipped_by_default():
    # Rs = -1 gives a negative PET, which is replaced with 0
    result = makkink(series([20.0]), series([-1.0]), pressure=series([101.3]))
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_negative_values_kept_without_clipping():
    # numerator = 8.871187*(-1/20) = -0.443559
    # PET = -0.443559/2.45 = -0.18104 (or /2.45378 = -0.18077)
    result = makkink(
        series([20.0]),
        series([-1.0]),
        pressure=series([101.3]),
        clip_zero=False,
    )
    check(result.iloc[0], -0.443559, 20.0)


# LOOKS WRONG: the method is cited to Makkink (1957) with k=0.65 and no offset, I would expect 0.61*Delta/(Delta+gamma)*Rs/lambda - 0.12 for that source, because the 0.65 form without offset is the later KNMI (de Bruin) version.
# LOOKS WRONG: the equation in Notes fixes the coefficient at 0.65, I would expect k in its place, because k is a documented parameter that defaults to 0.65.

# NOT SETTLED: the latent heat of vaporization is not defined, should lambda be the constant 2.45 MJ/kg or depend on temperature?
# NOT SETTLED: both pressure and elevation can be supplied, which one takes precedence when they disagree?
