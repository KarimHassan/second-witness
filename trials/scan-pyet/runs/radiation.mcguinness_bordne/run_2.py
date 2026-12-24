import numpy as np
import pandas as pd
import pytest

from pyet.radiation import mcguinness_bordne

# Expected values use FAO-56 extraterrestrial radiation (Allen et al., 1998):
#   dr = 1 + 0.033*cos(2*pi*J/365)
#   d  = 0.409*sin(2*pi*J/365 - 1.39)
#   ws = arccos(-tan(lat)*tan(d))
#   Ra = 24*60/pi * 0.0820 * dr * (ws*sin(lat)*sin(d) + cos(lat)*cos(d)*sin(ws))
#
# The latent heat lambda is either 2.45 MJ/kg or 2.501 - 0.002361*T.
# At T = 21.6 both give 2.450, so exact-value tests use that temperature.
# Tests at other temperatures accept either definition.

LAT_45N = np.pi / 4
LAT_20S = -20 * np.pi / 180
RTOL = 2e-3


def make_series(values, start="2021-07-15"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_southern_hemisphere_fao56_example_day():
    tmean = make_series([21.6], start="2021-09-03")
    result = mcguinness_bordne(tmean, LAT_20S)
    # J=246, Ra=32.194 (FAO-56 Example 8 gives 32.2)
    # 0.0147 * 32.194 * (21.6 + 5) / 2.45 = 5.1382
    assert result.iloc[0] == pytest.approx(5.1382, rel=RTOL)


def test_northern_hemisphere_summer():
    tmean = make_series([21.6], start="2021-07-15")
    result = mcguinness_bordne(tmean, LAT_45N)
    # J=196, Ra=40.600
    # 0.0147 * 40.600 * 26.6 / 2.45 = 6.4797
    assert result.iloc[0] == pytest.approx(6.4797, rel=RTOL)


def test_northern_hemisphere_winter():
    tmean = make_series([21.6], start="2021-01-15")
    result = mcguinness_bordne(tmean, LAT_45N)
    # J=15, Ra=11.931
    # 0.0147 * 11.931 * 26.6 / 2.45 = 1.9042
    assert result.iloc[0] == pytest.approx(1.9042, rel=RTOL)


def test_custom_k():
    tmean = make_series([21.6])
    result = mcguinness_bordne(tmean, LAT_45N, k=0.02)
    # 0.02 * 40.600 * 26.6 / 2.45 = 8.8159
    assert result.iloc[0] == pytest.approx(8.8159, rel=RTOL)


def test_default_k_is_0_0147():
    tmean = make_series([-2.0, 10.0, 30.0])
    default = mcguinness_bordne(tmean, LAT_45N)
    explicit = mcguinness_bordne(tmean, LAT_45N, k=0.0147)
    np.testing.assert_allclose(default.to_numpy(), explicit.to_numpy())


def test_zero_celsius():
    tmean = make_series([0.0])
    result = mcguinness_bordne(tmean, LAT_45N)
    # 0.0147 * 40.600 * (0 + 5) = 2.9841
    # lambda=2.501: 2.9841 / 2.501 = 1.1932
    # lambda=2.45:  2.9841 / 2.45  = 1.2180
    assert 1.1932 * (1 - RTOL) <= result.iloc[0] <= 1.2180 * (1 + RTOL)


def test_minus_five_gives_zero():
    tmean = make_series([-5.0])
    result = mcguinness_bordne(tmean, LAT_45N, clip_zero=False)
    # 0.0147 * Ra * (-5 + 5) / lambda = 0
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_negative_values_clipped_by_default():
    tmean = make_series([-10.0, -20.0])
    result = mcguinness_bordne(tmean, LAT_45N)
    # (T + 5) < 0, so both raw values are negative and are replaced with 0
    np.testing.assert_allclose(result.to_numpy(), [0.0, 0.0], atol=1e-12)


def test_negative_value_kept_without_clipping():
    tmean = make_series([-10.0])
    result = mcguinness_bordne(tmean, LAT_45N, clip_zero=False)
    # 0.0147 * 40.600 * (-10 + 5) = -2.9841
    # lambda=2.45:    -2.9841 / 2.45    = -1.2180
    # lambda=2.52461: -2.9841 / 2.52461 = -1.1820
    assert -1.2180 * (1 + RTOL) <= result.iloc[0] <= -1.1820 * (1 - RTOL)


def test_clipping_does_not_change_positive_values():
    tmean = make_series([1.0, 15.0, 30.0])
    clipped = mcguinness_bordne(tmean, LAT_45N, clip_zero=True)
    raw = mcguinness_bordne(tmean, LAT_45N, clip_zero=False)
    np.testing.assert_allclose(clipped.to_numpy(), raw.to_numpy())


def test_returns_series_with_same_index():
    tmean = make_series([10.0, 15.0, 20.0])
    result = mcguinness_bordne(tmean, LAT_45N)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)


# LOOKS WRONG: `lat` is documented as "optional", but the signature gives it no default; I would expect it to be documented as required, since Ra depends on latitude.
# LOOKS WRONG: `k` is given as dimensionless [-], but I would expect [°C-1], since Ra/lambda is already in mm d-1 and k multiplies (Tmean + 5) in °C.

# NOT SETTLED: the value of lambda is not stated; should it be a constant 2.45 MJ kg-1 or depend on temperature (for example 2.501 - 0.002361*Tmean)?
