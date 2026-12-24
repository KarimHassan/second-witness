import numpy as np
import pandas as pd
import pytest

from pyet.radiation import mcguinness_bordne

# Expected values: PET = k * Ra * (Tmean + 5) / lambda
#
# Ra is the FAO-56 extraterrestrial radiation (Allen et al. 1998, eq. 21-25).
# FAO-56 Example 8 (20 deg S, 3 September, J = 246) gives Ra = 32.2 MJ m-2 d-1.
# Unrounded:
#   dr    = 1 + 0.033 cos(2 pi 246 / 365)     = 0.984833
#   delta = 0.409 sin(2 pi 246 / 365 - 1.39)  = 0.119641 rad
#   ws    = arccos(-tan(phi) tan(delta))      = 1.527027 rad
#   Ra    = (24*60/pi) * 0.0820 * dr
#           * (ws sin(phi) sin(delta) + cos(phi) cos(delta) sin(ws))
#         = 37.0159 * 0.869746                = 32.194 MJ m-2 d-1
#
# The documentation does not say how lambda is obtained. Both standard choices
# are accepted: 2.45 MJ kg-1, or 2.501 - 0.002361 * Tmean.

LAT_EX8 = np.deg2rad(-20.0)
RA_EX8 = 32.194
RTOL = 2e-3


def _series(values, start="2015-09-03"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def _fao56_ra(doy, lat):
    doy = np.asarray(doy, dtype=float)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(-np.tan(lat) * np.tan(delta))
    geometry = ws * np.sin(lat) * np.sin(delta) + np.cos(lat) * np.cos(delta) * np.sin(ws)
    return 24 * 60 / np.pi * 0.0820 * dr * geometry


def _assert_within(actual, first, second):
    low = np.minimum(first, second)
    high = np.maximum(first, second)
    margin = RTOL * np.maximum(np.abs(low), np.abs(high))
    actual = np.asarray(actual, dtype=float)
    assert np.all(actual >= low - margin), (actual, low, high)
    assert np.all(actual <= high + margin), (actual, low, high)


@pytest.mark.parametrize(
    "tmean, with_constant_lambda, with_variable_lambda",
    [
        # 0.0147 * 32.194 * 15 = 7.09878; /2.45 = 2.8975; /2.47739 = 2.8654
        (10.0, 2.8975, 2.8654),
        # 0.0147 * 32.194 * 25 = 11.8313; /2.45 = 4.8291; /2.45378 = 4.8217
        (20.0, 4.8291, 4.8217),
        # 0.0147 * 32.194 * 35 = 16.5638; /2.45 = 6.7607; /2.43017 = 6.8159
        (30.0, 6.7607, 6.8159),
    ],
)
def test_fao56_example_day(tmean, with_constant_lambda, with_variable_lambda):
    result = mcguinness_bordne(_series([tmean]), LAT_EX8)
    _assert_within(result, with_constant_lambda, with_variable_lambda)


def test_helper_reproduces_fao56_example_8():
    # Published value: 32.2 MJ m-2 d-1
    assert _fao56_ra(246, LAT_EX8) == pytest.approx(RA_EX8, abs=1e-2)


@pytest.mark.parametrize("lat_deg", [-35.0, 0.0, 50.0])
@pytest.mark.parametrize("start", ["2015-01-01", "2015-03-21", "2015-06-21"])
def test_daily_series_follows_equation(lat_deg, start):
    lat = np.deg2rad(lat_deg)
    tmean = _series([2.0, 11.0, 18.0, 27.0], start=start)
    ra = _fao56_ra(tmean.index.dayofyear, lat)
    # expected = 0.0147 * Ra(day, lat) * (T + 5) / lambda
    numerator = 0.0147 * ra * (tmean.to_numpy() + 5)
    result = mcguinness_bordne(tmean, lat)
    _assert_within(
        result,
        numerator / 2.45,
        numerator / (2.501 - 0.002361 * tmean.to_numpy()),
    )


def test_returns_series_with_input_index():
    tmean = _series([12.0, 15.0, 18.0])
    result = mcguinness_bordne(tmean, LAT_EX8)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)


def test_zero_at_minus_five_degrees():
    # Ra * (-5 + 5) / lambda = 0
    result = mcguinness_bordne(_series([-5.0]), LAT_EX8, clip_zero=False)
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_negative_values_clipped_by_default():
    # (-10 + 5) < 0, so the unclipped value is negative and becomes 0
    result = mcguinness_bordne(_series([-10.0]), LAT_EX8)
    assert result.iloc[0] == 0.0


def test_negative_values_kept_when_clip_zero_false():
    # 0.0147 * 32.194 * (-5) = -2.36626; /2.45 = -0.9658; /2.52461 = -0.9373
    result = mcguinness_bordne(_series([-10.0]), LAT_EX8, clip_zero=False)
    _assert_within(result, -0.9658, -0.9373)


def test_default_k_is_0_0147():
    tmean = _series([8.0, 16.0, 24.0])
    default = mcguinness_bordne(tmean, LAT_EX8)
    explicit = mcguinness_bordne(tmean, LAT_EX8, k=0.0147)
    np.testing.assert_allclose(default.to_numpy(), explicit.to_numpy(), rtol=1e-12)


def test_result_is_proportional_to_k():
    tmean = _series([8.0, 16.0, 24.0])
    base = mcguinness_bordne(tmean, LAT_EX8, k=0.01)
    tripled = mcguinness_bordne(tmean, LAT_EX8, k=0.03)
    # k is a linear factor: 0.03 / 0.01 = 3
    np.testing.assert_allclose(tripled.to_numpy(), 3 * base.to_numpy(), rtol=1e-12)


def test_input_is_not_modified():
    tmean = _series([-10.0, 0.0, 20.0])
    original = tmean.copy()
    mcguinness_bordne(tmean, LAT_EX8)
    pd.testing.assert_series_equal(tmean, original)


# LOOKS WRONG: `lat` is documented as "optional", but the signature gives it no default; I would expect it to be documented as required, since Ra depends on latitude.

# NOT SETTLED: the latent heat of vaporization is not defined; should lambda be a constant 2.45 MJ kg-1 or vary with tmean (for example 2.501 - 0.002361 * tmean)?
