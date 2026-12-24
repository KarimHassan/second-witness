import numpy as np
import pandas as pd
import pytest

from pyet.radiation import mcguinness_bordne

# Latitude of FAO-56 Example 8: 20 degrees south, in radians.
LAT_FAO = np.deg2rad(-20.0)
# FAO-56 Example 8: Ra = 32.2 MJ m-2 d-1 on 3 September (day of year 246).
DATE_FAO = "2015-09-03"
RA_FAO = 32.2
# The published Ra is rounded, and lambda may be 2.45 or temperature dependent.
RTOL = 5e-3


def series(values, start=DATE_FAO):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def fao56_ra(doy, lat):
    """Extraterrestrial radiation, FAO-56 equations 21 and 23-25."""
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(-np.tan(lat) * np.tan(dec))
    return (
        24 * 60 / np.pi * 0.0820 * dr
        * (ws * np.sin(lat) * np.sin(dec)
           + np.cos(lat) * np.cos(dec) * np.sin(ws))
    )


def assert_matches_equation(result, tmean, ra, k=0.0147):
    """Accept lambda = 2.45 or lambda = 2.501 - 0.002361 * T (FAO-56)."""
    tmean = np.asarray(tmean, dtype=float)
    numerator = k * np.asarray(ra) * (tmean + 5)
    a = numerator / 2.45
    b = numerator / (2.501 - 0.002361 * tmean)
    lower = np.minimum(a, b)
    upper = np.maximum(a, b)
    values = np.asarray(result, dtype=float)
    margin = RTOL * np.abs(a) + 1e-12
    assert np.all(values >= lower - margin), (values, lower)
    assert np.all(values <= upper + margin), (values, upper)


@pytest.mark.parametrize(
    "tmean, expected",
    [
        # 0.0147 * 32.2 * (0 + 5) / 2.45 = 0.9660
        # with lambda = 2.501: 2.3667 / 2.501 = 0.9463
        (0.0, 0.9660),
        # 0.0147 * 32.2 * (20 + 5) / 2.45 = 4.8300
        # with lambda = 2.45378: 11.8335 / 2.45378 = 4.8226
        (20.0, 4.8300),
        # 0.0147 * 32.2 * (30 + 5) / 2.45 = 6.7620
        # with lambda = 2.43017: 16.5669 / 2.43017 = 6.8172
        (30.0, 6.7620),
    ],
)
def test_fao56_example_day(tmean, expected):
    result = mcguinness_bordne(series([tmean]), LAT_FAO)
    # The 2% allowance spans the two lambda definitions listed above.
    assert result.iloc[0] == pytest.approx(expected, rel=0.025)
    assert_matches_equation(result, [tmean], [RA_FAO])


@pytest.mark.parametrize("lat_deg", [-45.0, -20.0, 0.0, 35.0, 52.0])
def test_full_year_matches_equation(lat_deg):
    lat = np.deg2rad(lat_deg)
    tmean = series(np.linspace(-4.0, 32.0, 365), start="2015-01-01")
    result = mcguinness_bordne(tmean, lat)
    # expected = 0.0147 * Ra(doy, lat) * (tmean + 5) / lambda
    ra = fao56_ra(tmean.index.dayofyear.to_numpy(), lat)
    assert_matches_equation(result, tmean, ra)


def test_temperature_of_minus_five_gives_zero():
    # k * Ra * (-5 + 5) / lambda = 0
    result = mcguinness_bordne(series([-5.0]), LAT_FAO, clip_zero=False)
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_negative_values_are_clipped_by_default():
    # 0.0147 * 32.2 * (-10 + 5) / 2.45 = -0.966, clipped to 0
    result = mcguinness_bordne(series([-10.0]), LAT_FAO)
    assert result.iloc[0] == 0.0


def test_negative_values_are_kept_without_clipping():
    # 0.0147 * 32.2 * (-10 + 5) / 2.45 = -0.9660
    # with lambda = 2.52461: -2.3667 / 2.52461 = -0.9374
    result = mcguinness_bordne(series([-10.0]), LAT_FAO, clip_zero=False)
    assert result.iloc[0] < 0
    assert_matches_equation(result, [-10.0], [RA_FAO])


def test_clipping_does_not_change_positive_values():
    tmean = series([-10.0, 0.0, 15.0])
    clipped = mcguinness_bordne(tmean, LAT_FAO, clip_zero=True)
    raw = mcguinness_bordne(tmean, LAT_FAO, clip_zero=False)
    np.testing.assert_allclose(clipped.to_numpy(), np.maximum(raw.to_numpy(), 0))


def test_custom_k_matches_equation():
    # 0.0200 * 32.2 * (20 + 5) / 2.45 = 6.5714
    result = mcguinness_bordne(series([20.0]), LAT_FAO, k=0.02)
    assert_matches_equation(result, [20.0], [RA_FAO], k=0.02)


def test_result_is_proportional_to_k():
    tmean = series([2.0, 12.0, 25.0])
    base = mcguinness_bordne(tmean, LAT_FAO, k=0.01)
    double = mcguinness_bordne(tmean, LAT_FAO, k=0.02)
    np.testing.assert_allclose(double.to_numpy(), 2 * base.to_numpy())


def test_returns_series_with_input_index():
    tmean = series([10.0, 11.0, 12.0])
    result = mcguinness_bordne(tmean, LAT_FAO)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)


def test_input_is_not_modified():
    tmean = series([-10.0, 10.0])
    original = tmean.copy()
    mcguinness_bordne(tmean, LAT_FAO)
    pd.testing.assert_series_equal(tmean, original)


# LOOKS WRONG: `lat` is documented as "optional", I would expect it to be required, because the signature gives it no default and Ra depends on latitude.

# NOT SETTLED: the latent heat of vaporization is not defined; should lambda be the constant 2.45 MJ kg-1 or depend on tmean (2.501 - 0.002361 * tmean)?
