import numpy as np
import pandas as pd
import pytest

from pyet.combination import priestley_taylor

# tmean = 21.6 is used so that lambda = 2.45 (FAO-56) and
# lambda = 2.501 - 0.002361 * T give the same value.
#
# es(21.6) = 0.6108 * exp(17.27 * 21.6 / 258.9) = 2.580151 kPa
# delta = 4098 * 2.580151 / 258.9**2 = 0.157744 kPa/degC
# gamma = 0.000665 * 101.3 = 0.067365 kPa/degC
# delta / (delta + gamma) = 0.700746
# PET(Rn - G = 15) = 1.26 * 0.700746 * 15 / 2.45 = 5.40575 mm/d
TMEAN = 21.6
PET_15 = 5.40575


def series(value, periods=3, start="2015-07-06"):
    index = pd.date_range(start, periods=periods, freq="D")
    return pd.Series(value, index=index, dtype=float)


def check(result, expected, rel=1e-3):
    np.testing.assert_allclose(np.asarray(result, dtype=float), expected,
                               rtol=rel, atol=1e-9)


def radiation_inputs():
    return dict(tmax=series(26.6), tmin=series(16.6), rhmax=series(80.0),
                rhmin=series(50.0), pressure=101.3)


def test_net_radiation_given():
    result = priestley_taylor(series(TMEAN), rn=series(15.0), pressure=101.3)
    # 1.26 * 0.700746 * 15 / 2.45 = 5.40575
    check(result, PET_15)


def test_returns_series_with_same_index():
    tmean = series(TMEAN)
    result = priestley_taylor(tmean, rn=series(15.0), pressure=101.3)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)


def test_each_day_uses_its_own_net_radiation():
    rn = series([5.0, 10.0, 15.0])
    result = priestley_taylor(series(TMEAN), rn=rn, pressure=101.3)
    # 5.40575 * 5/15 = 1.80192; 5.40575 * 10/15 = 3.60383; 5.40575
    check(result, [1.80192, 3.60383, PET_15])


def test_soil_heat_flux_is_subtracted():
    result = priestley_taylor(series(TMEAN), rn=series(15.0), g=series(2.0),
                              pressure=101.3)
    # 5.40575 * (15 - 2) / 15 = 4.68498
    check(result, 4.68498)


def test_alpha_scales_result():
    result = priestley_taylor(series(TMEAN), rn=series(15.0), alpha=1.0,
                              pressure=101.3)
    # 5.40575 / 1.26 = 4.29028
    check(result, 4.29028)


def test_pressure_from_elevation():
    result = priestley_taylor(series(TMEAN), rn=series(15.0), elevation=1000)
    # P = 101.3 * ((293 - 6.5) / 293)**5.26 = 90.0247 kPa
    # gamma = 0.000665 * 90.0247 = 0.059866
    # 1.26 * 0.157744 / (0.157744 + 0.059866) * 15 / 2.45 = 5.59202
    check(result, 5.59202)


def test_negative_values_clipped_by_default():
    result = priestley_taylor(series(TMEAN), rn=series(-3.0), pressure=101.3)
    # 5.40575 * -3/15 = -1.08115, clipped to 0
    check(result, 0.0)


def test_negative_values_kept_without_clipping():
    result = priestley_taylor(series(TMEAN), rn=series(-3.0), pressure=101.3,
                              clip_zero=False)
    # 5.40575 * -3/15 = -1.08115
    check(result, -1.08115)


def test_net_radiation_from_solar_radiation_with_rhmax_rhmin():
    result = priestley_taylor(series(TMEAN), rs=series(20.0), rso=series(25.0),
                              **radiation_inputs())
    # es(26.6) = 3.482526; es(16.6) = 1.889153
    # ea = (1.889153 * 0.80 + 3.482526 * 0.50) / 2 = 1.626293
    # Rnl = 4.903e-9 * (299.76**4 + 289.76**4) / 2
    #       * (0.34 - 0.14 * sqrt(1.626293)) * (1.35 * 20/25 - 0.35)
    #     = 37.07535 * 0.161463 * 0.73 = 4.37000
    # Rn = (1 - 0.23) * 20 - 4.37000 = 11.03000
    # PET = 5.40575 * 11.03000 / 15 = 3.97503
    check(result, 3.97503)


def test_net_radiation_with_mean_relative_humidity():
    result = priestley_taylor(series(TMEAN), rs=series(20.0), rso=series(25.0),
                              tmax=series(26.6), tmin=series(16.6),
                              rh=series(65.0), pressure=101.3)
    # FAO-56 eq. 19: ea = 0.65 * (3.482526 + 1.889153) / 2 = 1.745796
    # Rnl = 37.07535 * (0.34 - 0.14 * sqrt(1.745796)) * 0.73 = 4.19562
    # Rn = 15.4 - 4.19562 = 11.20438
    # PET = 5.40575 * 11.20438 / 15 = 4.03788
    check(result, 4.03788)


def test_albedo_changes_net_shortwave_radiation():
    result = priestley_taylor(series(TMEAN), rs=series(20.0), rso=series(25.0),
                              albedo=0.1, **radiation_inputs())
    # Rn = (1 - 0.1) * 20 - 4.37000 = 13.63000
    # PET = 5.40575 * 13.63 / 15 = 4.91203
    check(result, 4.91203)


def test_clear_sky_radiation_from_latitude():
    result = priestley_taylor(series(TMEAN, periods=1), rs=series(22.0, 1),
                              tmax=series(26.6, 1), tmin=series(16.6, 1),
                              rhmax=series(80.0, 1), rhmin=series(50.0, 1),
                              pressure=101.3, elevation=0,
                              lat=50.8 * np.pi / 180)
    # FAO-56 example 18 (6 July, 50.8 N): Ra = 41.09
    # Rso = 0.75 * 41.09 = 30.8175
    # Rnl = 37.07535 * 0.161463 * (1.35 * 22/30.8175 - 0.35) = 3.67410
    # Rn = 0.77 * 22 - 3.67410 = 13.26590
    # PET = 5.40575 * 13.26590 / 15 = 4.78081
    check(result, 4.78081, rel=2e-3)


def test_solar_radiation_from_sunshine_duration():
    result = priestley_taylor(series(TMEAN, periods=1), n=series(8.0, 1),
                              nn=series(16.0, 1), tmax=series(26.6, 1),
                              tmin=series(16.6, 1), rhmax=series(80.0, 1),
                              rhmin=series(50.0, 1), pressure=101.3,
                              elevation=0, lat=50.8 * np.pi / 180)
    # Ra = 41.09; Rs = (0.25 + 0.5 * 8/16) * 41.09 = 20.545
    # Rso = 0.75 * 41.09 = 30.8175; Rs/Rso = 2/3
    # Rnl = 37.07535 * 0.161463 * (1.35 * 2/3 - 0.35) = 3.29246
    # Rn = 0.77 * 20.545 - 3.29246 = 12.52719
    # PET = 5.40575 * 12.52719 / 15 = 4.51458
    check(result, 4.51458, rel=2e-3)


# LOOKS WRONG: the example `priestley_taylor(tmean, rn=rn, rh=rh)` gives neither pressure nor elevation; I would expect one of them, because gamma in the documented equation depends on air pressure.
# LOOKS WRONG: `kab` is given in [degrees]; I would expect it to be dimensionless [-], because a coefficient derived from as1 and bs1 (such as as1 + bs1) is a fraction of radiation.

# NOT SETTLED: latent heat of vaporization; should lambda be the constant 2.45 MJ/kg or depend on temperature, such as 2.501 - 0.002361 * tmean?
# NOT SETTLED: clear-sky radiation when rso and kab are omitted and elevation is above zero; should Rso be (0.75 + 2e-5 * elevation) * Ra or (as1 + bs1) * Ra?
