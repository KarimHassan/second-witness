import numpy as np
import pandas as pd
import pytest

from pyet.combination import pm_fao56


def series(value, date="2015-07-06"):
    values = np.atleast_1d(np.asarray(value, dtype=float))
    return pd.Series(values, index=pd.date_range(date, periods=len(values), freq="D"))


def svp(t):
    # FAO-56 eq. 11
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def fao_pressure(z):
    # FAO-56 eq. 7
    return 101.3 * ((293 - 0.0065 * z) / 293) ** 5.26


def fao_et0(t, u, rn, es, ea, pressure=101.3, g=0.0):
    # FAO-56 eq. 6, with Delta from eq. 13 and gamma from eq. 8
    delta = 4098 * svp(t) / (t + 237.3) ** 2
    gamma = 0.000665 * pressure
    num = 0.408 * delta * (rn - g) + gamma * 900 / (t + 273) * u * (es - ea)
    return num / (delta + gamma * (1 + 0.34 * u))


def fao_rnl(tmax, tmin, ea, rs, rso):
    # FAO-56 eq. 39, with Rs/Rso limited to 1.0
    t4 = ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2
    ratio = min(rs / rso, 1.0)
    return 4.903e-9 * t4 * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * ratio - 0.35)


def fao_ra(lat, doy):
    # FAO-56 eq. 21 and 23-25
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(-np.tan(lat) * np.tan(dec))
    return (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.sin(ws)
    )


def check(result, expected, **tol):
    tol = tol or {"rel": 1e-3}
    assert np.asarray(result, dtype=float) == pytest.approx(
        np.atleast_1d(expected), **tol
    )


def test_net_radiation_and_mean_rh():
    result = pm_fao56(series(20), series(2), rn=series(15), rh=series(50), pressure=101.3)
    # es=e(20)=2.3383, ea=0.5*2.3383=1.1691, Delta=0.14474, gamma=0.06736
    # (0.408*0.14474*15 + 0.06736*900/293*2*1.1691) / (0.14474+0.06736*1.68) = 5.311
    check(result, fao_et0(20, 2, 15, svp(20), 0.5 * svp(20)))


def test_soil_heat_flux_is_subtracted():
    result = pm_fao56(series(20), series(2), rn=series(15), g=series(2), rh=series(50),
                      pressure=101.3)
    # (0.408*0.14474*13 + 0.4837) / 0.2579 = 4.853
    check(result, fao_et0(20, 2, 15, svp(20), 0.5 * svp(20), g=2))


def test_rhmax_and_rhmin():
    result = pm_fao56(series(20), series(2), rn=series(15), tmax=series(26),
                      tmin=series(14), rhmax=series(80), rhmin=series(40), pressure=101.3)
    # es=(3.3614+1.5986)/2=2.4800, ea=(1.5986*0.8+3.3614*0.4)/2=1.3117
    # (0.8858 + 0.06736*900/293*2*1.1683) / 0.2579 = 5.309
    es = (svp(26) + svp(14)) / 2
    ea = (svp(14) * 0.8 + svp(26) * 0.4) / 2
    check(result, fao_et0(20, 2, 15, es, ea))


def test_rhmax_only():
    result = pm_fao56(series(20), series(2), rn=series(15), tmax=series(26),
                      tmin=series(14), rhmax=series(80), pressure=101.3)
    # ea=e(14)*0.8=1.2789, es-ea=1.2011
    # (0.8858 + 0.06736*900/293*2*1.2011) / 0.2579 = 5.362
    es = (svp(26) + svp(14)) / 2
    check(result, fao_et0(20, 2, 15, es, svp(14) * 0.8))


def test_mean_rh_with_temperature_extremes():
    result = pm_fao56(series(20), series(2), rn=series(15), tmax=series(26),
                      tmin=series(14), rh=series(60), pressure=101.3)
    # es=2.4800, ea=0.6*2.4800=1.4880, es-ea=0.9920
    # (0.8858 + 0.06736*900/293*2*0.9920) / 0.2579 = 5.027
    es = (svp(26) + svp(14)) / 2
    check(result, fao_et0(20, 2, 15, es, 0.6 * es))


def test_pressure_from_elevation():
    result = pm_fao56(series(20), series(2), rn=series(15), rh=series(50), elevation=1800)
    # P=101.3*((293-11.7)/293)^5.26=81.76, gamma=0.05437
    # (0.8858 + 0.05437*7.1824) / (0.14474+0.05437*1.68) = 5.406
    check(result, fao_et0(20, 2, 15, svp(20), 0.5 * svp(20), fao_pressure(1800)))


def test_net_radiation_from_rs_and_rso():
    result = pm_fao56(series(20), series(2), rs=series(20), rso=series(25),
                      tmax=series(26), tmin=series(14), ea=series(1.4), pressure=101.3)
    # Rns=0.77*20=15.4, Rnl=36.305*0.17435*(1.35*0.8-0.35)=4.621, Rn=10.779
    # (0.408*0.14474*10.779 + 0.4468) / 0.2579 = 4.201
    rn = 0.77 * 20 - fao_rnl(26, 14, 1.4, 20, 25)
    check(result, fao_et0(20, 2, rn, (svp(26) + svp(14)) / 2, 1.4))


def test_relative_shortwave_radiation_is_limited_to_one():
    result = pm_fao56(series(20), series(2), rs=series(27), rso=series(25),
                      tmax=series(26), tmin=series(14), ea=series(1.4), pressure=101.3)
    # Rns=0.77*27=20.79, Rnl=36.305*0.17435*1.0=6.330, Rn=14.460
    # (0.408*0.14474*14.460 + 0.4468) / 0.2579 = 5.044
    rn = 0.77 * 27 - fao_rnl(26, 14, 1.4, 27, 25)
    check(result, fao_et0(20, 2, rn, (svp(26) + svp(14)) / 2, 1.4))


def test_clear_sky_radiation_from_latitude_and_elevation():
    lat = np.deg2rad(-20)
    date = "2015-09-03"
    result = pm_fao56(series(20, date), series(2, date), rs=series(20, date),
                      tmax=series(26, date), tmin=series(14, date),
                      ea=series(1.4, date), elevation=500, lat=lat)
    # Ra=32.19 (FAO example 8), Rso=(0.75+2e-5*500)*32.19=24.47
    # Rnl=36.305*0.17435*(1.35*20/24.47-0.35)=4.769, Rn=15.4-4.769=10.631
    # gamma=0.06353; (0.408*0.14474*10.631 + 0.4215) / 0.2515 = 4.173
    rso = (0.75 + 2e-5 * 500) * fao_ra(lat, 246)
    rn = 0.77 * 20 - fao_rnl(26, 14, 1.4, 20, rso)
    check(result, fao_et0(20, 2, rn, (svp(26) + svp(14)) / 2, 1.4, fao_pressure(500)))


def test_fao56_example_17_monthly_bangkok():
    date = "2015-04-15"
    result = pm_fao56(series(30.2, date), series(2, date), rn=series(14.33, date),
                      g=series(0.14, date), tmax=series(34.8, date),
                      tmin=series(25.6, date), ea=series(2.85, date), elevation=2)
    # FAO-56 example 17: (0.408*0.246*14.19 + 0.0674*900/303.2*2*1.57)
    # / (0.246+0.0674*1.68) = 5.72
    check(result, 5.72, abs=0.02)


def test_fao56_example_18_daily_brussels():
    result = pm_fao56(series(16.9), series(2.078), n=series(9.25), tmax=series(21.5),
                      tmin=series(12.3), rhmax=series(84), rhmin=series(63),
                      elevation=100, lat=np.deg2rad(50.8))
    # FAO-56 example 18: Rn=13.28, es=1.997, ea=1.409, Delta=0.122, gamma=0.0666
    # (0.408*0.122*13.28 + 0.0666*900/289.9*2.078*0.589) / (0.122+0.0666*1.706) = 3.88
    check(result, 3.88, abs=0.03)


def test_negative_values_clipped_by_default():
    result = pm_fao56(series(20), series(2), rn=series(-5), rh=series(100), pressure=101.3)
    # 0.408*0.14474*(-5)/0.2579 = -1.145, clipped to 0
    check(result, 0.0, abs=1e-12)


def test_negative_values_kept_without_clipping():
    result = pm_fao56(series(20), series(2), rn=series(-5), rh=series(100),
                      pressure=101.3, clip_zero=False)
    # es-ea=0, so 0.408*0.14474*(-5)/0.2579 = -1.145
    check(result, fao_et0(20, 2, -5, svp(20), svp(20)))


def test_daily_series_is_computed_elementwise_and_keeps_index():
    tmean = series([20, 20])
    result = pm_fao56(tmean, series([2, 4]), rn=series([15, 15]), rh=series([50, 50]),
                      pressure=101.3)
    # u=2: 5.311; u=4: (0.8858+0.9673)/(0.14474+0.06736*2.36) = 6.103
    expected = [fao_et0(20, u, 15, svp(20), 0.5 * svp(20)) for u in (2, 4)]
    check(result, expected)
    assert result.index.equals(tmean.index)


# LOOKS WRONG: the example `pm_fao56(tmean, wind, rn=rn, rh=rh)` is stated as valid usage; I would expect it to include `pressure` or `elevation`, because the psychrometric constant in the equation cannot be determined without one.
# LOOKS WRONG: `kab` is described as a coefficient in [degrees] derived from as1 and bs1; I would expect a dimensionless [-] value, because a clear-sky coefficient such as as1+bs1 is a fraction of extraterrestrial radiation.
# LOOKS WRONG: the result is called "potential evapotranspiration"; I would expect "reference crop evapotranspiration (ET0)", because that is what the FAO-56 Penman-Monteith equation with these constants defines.
# NOT SETTLED: both `pressure` and `elevation` can be supplied and may disagree; which one takes precedence for the psychrometric constant and, separately, for clear-sky radiation?
# NOT SETTLED: net longwave radiation in FAO-56 uses tmax and tmin; when `rs` is given with only `tmean`, should the function substitute tmean or reject the input?
