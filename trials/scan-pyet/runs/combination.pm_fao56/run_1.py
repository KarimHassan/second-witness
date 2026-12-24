import numpy as np
import pandas as pd
import pytest

from pyet.combination import pm_fao56

RTOL = 2e-3

# Shared values, T = 20 degC, P = 101.3 kPa, u2 = 2 m/s
# e0(20) = 0.6108*exp(17.27*20/257.3) = 2.338282
# Delta  = 4098*2.338282/257.3**2 = 0.144740
# gamma  = 0.000665*101.3 = 0.067365
# aerodynamic factor = 0.067365*900/293*2 = 0.413844
# denominator = 0.144740 + 0.067365*(1 + 0.34*2) = 0.257912


def series(value, date="2015-09-03"):
    return pd.Series([value], index=pd.date_range(date, periods=1, freq="D"), dtype=float)


def check(result, expected):
    np.testing.assert_allclose(np.asarray(result, dtype=float), [expected], rtol=RTOL)


def base(**kwargs):
    args = dict(rn=series(15), rh=series(50), pressure=101.3)
    args.update(kwargs)
    return pm_fao56(series(20), series(2), **args)


def radiation_case(**kwargs):
    args = dict(
        rs=series(20), rso=series(25), tmax=series(25), tmin=series(15),
        ea=series(1.5), pressure=101.3,
    )
    args.update(kwargs)
    return pm_fao56(series(20), series(2), **args)


def test_basic_net_radiation_and_mean_humidity():
    # (0.408*0.144740*15 + 0.413844*(2.338282-1.169141)) / 0.257912
    # = (0.885809 + 0.483842) / 0.257912 = 5.31054
    check(base(), 5.31054)


def test_soil_heat_flux_is_subtracted():
    # (0.408*0.144740*(15-2) + 0.483842) / 0.257912
    # = (0.767701 + 0.483842) / 0.257912 = 4.85260
    check(base(g=series(2)), 4.85260)


def test_zero_wind_leaves_only_radiation_term():
    # 0.885809 / (0.144740 + 0.067365) = 4.17627
    result = pm_fao56(series(20), series(0), rn=series(15), rh=series(50), pressure=101.3)
    check(result, 4.17627)


def test_pressure_derived_from_elevation():
    # P = 101.3*((293-0.0065*1800)/293)**5.26 = 81.756
    # gamma = 0.000665*81.756 = 0.054368
    # aero = 0.054368*900/293*2*1.169141 = 0.390494
    # den = 0.144740 + 0.054368*1.68 = 0.236078
    # (0.885809 + 0.390494) / 0.236078 = 5.40628
    check(base(pressure=None, elevation=1800), 5.40628)


def test_rhmax_rhmin_with_temperature_extremes():
    # e0(25) = 3.167777, e0(15) = 1.705346, es = 2.436562
    # ea = (1.705346*0.80 + 3.167777*0.40)/2 = 1.315694
    # (0.885809 + 0.413844*(2.436562-1.315694)) / 0.257912 = 5.23308
    result = base(rh=None, rhmax=series(80), rhmin=series(40), tmax=series(25), tmin=series(15))
    check(result, 5.23308)


def test_mean_rh_with_temperature_extremes():
    # es = (3.167777+1.705346)/2 = 2.436562, ea = 0.5*es = 1.218281
    # (0.885809 + 0.413844*1.218281) / 0.257912 = 5.38939
    check(base(tmax=series(25), tmin=series(15)), 5.38939)


def test_actual_vapour_pressure_given():
    # (0.885809 + 0.413844*(2.338282-1.5)) / 0.257912 = 4.77964
    check(base(rh=None, ea=series(1.5)), 4.77964)


def test_net_radiation_from_solar_and_clear_sky_radiation():
    # Rnl = 4.903e-9*(298.16**4+288.16**4)/2 * (0.34-0.14*sqrt(1.5)) * (1.35*20/25-0.35)
    #     = 36.27756*0.168536*0.73 = 4.46327
    # Rn = 0.77*20 - 4.46327 = 10.93673
    # aero = 0.413844*(2.436562-1.5) = 0.387590
    # (0.408*0.144740*10.93673 + 0.387590) / 0.257912 = 4.00698
    check(radiation_case(), 4.00698)


def test_albedo_changes_net_shortwave_radiation():
    # Rn = 0.90*20 - 4.46327 = 13.53673
    # (0.408*0.144740*13.53673 + 0.387590) / 0.257912 = 4.60230
    check(radiation_case(albedo=0.1), 4.60230)


def test_relative_shortwave_radiation_limited_to_one():
    # FAO-56 eq. 39: Rs/Rso <= 1, so cloud factor = 1.35-0.35 = 1
    # Rn = 0.77*28 - 36.27756*0.168536 = 21.56 - 6.11407 = 15.44593
    # (0.408*0.144740*15.44593 + 0.387590) / 0.257912 = 5.03944
    check(radiation_case(rs=series(28)), 5.03944)


def test_clear_sky_radiation_from_latitude_and_elevation():
    # FAO-56 example 8: 20 deg S, 3 September, Ra = 32.1944
    # Rso = (0.75 + 2e-5*0)*32.1944 = 24.1458
    # cloud = 1.35*18/24.1458 - 0.35 = 0.656386
    # Rn = 0.77*18 - 6.11407*0.656386 = 9.84681
    # P at 0 m = 101.3
    # (0.408*0.144740*9.84681 + 0.387590) / 0.257912 = 3.75742
    result = radiation_case(
        rs=series(18), rso=None, pressure=None, elevation=0, lat=np.deg2rad(-20)
    )
    check(result, 3.75742)


def test_solar_radiation_from_sunshine_hours():
    # Ra = 32.1944, omega_s = 1.527026, N = 24/pi*omega_s = 11.6656
    # Rs = (0.25 + 0.5*8/11.6656)*32.1944 = 19.0877
    # Rso = 0.75*32.1944 = 24.1458
    # cloud = 1.35*19.0877/24.1458 - 0.35 = 0.717201
    # Rn = 0.77*19.0877 - 6.11407*0.717201 = 10.31251
    # (0.408*0.144740*10.31251 + 0.387590) / 0.257912 = 3.86405
    result = radiation_case(
        rs=None, rso=None, n=series(8), pressure=None, elevation=0, lat=np.deg2rad(-20)
    )
    check(result, 3.86405)


def test_negative_values_clipped_by_default():
    # 0.408*0.144740*(-5) / 0.257912 = -1.14484, clipped to 0
    result = base(rn=series(-5), rh=series(100))
    np.testing.assert_allclose(np.asarray(result, dtype=float), [0.0], atol=1e-12)


def test_negative_values_kept_without_clipping():
    # es - ea = 0, so 0.408*0.144740*(-5) / 0.257912 = -1.14484
    check(base(rn=series(-5), rh=series(100), clip_zero=False), -1.14484)


def test_series_output_keeps_daily_index_and_values():
    index = pd.date_range("2015-09-03", periods=2, freq="D")
    result = pm_fao56(
        pd.Series([20.0, 20.0], index=index),
        pd.Series([2.0, 2.0], index=index),
        rn=pd.Series([15.0, 13.0], index=index),
        rh=pd.Series([50.0, 50.0], index=index),
        pressure=101.3,
    )
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, index)
    # day 1: 5.31054; day 2: (0.767701 + 0.483842) / 0.257912 = 4.85260
    np.testing.assert_allclose(result.to_numpy(), [5.31054, 4.85260], rtol=RTOL)


# LOOKS WRONG: the example `pm_fao56(tmean, wind, rn=rn, rh=rh)` gives no pressure or elevation, I would expect one of them, because gamma in the equation depends on atmospheric pressure.
# LOOKS WRONG: `wind` is described as "mean day wind speed [m/s]", I would expect "at 2 m height", because the equation uses u2 and FAO-56 requires wind at (or converted to) 2 m.
# LOOKS WRONG: `kab` is given in [degrees], I would expect dimensionless [-], because a coefficient derived from as1 and bs1 for clear-sky radiation is a fraction of extraterrestrial radiation.
# LOOKS WRONG: the result is called "potential evapotranspiration", I would expect "reference evapotranspiration (ET0)", because FAO-56 defines this equation for a hypothetical grass reference surface.

# NOT SETTLED: several humidity inputs can be supplied together (ea, rhmax/rhmin, rh), so which one takes precedence?
