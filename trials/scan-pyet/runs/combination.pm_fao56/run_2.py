import numpy as np
import pandas as pd
import pytest

from pyet.combination import pm_fao56


def series(value, date="2015-07-06"):
    return pd.Series([value], index=pd.date_range(date, periods=1, freq="D"), dtype=float)


def e0(t):
    # FAO-56 Eq. 11 [kPa]
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def expected_pet(t, u2, rn, es, ea, pressure=101.3, g=0.0):
    # Documented equation, with Delta from FAO-56 Eq. 13 and gamma from Eq. 8
    delta = 4098 * e0(t) / (t + 237.3) ** 2
    gamma = 0.000665 * pressure
    num = 0.408 * delta * (rn - g) + gamma * 900 / (t + 273) * u2 * (es - ea)
    return num / (delta + gamma * (1 + 0.34 * u2))


def value(result):
    return float(result.iloc[0])


def test_basic_case_with_rn_and_mean_rh():
    # es = e0(20) = 2.33828; ea = 0.5*es = 1.16914; Delta = 0.14474; gamma = 0.067365
    # num = 0.408*0.14474*10 + 0.067365*900/293*2*1.16914 = 0.59054 + 0.48384 = 1.07438
    # den = 0.14474 + 0.067365*1.68 = 0.25791; PET = 4.1656
    result = pm_fao56(series(20), series(2), rn=series(10), rh=series(50), pressure=101.3)
    assert value(result) == pytest.approx(4.1656, rel=2e-3)


def test_returns_series_with_input_index():
    tmean = pd.Series([18.0, 20.0, 22.0], index=pd.date_range("2020-05-01", periods=3))
    result = pm_fao56(tmean, 2.0, rn=10.0, rh=50.0, pressure=101.3)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    # each day: the documented equation with es = e0(T), ea = 0.5*es
    expected = expected_pet(tmean.values, 2, 10, e0(tmean.values), 0.5 * e0(tmean.values))
    np.testing.assert_allclose(result.values, expected, rtol=2e-3)


def test_soil_heat_flux_is_subtracted_from_net_radiation():
    # 4.1656 - 0.408*0.14474*2/0.25791 = 4.1656 - 0.4579 = 3.7077
    result = pm_fao56(series(20), series(2), rn=series(10), g=series(2),
                      rh=series(50), pressure=101.3)
    assert value(result) == pytest.approx(3.7077, rel=2e-3)


def test_pressure_from_elevation():
    # FAO-56 Example 2: z = 1800 m
    # P = 101.3*((293 - 0.0065*1800)/293)**5.26 = 81.8 kPa
    pressure = 101.3 * ((293 - 0.0065 * 1800) / 293) ** 5.26
    result = pm_fao56(series(20), series(2), rn=series(10), rh=series(50), elevation=1800)
    expected = expected_pet(20, 2, 10, e0(20), 0.5 * e0(20), pressure=pressure)
    assert value(result) == pytest.approx(expected, rel=2e-3)


def test_es_is_mean_of_tmax_and_tmin_with_mean_rh():
    # es = (e0(25) + e0(15))/2 = (3.16778 + 1.70535)/2 = 2.43656
    # ea = 0.60*es = 1.46194 (FAO-56 Eq. 19)
    result = pm_fao56(series(20), series(2), rn=series(10), tmax=series(25),
                      tmin=series(15), rh=series(60), pressure=101.3)
    expected = expected_pet(20, 2, 10, 2.43656, 1.46194)
    assert value(result) == pytest.approx(expected, rel=2e-3)


def test_ea_from_rhmax_and_rhmin():
    # ea = (e0(15)*0.80 + e0(25)*0.40)/2 = (1.36428 + 1.26711)/2 = 1.31570
    result = pm_fao56(series(20), series(2), rn=series(10), tmax=series(25),
                      tmin=series(15), rhmax=series(80), rhmin=series(40), pressure=101.3)
    expected = expected_pet(20, 2, 10, 2.43656, 1.31570)
    assert value(result) == pytest.approx(expected, rel=2e-3)


def test_ea_from_rhmax_only():
    # FAO-56 Eq. 18: ea = e0(15)*0.80 = 1.36428
    result = pm_fao56(series(20), series(2), rn=series(10), tmax=series(25),
                      tmin=series(15), rhmax=series(80), pressure=101.3)
    expected = expected_pet(20, 2, 10, 2.43656, 1.36428)
    assert value(result) == pytest.approx(expected, rel=2e-3)


def test_supplied_ea_is_used():
    result = pm_fao56(series(20), series(2), rn=series(10), tmax=series(25),
                      tmin=series(15), ea=series(1.4), pressure=101.3)
    # es = 2.43656, ea = 1.4
    expected = expected_pet(20, 2, 10, 2.43656, 1.4)
    assert value(result) == pytest.approx(expected, rel=2e-3)


def test_net_radiation_from_rs_and_rso():
    # Rns = 0.77*20 = 15.4
    # mean sigma*Tk^4 = 4.903e-9*(298.16^4 + 288.16^4)/2 = 36.278
    # Rnl = 36.278*(0.34 - 0.14*sqrt(1.4))*(1.35*20/25 - 0.35)
    #     = 36.278*0.17435*0.73 = 4.617; Rn = 10.783
    result = pm_fao56(series(20), series(2), rs=series(20), rso=series(25),
                      tmax=series(25), tmin=series(15), ea=series(1.4), pressure=101.3)
    expected = expected_pet(20, 2, 10.783, 2.43656, 1.4)
    assert value(result) == pytest.approx(expected, rel=2e-3)


def test_relative_shortwave_radiation_is_limited_to_one():
    # FAO-56 Eq. 39: Rs/Rso <= 1.0, so 27/25 is taken as 1
    # Rns = 0.77*27 = 20.79; Rnl = 36.278*0.17435*1.0 = 6.325; Rn = 14.465
    result = pm_fao56(series(20), series(2), rs=series(27), rso=series(25),
                      tmax=series(25), tmin=series(15), ea=series(1.4), pressure=101.3)
    expected = expected_pet(20, 2, 14.465, 2.43656, 1.4)
    assert value(result) == pytest.approx(expected, rel=2e-3)


def test_fao56_example_17_bangkok_monthly():
    # FAO-56 Example 17: Tmean = 30.2, Rn = 14.33, G = 0.14, u2 = 2,
    # es = 4.42, ea = 2.85, z = 2 m; published ETo = 5.72 mm/d
    result = pm_fao56(series(30.2, "2015-04-15"), series(2, "2015-04-15"),
                      rn=series(14.33, "2015-04-15"), g=0.14,
                      tmax=series(34.8, "2015-04-15"), tmin=series(25.6, "2015-04-15"),
                      ea=series(2.85, "2015-04-15"), elevation=2)
    assert value(result) == pytest.approx(5.72, abs=0.03)


def test_fao56_example_18_brussels_from_sunshine_hours():
    # FAO-56 Example 18, 6 July, 50.80 deg N, z = 100 m, u2 = 2.078, n = 9.25 h
    # Ra = 41.09, N = 16.1, Rs = (0.25 + 0.5*9.25/16.1)*41.09 = 22.07
    # Rso = (0.75 + 2e-5*100)*41.09 = 30.90; Rn = 17.00 - 3.71 = 13.28
    # published ETo = 3.88 mm/d
    result = pm_fao56(series(16.9), series(2.078), n=series(9.25), tmax=series(21.5),
                      tmin=series(12.3), rhmax=series(84), rhmin=series(63),
                      elevation=100, lat=50.8 * np.pi / 180)
    assert value(result) == pytest.approx(3.88, abs=0.03)


def test_negative_values_are_clipped_by_default():
    # rh = 100 so es - ea = 0; Rn = -5 gives a negative result, clipped to 0
    result = pm_fao56(series(20), series(2), rn=series(-5), rh=series(100), pressure=101.3)
    assert value(result) == pytest.approx(0.0, abs=1e-12)


def test_negative_values_kept_without_clipping():
    # 0.408*0.14474*(-5)/0.25791 = -1.1449
    result = pm_fao56(series(20), series(2), rn=series(-5), rh=series(100),
                      pressure=101.3, clip_zero=False)
    assert value(result) == pytest.approx(-1.1449, rel=2e-3)


# LOOKS WRONG: the example is `pm_fao56(tmean, wind, rn=rn, rh=rh)`, I would expect it to also pass pressure or elevation, because gamma in the documented equation depends on atmospheric pressure and neither has a default.
# LOOKS WRONG: kab is given in [degrees], I would expect it to be dimensionless [-], because a coefficient derived from as1 and bs1 for clear-sky radiation is a fraction of extraterrestrial radiation.
# LOOKS WRONG: the result is called "potential evapotranspiration", I would expect "reference evapotranspiration (ETo)", because the cited Allen et al. (1998) method is defined for a hypothetical grass reference surface.
# NOT SETTLED: when rs is given with tmean but without tmax and tmin, should net long-wave radiation be computed from tmean, or should the call be rejected?
