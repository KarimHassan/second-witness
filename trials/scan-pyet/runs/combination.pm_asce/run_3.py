import numpy as np
import pandas as pd
import pytest

from pyet.combination import pm_asce

# Base case (FAO-56 Example 18 weather), ASCE standardized daily equation:
# ET = (0.408*D*(Rn-G) + g*Cn/(T+273)*u2*(es-ea)) / (D + g*(1+Cd*u2))
# e0(T) = 0.6108*exp(17.27*T/(T+237.3))
# e0(21.5) = 2.564421; e0(12.3) = 1.430552; es = 1.997486
# ea = (1.430552*0.84 + 2.564421*0.63)/2 = 1.408625; es-ea = 0.588861
# D = 4098*e0(16.9)/(16.9+237.3)^2 = 4098*1.925485/64617.64 = 0.122113
# P = 101.3*((293-0.0065*100)/293)^5.26 = 100.1235; g = 0.000665*P = 0.066582
# rel=2e-3 allows 0.408 versus 1/2.45 and similar rounding.

INDEX = pd.date_range("2015-07-06", periods=2, freq="D")


def series(value):
    return pd.Series([value, value], index=INDEX, dtype=float)


def weather(**changes):
    kwargs = dict(
        tmean=series(16.9),
        wind=series(2.078),
        rn=series(13.28),
        tmax=series(21.5),
        tmin=series(12.3),
        rhmax=series(84),
        rhmin=series(63),
        elevation=100,
    )
    kwargs.update(changes)
    return kwargs


def check(result, expected, rel=2e-3):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), [expected, expected], rtol=rel
    )


def test_short_reference():
    # rad = 0.408*0.122113*13.28 = 0.661638
    # aero = 0.066582*900/289.9*2.078*0.588861 = 0.252933
    # den = 0.122113 + 0.066582*(1+0.34*2.078) = 0.235737
    # ET = (0.661638+0.252933)/0.235737 = 3.8796
    check(pm_asce(**weather()), 3.8796)


def test_tall_reference():
    # aero = 0.066582*1600/289.9*2.078*0.588861 = 0.449663
    # den = 0.122113 + 0.066582*(1+0.38*2.078) = 0.241271
    # ET = (0.661638+0.449663)/0.241271 = 4.6060
    check(pm_asce(**weather(etype="rs")), 4.6060)


def test_returns_series_with_input_index():
    result = pm_asce(**weather())
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, INDEX)


def test_each_day_uses_its_own_wind():
    wind = pd.Series([2.078, 4.0], index=INDEX)
    # day 1 = 3.8796 (base case)
    # day 2: aero = 0.066582*900/289.9*4*0.588861 = 0.486882
    # den = 0.122113 + 0.066582*2.36 = 0.279247
    # ET = (0.661638+0.486882)/0.279247 = 4.1129
    result = pm_asce(**weather(wind=wind))
    np.testing.assert_allclose(result.to_numpy(), [3.8796, 4.1129], rtol=2e-3)


def test_soil_heat_flux_is_subtracted():
    # rad = 0.408*0.122113*(13.28-1) = 0.611816
    # ET = (0.611816+0.252933)/0.235737 = 3.6683
    check(pm_asce(**weather(g=1.0)), 3.6683)


def test_mean_relative_humidity_with_tmax_tmin():
    # ea = 0.70*1.997486 = 1.398240; es-ea = 0.599246
    # aero = 0.066582*900/289.9*2.078*0.599246 = 0.257396
    # ET = (0.661638+0.257396)/0.235737 = 3.8986
    result = pm_asce(**weather(rhmax=None, rhmin=None, rh=series(70)))
    check(result, 3.8986)


def test_mean_temperature_only():
    # es = e0(16.9) = 1.925485; ea = 0.70*es; es-ea = 0.577646
    # aero = 0.066582*900/289.9*2.078*0.577646 = 0.248118
    # ET = (0.661638+0.248118)/0.235737 = 3.8592
    result = pm_asce(
        **weather(tmax=None, tmin=None, rhmax=None, rhmin=None, rh=series(70))
    )
    check(result, 3.8592)


def test_supplied_actual_vapour_pressure():
    # es-ea = 1.997486-1.2 = 0.797486
    # aero = 0.066582*900/289.9*2.078*0.797486 = 0.342547
    # ET = (0.661638+0.342547)/0.235737 = 4.2598
    result = pm_asce(**weather(rhmax=None, rhmin=None, ea=series(1.2)))
    check(result, 4.2598)


def test_supplied_pressure():
    # g = 0.000665*80 = 0.0532
    # aero = 0.0532*900/289.9*2.078*0.588861 = 0.202097
    # den = 0.122113 + 0.0532*1.70652 = 0.212900
    # ET = (0.661638+0.202097)/0.212900 = 4.0570
    check(pm_asce(**weather(elevation=None, pressure=80.0)), 4.0570)


def test_net_radiation_from_solar_and_clear_sky_radiation():
    # fcd = 1.35*14.5/18.8-0.35 = 0.691223
    # sigma term = 4.901e-9*(294.66^4+285.46^4)/2 = 34.74489
    # Rnl = 34.74489*(0.34-0.14*sqrt(1.408625))*0.691223 = 4.17503
    # Rn = 0.77*14.5-4.17503 = 6.98997
    # ET = (0.408*0.122113*6.98997+0.252933)/0.235737 = 2.5503
    result = pm_asce(**weather(rn=None, rs=series(14.5), rso=series(18.8)))
    check(result, 2.5503, rel=3e-3)


def test_net_radiation_from_solar_radiation_and_latitude():
    # 6 July, day 187, latitude 50.8 deg: Ra = 41.089
    # Rso = (0.75+2e-5*100)*41.089 = 30.899
    # fcd = 1.35*22.07/30.899-0.35 = 0.61426
    # Rn = 0.77*22.07-34.74489*0.173840*0.61426 = 13.2837
    # ET = (0.408*0.122113*13.2837+0.252933)/0.235737 = 3.8804
    index = pd.DatetimeIndex(["2015-07-06"])
    one = lambda value: pd.Series([value], index=index, dtype=float)
    result = pm_asce(
        one(16.9),
        one(2.078),
        rs=one(22.07),
        tmax=one(21.5),
        tmin=one(12.3),
        rhmax=one(84),
        rhmin=one(63),
        elevation=100,
        lat=50.8 * np.pi / 180,
    )
    np.testing.assert_allclose(result.to_numpy(), [3.8804], rtol=3e-3)


def test_negative_value_is_clipped_by_default():
    # rh = 100 gives es-ea = 0; ET = 0.408*0.122113*(-5)/0.235737 < 0, so 0
    result = pm_asce(
        **weather(rn=series(-5), rhmax=None, rhmin=None, rh=series(100))
    )
    np.testing.assert_allclose(result.to_numpy(), [0.0, 0.0], atol=1e-10)


def test_negative_value_is_kept_without_clipping():
    # ET = 0.408*0.122113*(-5)/0.235737 = -0.249111/0.235737 = -1.0567
    result = pm_asce(
        **weather(rn=series(-5), rhmax=None, rhmin=None, rh=series(100)),
        clip_zero=False,
    )
    check(result, -1.0567)

# LOOKS WRONG: the equation is the full Penman-Monteith form with rho_a, c_p, K_min, r_a and r_s, citing Monteith 1965; I would expect the ASCE standardized equation with cn, cd and u2, because that is what the function name and parameters describe.
# LOOKS WRONG: defaults are cn=900 and cd=0.34 while etype='rs' selects alfalfa; I would expect a statement that 'rs' uses cn=1600 and cd=0.38, because the defaults apply only to the daily short reference.
# LOOKS WRONG: the result is called "potential evapotranspiration"; I would expect "reference evapotranspiration", because ASCE-PM defines ET for standardized grass or alfalfa surfaces.
# LOOKS WRONG: kab is given in [degrees]; I would expect a dimensionless coefficient, because a quantity derived from as1 and bs1 for scaling radiation is not an angle.
# LOOKS WRONG: bs1 is an "empirical coefficient for extraterrestrial radiation"; I would expect it to be described through as1+bs1, the fraction of extraterrestrial radiation reaching the earth on clear days (n = N).
# NOT SETTLED: wind has no measurement height; must it be the 2 m wind speed, or will the function convert from another height?
# NOT SETTLED: cn and cd can be passed together with etype='rs'; should the explicit values or the etype values take precedence?
