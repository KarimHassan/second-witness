import numpy as np
import pandas as pd
import pytest

from pyet.combination import pm_asce

# Expected values use the ASCE standardized form (Walter et al., 2000):
#   ET = (0.408*D*(Rn-G) + g*Cn/(T+273)*u2*(es-ea)) / (D + g*(1+Cd*u2))
#   e0(T) = 0.6108*exp(17.27*T/(T+237.3))
#   D = 4098*e0(Tmean)/(Tmean+237.3)**2
#   g = 0.000665*P
# At Tmean=20 and z=0:
#   e0(20) = 2.33828, D = 4098*2.33828/257.3**2 = 0.144740
#   g = 0.000665*101.3 = 0.0673645
# rtol=5e-3 allows for rounded constants (e.g. 0.408 versus 1/lambda(T)).
RTOL = 5e-3


def series(*values, start="2015-09-03"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def base(**kwargs):
    args = dict(tmean=series(20), wind=series(2), rn=series(15),
                rh=series(50), elevation=0)
    args.update(kwargs)
    return pm_asce(**args)


def check(result, *expected):
    np.testing.assert_allclose(np.asarray(result, dtype=float), expected,
                               rtol=RTOL)


def test_grass_reference():
    # ea = 0.5*2.33828 = 1.16914; es-ea = 1.16914
    # rad = 0.408*0.144740*15 = 0.885809
    # aero = 0.0673645*900/293*2*1.16914 = 0.483840
    # den = 0.144740 + 0.0673645*(1+0.34*2) = 0.257912
    # ET = (0.885809+0.483840)/0.257912 = 5.3105
    check(base(), 5.3105)


def test_alfalfa_reference_uses_cn_1600_cd_038():
    # aero = 0.0673645*1600/293*2*1.16914 = 0.860162
    # den = 0.144740 + 0.0673645*(1+0.38*2) = 0.263302
    # ET = (0.885809+0.860162)/0.263302 = 6.6311
    check(base(etype="rs"), 6.6311)


def test_custom_cn_cd_are_used():
    # Same arithmetic as the alfalfa case: ET = 6.6311
    check(base(cn=1600, cd=0.38), 6.6311)


def test_soil_heat_flux_is_subtracted():
    # rad = 0.408*0.144740*(15-2) = 0.767701
    # ET = (0.767701+0.483840)/0.257912 = 4.8526
    check(base(g=2), 4.8526)


def test_zero_wind_leaves_radiation_term():
    # ET = 0.885809/(0.144740+0.0673645) = 4.1763
    check(base(wind=series(0)), 4.1763)


def test_elevation_sets_pressure():
    # P = 101.3*((293-0.0065*1800)/293)**5.26 = 81.756
    # g = 0.000665*81.756 = 0.054368
    # aero = 0.054368*900/293*2*1.16914 = 0.390495
    # den = 0.144740 + 0.054368*1.68 = 0.236078
    # ET = (0.885809+0.390495)/0.236078 = 5.4063
    check(base(elevation=1800), 5.4063)


def test_pressure_given_directly():
    # Same pressure as the 1800 m case: ET = 5.4063
    check(base(elevation=None, pressure=81.756), 5.4063)


def test_rhmax_rhmin_with_tmax_tmin():
    # e0(25) = 3.16778, e0(15) = 1.70535, es = 2.43657
    # ea = (1.70535*0.8 + 3.16778*0.4)/2 = 1.31570
    # aero = 0.0673645*900/293*2*(2.43657-1.31570) = 0.463865
    # ET = (0.885809+0.463865)/0.257912 = 5.2331
    result = base(rh=None, tmax=series(25), tmin=series(15),
                  rhmax=series(80), rhmin=series(40))
    check(result, 5.2331)


def test_actual_vapour_pressure_given():
    # es-ea = 2.43657-1.2 = 1.23657
    # aero = 0.0673645*900/293*2*1.23657 = 0.511747
    # ET = (0.885809+0.511747)/0.257912 = 5.4187
    result = base(rh=None, tmax=series(25), tmin=series(15), ea=series(1.2))
    check(result, 5.4187)


def test_net_radiation_from_solar_and_clear_sky_radiation():
    # Rns = (1-0.23)*20 = 15.4
    # sigma*mean(Tk**4) = 4.903e-9*(298.16**4+288.16**4)/2 = 36.2776
    # 0.34-0.14*sqrt(1.2) = 0.186638
    # fcd = 1.35*20/25-0.35 = 0.73
    # Rnl = 36.2776*0.186638*0.73 = 4.94267; Rn = 10.45733
    # rad = 0.408*0.144740*10.45733 = 0.617546
    # ET = (0.617546+0.511747)/0.257912 = 4.3786
    result = base(rn=None, rh=None, rs=series(20), rso=series(25),
                  tmax=series(25), tmin=series(15), ea=series(1.2))
    check(result, 4.3786)


def test_clear_sky_radiation_from_latitude():
    # FAO-56 example 8: 20 deg S on 3 September, Ra = 32.2
    # Rso = (0.75+2e-5*0)*32.2 = 24.15
    # fcd = 1.35*18/24.15-0.35 = 0.656211
    # Rnl = 36.2776*0.186638*0.656211 = 4.44306
    # Rn = 0.77*18-4.44306 = 9.41694
    # ET = (0.408*0.144740*9.41694+0.511747)/0.257912 = 4.1404
    result = base(rn=None, rh=None, rs=series(18), lat=np.radians(-20),
                  tmax=series(25), tmin=series(15), ea=series(1.2))
    check(result, 4.1404)


def test_solar_radiation_from_sunshine_hours():
    # Rs = (0.25+0.5*8/12)*32.2 = 18.7833
    # fcd = 1.35*(0.583333/0.75)-0.35 = 0.70
    # Rnl = 36.2776*0.186638*0.70 = 4.73955
    # Rn = 0.77*18.7833-4.73955 = 9.72362
    # ET = (0.408*0.144740*9.72362+0.511747)/0.257912 = 4.2106
    result = base(rn=None, rh=None, n=series(8), nn=series(12),
                  lat=np.radians(-20), tmax=series(25), tmin=series(15),
                  ea=series(1.2))
    check(result, 4.2106)


def test_negative_values_clipped_by_default():
    # raw ET = 0.408*0.144740*(-5)/(0.144740+0.0673645) = -1.3921 -> 0
    result = base(wind=series(0), rn=series(-5))
    np.testing.assert_allclose(np.asarray(result, dtype=float), [0.0],
                               atol=1e-12)


def test_negative_values_kept_without_clipping():
    # ET = 0.408*0.144740*(-5)/(0.144740+0.0673645) = -1.3921
    check(base(wind=series(0), rn=series(-5), clip_zero=False), -1.3921)


def test_multiple_days_keep_index():
    # day 1: ET = 5.3105
    # day 2: (0.408*0.144740*10+0.483840)/0.257912 = 4.1657
    tmean = series(20, 20)
    result = pm_asce(tmean, series(2, 2), rn=series(15, 10),
                     rh=series(50, 50), elevation=0)
    check(result, 5.3105, 4.1657)
    pd.testing.assert_index_equal(result.index, tmean.index)


# LOOKS WRONG: the equation is the general Monteith (1965) form with r_a and r_s, I would expect the ASCE standardized equation with cn, cd and u2, because the method is ASCE-PM and cn and cd do not appear in the stated equation.
# LOOKS WRONG: the defaults are cn=900 and cd=0.34 whatever etype is, I would expect etype="rs" to select 1600 and 0.38, because the grass constants do not describe the alfalfa reference.
# LOOKS WRONG: the example passes neither elevation nor pressure, I would expect one of them, because the psychrometric constant depends on air pressure.
# LOOKS WRONG: kab has unit [degrees], I would expect it to be dimensionless [-], because it is derived from the dimensionless radiation coefficients as1 and bs1.
# NOT SETTLED: wind is given without a measurement height; must it be the 2 m wind speed, or is it measured elsewhere and to be converted?
# NOT SETTLED: with mean rh plus tmax and tmin, should ea be rh/100 times e0(tmean) or times the mean of e0(tmax) and e0(tmin)?
