import numpy as np
import pandas as pd
import pytest

from pyet.combination import pm

# Shared base case: T = 20 degC, P = 101.3 kPa, u2 = 2 m/s, Rn = 15, G = 0,
# ea = 1.4 kPa, r_s = 70 s/m.
# es     = 0.6108*exp(17.27*20/257.3) = 2.338282 kPa
# delta  = 4098*es/257.3**2 = 0.144740 kPa/K
# gamma  = 0.000665*101.3 = 0.0673645 kPa/K
# lambda = 2.45 MJ/kg
# rho_a  = 101.3/(0.287*1.01*(20+273)) = 1.192720 kg/m3
# cp     = 0.001013 MJ/kg/K, K_min = 86400 s/d
# rho_a*cp*K_min = 104.3907
# rel=0.01 allows for the usual variants of lambda and rho_a.
REL = 0.01


def series(value):
    return pd.Series([value, value, value],
                     index=pd.date_range("2001-06-01", periods=3, freq="D"))


def run(tmean=20.0, wind=2.0, **kwargs):
    args = {"rn": 15.0, "ea": 1.4, "pressure": 101.3, "r_s": 70.0}
    args.update(kwargs)
    for key in ("rn", "g", "ea", "rh", "tmax", "tmin", "rhmax", "rhmin"):
        if args.get(key) is not None:
            args[key] = series(args[key])
    return pm(series(tmean), series(wind), **args)


def check(result, expected):
    assert isinstance(result, pd.Series)
    np.testing.assert_allclose(result.to_numpy(), np.full(3, expected),
                               rtol=REL)


def test_base_case():
    # ra = 208/2 = 104; aero = 104.3907*0.938282/104 = 0.941807
    # num = 0.144740*15 + 0.941807 = 3.112907
    # den = 2.45*(0.144740 + 0.0673645*(1+70/104)) = 0.630743
    check(run(), 4.93530)


def test_output_keeps_daily_index():
    result = run()
    pd.testing.assert_index_equal(result.index, series(0.0).index)


def test_soil_heat_flux_is_subtracted():
    # num = 0.144740*(15-5) + 0.941807 = 2.389207; /0.630743
    check(run(g=5.0), 3.78792)


def test_wind_changes_aerodynamic_resistance():
    # ra = 208/4 = 52; num = 2.171100 + 1.883614 = 4.054714
    # den = 2.45*(0.144740 + 0.0673645*(1+70/52)) = 0.741831
    check(run(wind=4.0), 5.46582)


def test_zero_surface_resistance():
    # den = 2.45*(0.144740 + 0.0673645) = 0.519656; 3.112907/den
    check(run(r_s=0.0), 5.99033)


def test_mean_relative_humidity():
    # ea = 0.60*2.338282 = 1.402969; aero = 1.003757*0.935313 = 0.938827
    # (2.171100 + 0.938827)/0.630743
    check(run(ea=None, rh=60.0), 4.93058)


def test_tmax_tmin_rhmax_rhmin():
    # e0(26) = 3.361439, e0(14) = 1.598606, es = 2.480023
    # ea = (1.598606*0.80 + 3.361439*0.40)/2 = 1.311730
    # aero = 1.003757*(2.480023-1.311730) = 1.172682
    # (2.171100 + 1.172682)/0.630743
    check(run(ea=None, tmax=26.0, tmin=14.0, rhmax=80.0, rhmin=40.0), 5.30134)


def test_lai_eff_method_0():
    # LAI_eff = 0.5*3 = 1.5; r_s = 100/1.5 = 66.6667
    # den = 2.45*(0.144740 + 0.0673645*(1+66.6667/104)) = 0.625453
    check(run(r_s=None, lai=3.0, r_l=100, lai_eff=0), 4.97704)


def test_lai_eff_method_1():
    # LAI_eff = 3/(0.3*3+1.2) = 1.428571; r_s = 100/1.428571 = 70
    check(run(r_s=None, lai=3.0, r_l=100, lai_eff=1), 4.93530)


def test_lai_eff_method_2_below_cap():
    # LAI = 3 is below 4, so LAI_eff = 1.5 and r_s = 66.6667
    check(run(r_s=None, lai=3.0, r_l=100, lai_eff=2), 4.97704)


def test_co2_increases_surface_resistance():
    # f_co2 = 1 + 0.0009*(600-300) = 1.27; r_s = 1.27*100/1.5 = 84.6667
    # den = 2.45*(0.144740 + 0.0673645*(1+84.6667/104)) = 0.654018
    check(run(r_s=None, lai=3.0, r_l=100, co2=600, srs=0.0009), 4.75967)


def test_ra_method_1():
    # h = 0.5, zw = zh = 2, d = 2h/3 = 0.333333, zom = 0.123h = 0.0615
    # zoh = 0.1*zom = 0.00615
    # ra = ln(27.1003)*ln(271.003)/(0.41**2*2) = 54.9805
    # aero = 104.3907*0.938282/54.9805 = 1.781504; num = 3.952604
    # den = 2.45*(0.144740 + 0.0673645*(1+70/54.9805)) = 0.729786
    check(run(ra_method=1, croph=0.5), 5.41611)


def test_negative_value_clipped_to_zero():
    # ea = es, so aero = 0; 0.144740*(-5) < 0, clipped to 0
    result = run(rn=-5.0, ea=2.338282)
    np.testing.assert_allclose(result.to_numpy(), 0.0, atol=1e-6)


def test_negative_value_kept_without_clipping():
    # 0.144740*(-5)/0.630743 = -1.14737
    check(run(rn=-5.0, ea=2.338282, clip_zero=False), -1.14737)


# LOOKS WRONG: a_s and a_sh are documented inputs and Schymanski (2017) is cited, but the equation uses neither; I would expect gamma to be scaled by a_sh/a_s, or the parameters to be described as unused.
# LOOKS WRONG: a_sh is described with "(2)" while its default is 1; I would expect the text and default to agree or the meaning of 2 to be explained.
# LOOKS WRONG: the example pm(tmean, wind, rn=rn, rh=rh) gives neither pressure nor elevation; I would expect one of them, since gamma and air density depend on pressure and no default is documented.
# LOOKS WRONG: kab is given in [degrees]; I would expect a dimensionless coefficient, since it is derived from as1 and bs1 to estimate clear-sky radiation.

# NOT SETTLED: for lai_eff=2 and LAI > 4, "(LAI>4=4)" can mean LAI is capped at 4 (LAI_eff = 2) or LAI_eff is 4; which is intended?
# NOT SETTLED: when both lai and r_s are omitted, the source of LAI is not stated; is it derived from croph (and by which formula, e.g. 24*croph) or something else?
