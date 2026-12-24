import numpy as np
import pandas as pd
import pytest

from pyet.combination import pm

# Shared base case: T = 20 degC, P = 101.3 kPa, u2 = 2 m/s, ea = 1.4 kPa
# es     = 0.6108*exp(17.27*20/257.3)              = 2.338279 kPa
# Delta  = 4098*es/257.3**2                        = 0.144740 kPa/K
# lambda = 2.501 - 0.002361*20                     = 2.45378 MJ/kg
# gamma  = 0.001013*101.3/(0.622*lambda)           = 0.067234 kPa/K
# rho    = 101.3/(1.01*293.16*0.287)               = 1.192069 kg/m3
# K      = rho*0.001013*86400                      = 104.3337
# ra     = 208/2                                   = 104 s/m


def series(value):
    return pd.Series([value] * 3, index=pd.date_range("2001-06-01", periods=3))


def run(**kwargs):
    args = dict(
        tmean=series(20.0),
        wind=series(2.0),
        rn=series(10.0),
        ea=series(1.4),
        pressure=101.3,
        r_s=70.0,
    )
    args.update(kwargs)
    return pm(**args)


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), np.full(3, expected), rtol=0.005
    )


def test_base_case():
    # num = 0.144740*10 + 104.3337*(2.338279-1.4)/104 = 2.388689
    # den = 2.45378*(0.144740 + 0.067234*(1+70/104))  = 0.631181
    # PET = 2.388689/0.631181                         = 3.7845
    check(run(), 3.7845)


def test_returns_series_with_input_index():
    result = run()
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, series(0.0).index)


def test_soil_heat_flux_is_subtracted():
    # num = 0.144740*(10-2) + 0.941289 = 2.099209
    # PET = 2.099209/0.631181          = 3.3259
    check(run(g=series(2.0)), 3.3259)


def test_higher_wind_speed():
    # ra  = 208/4 = 52
    # num = 1.447400 + 104.3337*0.938279/52           = 3.329978
    # den = 2.45378*(0.144740 + 0.067234*(1+70/52))   = 0.742222
    # PET = 3.329978/0.742222                         = 4.4865
    check(run(wind=series(4.0)), 4.4865)


def test_surface_resistance_from_lai():
    # co2 = 300 -> f = 1; LAI_eff = 0.5*2 = 1; r_s = 100/1 = 100
    # den = 2.45378*(0.144740 + 0.067234*(1+100/104)) = 0.678770
    # PET = 2.388689/0.678770                         = 3.5192
    check(run(r_s=None, lai=2.0, r_l=100), 3.5192)


def test_co2_increases_surface_resistance():
    # f = 1+0.0009*(600-300) = 1.27; r_s = 1.27*100/1 = 127
    # den = 2.45378*(0.144740 + 0.067234*(1+127/104)) = 0.721600
    # PET = 2.388689/0.721600                         = 3.3103
    check(run(r_s=None, lai=2.0, r_l=100, co2=600, srs=0.0009), 3.3103)


def test_lai_eff_method_0():
    # LAI_eff = 0.5*3 = 1.5; r_s = 100/1.5 = 66.6667
    # den = 2.45378*(0.144740 + 0.067234*(1+66.6667/104)) = 0.625893
    # PET = 2.388689/0.625893                             = 3.8164
    check(run(r_s=None, lai=3.0, lai_eff=0), 3.8164)


def test_lai_eff_method_1():
    # LAI_eff = 3/(0.3*3+1.2) = 1.428571; r_s = 100/1.428571 = 70
    # same as the base case -> 3.7845
    check(run(r_s=None, lai=3.0, lai_eff=1), 3.7845)


def test_lai_eff_method_2_below_cap():
    # LAI = 3 is below 4: LAI_eff = 0.5*3 = 1.5 -> same as method 0 = 3.8164
    check(run(r_s=None, lai=3.0, lai_eff=2), 3.8164)


def test_ra_method_1_reference_grass():
    # d = 2/3*0.12 = 0.08; zom = 0.123*0.12 = 0.01476; zoh = 0.001476
    # ra = ln(1.92/0.01476)*ln(1.92/0.001476)/(0.41**2*2) = 103.83
    # num = 1.447400 + 97.8941/103.83                     = 2.390230
    # den = 2.45378*(0.144740 + 0.067234*(1+70/103.83))   = 0.631362
    # PET = 3.7858
    check(run(ra_method=1, croph=0.12), 3.7858)


def test_ra_method_1_taller_crop():
    # d = 0.333333; zom = 0.0615; zoh = 0.00615
    # ra = ln(1.666667/0.0615)*ln(1.666667/0.00615)/(0.41**2*2) = 54.98
    # num = 1.447400 + 97.8941/54.98                    = 3.227940
    # den = 2.45378*(0.144740 + 0.067234*(1+70/54.98))  = 0.730186
    # PET = 4.4207
    check(run(ra_method=1, croph=0.5), 4.4207)


def test_pressure_from_elevation():
    # P     = 101.3*((293-6.5)/293)**5.26 = 90.025
    # gamma = 0.067234*90.025/101.3       = 0.059751
    # K     = 104.3337*90.025/101.3       = 92.7208
    # num   = 1.447400 + 92.7208*0.938279/104           = 2.283908
    # den   = 2.45378*(0.144740 + 0.059751*(1+70/104))  = 0.600459
    # PET   = 3.8036
    check(run(pressure=None, elevation=1000.0), 3.8036)


def test_vapour_pressure_from_mean_rh():
    # ea  = 0.6*2.338279 = 1.402967
    # num = 1.447400 + 104.3337*0.935312/104 = 2.385711
    # PET = 2.385711/0.631181                = 3.7798
    check(run(ea=None, rh=series(60.0)), 3.7798)


def test_vapour_pressure_from_rhmax_rhmin():
    # e0(26) = 3.361439; e0(14) = 1.598605; es = 2.480022
    # ea  = (1.598605*0.80 + 3.361439*0.40)/2 = 1.311730
    # num = 1.447400 + 104.3337*(2.480022-1.311730)/104 = 2.619440
    # PET = 2.619440/0.631181                           = 4.1501
    result = run(
        ea=None,
        tmax=series(26.0),
        tmin=series(14.0),
        rhmax=series(80.0),
        rhmin=series(40.0),
    )
    check(result, 4.1501)


def test_net_radiation_from_solar_radiation():
    # Rns = (1-0.23)*15 = 11.55
    # Rnl = 4.903e-9*(298.16**4+288.16**4)/2 * (0.34-0.14*sqrt(1.4))
    #       * (1.35*15/20-0.35) = 36.2776*0.174350*0.6625 = 4.19031
    # Rn  = 11.55-4.19031 = 7.35969
    # es  = (e0(25)+e0(15))/2 = (3.167778+1.705346)/2 = 2.436562
    # num = 0.144740*7.35969 + 104.3337*1.036562/104 = 2.105129
    # PET = 2.105129/0.631181                        = 3.3352
    result = run(
        rn=None,
        rs=series(15.0),
        rso=series(20.0),
        tmax=series(25.0),
        tmin=series(15.0),
        albedo=0.23,
    )
    check(result, 3.3352)


def test_negative_values_clipped_by_default():
    # rh = 100 -> es-ea = 0; PET = 0.144740*(-10)/0.631181 = -2.2932 -> 0
    result = run(rn=series(-10.0), ea=None, rh=series(100.0))
    np.testing.assert_allclose(np.asarray(result, dtype=float), 0.0, atol=1e-10)


def test_negative_values_kept_without_clipping():
    # PET = 0.144740*(-10)/0.631181 = -2.2932
    result = run(rn=series(-10.0), ea=None, rh=series(100.0), clip_zero=False)
    check(result, -2.2932)


# LOOKS WRONG: the PET equation has no a_sh or a_s, I would expect them to appear (e.g. gamma scaled by a_sh/a_s, as in Schymanski and Or 2017), because both are documented parameters and that paper is cited.
# LOOKS WRONG: a_sh is described with "(2)" but defaults to 1, I would expect the description and default to agree or the meaning of "(2)" to be explained, because the two suggest different leaf geometries.
# LOOKS WRONG: kab is given in "[degrees]", I would expect a dimensionless coefficient, because it is derived from as1 and bs1, which are fractions used to estimate clear-sky radiation.
# NOT SETTLED: lai and r_s both omitted (their defaults), should LAI be derived from croph (e.g. 24*croph, giving r_s near 70 s/m for grass), or should the call be rejected?
# NOT SETTLED: lai_eff=2 with LAI above 4, does "(LAI>4=4)" cap LAI at 4 before halving (LAI_eff=2) or cap LAI_eff at 4?
