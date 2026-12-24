import numpy as np
import pandas as pd
import pytest

from pyet.combination import thom_oliver

# Shared quantities at tmean = 20 degC, P = 101.3 kPa (FAO-56 definitions)
# es = 0.6108*exp(17.27*20/257.3) = 2.338282 kPa
# Delta = 4098*2.338282/257.3**2 = 0.144740 kPa/degC
# gamma = 0.000665*101.3 = 0.067365 kPa/degC
# lambda = 2.45 MJ/kg (rel=5e-3 allows for a temperature-dependent lambda)
REL = 5e-3


def series(value):
    return pd.Series(
        [value] * 3,
        index=pd.date_range("2020-06-01", periods=3, freq="D"),
        dtype=float,
    )


def run(**kwargs):
    args = dict(
        tmean=series(20),
        wind=series(2),
        rn=series(15),
        ea=series(1.4),
        pressure=101.3,
        r_s=70,
        ra_method=1,
        aw=2.6,
        bw=0.536,
    )
    args.update(kwargs)
    return thom_oliver(**args)


def check(result, expected):
    np.testing.assert_allclose(np.asarray(result), expected, rtol=REL)


def test_base_case():
    # ra = 208/2 = 104; w = 2.6*(1+0.536*2) = 5.3872
    # num = 0.144740*15 + 2.5*0.067365*(2.338282-1.4)*5.3872 = 3.022370
    # den = 2.45*(0.144740 + 0.067365*(1+70/104)) = 0.630743
    check(run(), 4.7918)


def test_returns_series_with_input_index():
    result = run()
    assert isinstance(result, pd.Series)
    assert result.index.equals(series(0).index)


def test_soil_heat_flux_is_subtracted():
    # num = 0.144740*(15-3) + 0.851270 = 2.588150; /0.630743
    check(run(g=series(3)), 4.1033)


def test_wind_affects_wind_function_and_aerodynamic_resistance():
    # ra = 208/4 = 52; w = 2.6*(1+0.536*4) = 8.1744
    # num = 2.171100 + 0.158017*8.1744 = 3.462794
    # den = 2.45*(0.144740 + 0.067365*(1+70/52)) = 0.741828
    check(run(wind=series(4)), 4.6679)


def test_zero_surface_resistance():
    # den = 2.45*(0.144740+0.067365) = 0.519657; 3.022370/0.519657
    check(run(r_s=0), 5.8161)


def test_custom_wind_coefficients():
    # w = 1*(1+0) = 1; num = 2.171100 + 0.158017 = 2.329117; /0.630743
    check(run(aw=1.0, bw=0.0), 3.6927)


def test_default_wind_coefficients_match_signature():
    result = thom_oliver(
        series(20), series(2), rn=series(15), ea=series(1.4),
        pressure=101.3, r_s=70, ra_method=1,
    )
    # aw=2.6, bw=0.536 as in the base case
    check(result, 4.7918)


def test_surface_resistance_from_lai_method_0():
    # LAI_eff = 0.5*3 = 1.5; r_s = 100/1.5 = 66.6667
    # den = 2.45*(0.144740 + 0.067365*(1+66.6667/104)) = 0.625453
    # 3.022370/0.625453
    check(run(r_s=None, lai=3, r_l=100, lai_eff=0), 4.8323)


def test_surface_resistance_from_lai_method_1():
    # LAI_eff = 3/(0.3*3+1.2) = 1.428571; r_s = 100/1.428571 = 70
    check(run(r_s=None, lai=3, r_l=100, lai_eff=1), 4.7918)


def test_surface_resistance_from_lai_method_2_below_cap():
    # LAI_eff = 0.5*3 = 1.5; same as method 0: 4.8323
    check(run(r_s=None, lai=3, r_l=100, lai_eff=2), 4.8323)


def test_vapour_pressure_from_mean_relative_humidity():
    # ea = 0.60*2.338282 = 1.402969
    # num = 2.171100 + 0.16841125*0.935313*5.3872 = 3.019677; /0.630743
    check(run(ea=None, rh=series(60)), 4.7875)


def test_vapour_pressure_from_rhmax_rhmin():
    # e0(26) = 3.361439; e0(14) = 1.598606; es = 2.480023
    # ea = (1.598606*0.80 + 3.361439*0.50)/2 = 1.479802
    # num = 2.171100 + 0.16841125*(2.480023-1.479802)*5.3872 = 3.078565
    # /0.630743
    result = run(
        ea=None, tmax=series(26), tmin=series(14),
        rhmax=series(80), rhmin=series(50),
    )
    check(result, 4.8809)


def test_net_radiation_from_solar_radiation():
    # Rns = (1-0.23)*20 = 15.4
    # Rnl = 4.903e-9*(299.16**4+287.16**4)/2
    #       *(0.34-0.14*sqrt(1.4))*(1.35*20/25-0.35) = 4.620785
    # Rn = 10.779215; es = (3.361439+1.598606)/2 = 2.480023
    # num = 0.144740*10.779215 + 0.16841125*1.080023*5.3872 = 2.540050
    # /0.630743
    result = run(
        rn=None, rs=series(20), rso=series(25),
        tmax=series(26), tmin=series(14),
    )
    check(result, 4.0271)


def test_pressure_from_elevation():
    # P = 101.3*((293-0.0065*1000)/293)**5.26 = 90.0247; gamma = 0.059866
    # num = 2.171100 + 2.5*0.059866*0.938282*5.3872 = 2.927619
    # den = 2.45*(0.144740 + 0.059866*1.673077) = 0.600007
    check(run(pressure=None, elevation=1000), 4.8793)


def test_negative_values_clipped_by_default():
    # num = 0.144740*(-10) + 0.851270 = -0.596130 < 0, so 0
    np.testing.assert_allclose(np.asarray(run(rn=series(-10))), 0.0)


def test_negative_values_kept_without_clipping():
    # -0.596130/0.630743 = -0.9451
    check(run(rn=series(-10), clip_zero=False), -0.9451)


# LOOKS WRONG: the Notes give w=2.6(1+0.53u_2) but the signature default is bw=0.536; I would expect one value in both places, since the two give different results.
# LOOKS WRONG: the default is ra_method=0 but only methods 1 and 2 are described; the default aerodynamic resistance should be documented, since it determines the result of an ordinary call.
# LOOKS WRONG: kab is given in [degrees]; I would expect it to be dimensionless, since it is a coefficient derived from as1 and bs1 for scaling radiation.

# NOT SETTLED: lai_eff=2 says "(LAI>4=4)"; for LAI above 4, is LAI capped at 4 before halving (LAI_eff=2), or is LAI_eff itself set to 4?
# NOT SETTLED: srs and co2 are described as adjusting r_l; should the CO2 correction also apply when r_s is supplied directly?
