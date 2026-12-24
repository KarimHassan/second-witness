import numpy as np
import pandas as pd
import pytest

from pyet.combination import pm

# Constants and definitions from FAO-56 (Allen et al., 1998), tmean = 20 °C:
#   e0(T) = 0.6108*exp(17.27*T/(T+237.3))
#   e0(20) = 2.33828 kPa, e0(15) = 1.70535 kPa, e0(25) = 3.16778 kPa
#   delta = 4098*2.33828/(20+237.3)**2 = 0.144740 kPa/°C
#   gamma = 0.000665*101.3 = 0.067365 kPa/°C
#   rho_a = 101.3/(1.01*(20+273)*0.287) = 1.19272 kg/m3
#   cp = 1.013e-3 MJ/kg/°C, K = 86400 s/d, lambda = 2.45 MJ/kg
#   rho_a*cp*K = 104.390
# rtol=0.01 allows for the usual small variants of lambda, rho_a and 273.15/273.16.
RTOL = 0.01
INDEX = pd.date_range("2020-06-01", periods=3, freq="D")


def series(value):
    return pd.Series(value, index=INDEX, dtype=float)


def run(**changes):
    kwargs = dict(
        tmean=series(20.0),
        wind=series(2.0),
        rn=series(15.0),
        rh=series(50.0),
        pressure=101.3,
        r_s=70.0,
    )
    kwargs.update(changes)
    tmean = kwargs.pop("tmean")
    wind = kwargs.pop("wind")
    return pm(tmean, wind, **kwargs)


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), np.full(3, expected), rtol=RTOL
    )


def test_base_case_with_surface_resistance():
    # ea = 0.5*2.33828 = 1.16914; vpd = 1.16914; ra = 208/2 = 104
    # aero = 104.390*1.16914/104 = 1.17352
    # num = 0.144740*15 + 1.17352 = 3.34462
    # den = 0.144740 + 0.067365*(1+70/104) = 0.257446
    # PET = 3.34462/0.257446/2.45 = 5.303
    check(run(), 5.303)


def test_returns_series_with_input_index():
    result = run()
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, INDEX)


def test_soil_heat_flux_is_subtracted_from_net_radiation():
    # num = 0.144740*(15-2) + 1.17352 = 3.05514
    # PET = 3.05514/0.257446/2.45 = 4.844
    check(run(g=series(2.0)), 4.844)


def test_higher_surface_resistance():
    # den = 0.144740 + 0.067365*(1+140/104) = 0.302788
    # PET = 3.34462/0.302788/2.45 = 4.509
    check(run(r_s=140.0), 4.509)


def test_wind_changes_aerodynamic_resistance():
    # ra = 208/4 = 52; aero = 104.390*1.16914/52 = 2.34703
    # num = 2.17110 + 2.34703 = 4.51813
    # den = 0.144740 + 0.067365*(1+70/52) = 0.302788
    # PET = 4.51813/0.302788/2.45 = 6.090
    check(run(wind=series(4.0)), 6.090)


def test_actual_vapour_pressure_given_directly():
    # es = 2.33828; ea = 1.16914; same as base case: PET = 5.303
    check(run(rh=None, ea=series(1.16914)), 5.303)


def test_vapour_pressure_from_temperature_and_humidity_extremes():
    # es = (3.16778+1.70535)/2 = 2.43656
    # ea = (1.70535*0.8 + 3.16778*0.4)/2 = 1.31570; vpd = 1.12087
    # aero = 104.390*1.12087/104 = 1.12506; num = 2.17110+1.12506 = 3.29616
    # PET = 3.29616/0.257446/2.45 = 5.226
    result = run(
        rh=None,
        tmax=series(25.0),
        tmin=series(15.0),
        rhmax=series(80.0),
        rhmin=series(40.0),
    )
    check(result, 5.226)


def test_net_radiation_from_solar_radiation():
    # Rns = (1-0.23)*20 = 15.4
    # sigma*T^4 mean = 4.903e-9*(298.16^4+288.16^4)/2 = 36.278
    # Rnl = 36.278*(0.34-0.14*sqrt(1.2))*(1.35*20/25-0.35)
    #     = 36.278*0.186638*0.73 = 4.9427; Rn = 10.457
    # es = 2.43656; vpd = 1.23656; aero = 104.390*1.23656/104 = 1.24120
    # num = 0.144740*10.457 + 1.24120 = 2.75475
    # PET = 2.75475/0.257446/2.45 = 4.367
    result = run(
        rn=None,
        rh=None,
        rs=series(20.0),
        rso=series(25.0),
        ea=series(1.2),
        tmax=series(25.0),
        tmin=series(15.0),
    )
    check(result, 4.367)


def test_lai_eff_method_0():
    # LAI_eff = 0.5*3 = 1.5; rs = 100/1.5 = 66.667
    # den = 0.144740 + 0.067365*(1+66.667/104) = 0.255287
    # PET = 3.34462/0.255287/2.45 = 5.348
    check(run(r_s=None, lai=3.0, r_l=100, lai_eff=0), 5.348)


def test_lai_eff_method_1():
    # LAI_eff = 3/(0.3*3+1.2) = 1.42857; rs = 100/1.42857 = 70
    # PET = 5.303 (as base case)
    check(run(r_s=None, lai=3.0, r_l=100, lai_eff=1), 5.303)


def test_lai_eff_method_2_below_cap():
    # LAI = 3 is below 4: LAI_eff = 1.5; rs = 66.667; PET = 5.348
    check(run(r_s=None, lai=3.0, r_l=100, lai_eff=2), 5.348)


def test_co2_increases_surface_resistance():
    # f = 1+0.0009*(600-300) = 1.27; rs = 1.27*100/1.5 = 84.667
    # den = 0.144740 + 0.067365*(1+84.667/104) = 0.266946
    # PET = 3.34462/0.266946/2.45 = 5.114
    result = run(r_s=None, lai=3.0, r_l=100, co2=600, srs=0.0009)
    check(result, 5.114)


def test_aerodynamic_resistance_method_1():
    # h = 0.5, zw = zh = 2, d = 2h/3 = 0.33333, zom = 0.123h = 0.0615,
    # zoh = 0.1*zom = 0.00615 (FAO-56 eq. 4)
    # ra = ln(1.66667/0.0615)*ln(1.66667/0.00615)/(0.41^2*2) = 109.96
    # aero = 104.390*1.16914/109.96 = 1.10992; num = 3.28102
    # den = 0.144740 + 0.067365*(1+70/109.96) = 0.254989
    # PET = 3.28102/0.254989/2.45 = 5.252
    check(run(ra_method=1, croph=0.5), 5.252)


def test_pressure_from_elevation():
    # P = 101.3*((293-0.0065*1000)/293)^5.26 = 90.02 kPa
    # gamma = 0.000665*90.02 = 0.059863; rho_a*cp*K = 104.390*90.02/101.3 = 92.766
    # aero = 92.766*1.16914/104 = 1.04283; num = 3.21393
    # den = 0.144740 + 0.059863*(1+70/104) = 0.244895
    # PET = 3.21393/0.244895/2.45 = 5.357
    check(run(pressure=None, elevation=1000.0), 5.357)


def test_negative_values_are_clipped_by_default():
    # vpd = 0; PET = 0.144740*(-5)/0.257446/2.45 = -1.147, clipped to 0
    result = run(rn=series(-5.0), rh=series(100.0))
    np.testing.assert_allclose(np.asarray(result), np.zeros(3), atol=1e-12)


def test_negative_values_kept_without_clipping():
    # PET = 0.144740*(-5)/0.257446/2.45 = -1.147
    result = run(rn=series(-5.0), rh=series(100.0), clip_zero=False)
    check(result, -1.147)


# LOOKS WRONG: the documented PET equation has no a_s or a_sh, I would expect gamma to be scaled by a_sh/a_s as in Schymanski and Or (2017), because both are accepted as parameters and that source is cited.
# LOOKS WRONG: a_sh is described with "(2)" but defaults to 1, I would expect the description and default to agree or the meaning of 2 to be explained, because it is unclear which value is intended.
# LOOKS WRONG: kab is given in [degrees], I would expect a dimensionless coefficient, because it is derived from as1 and bs1 to estimate clear-sky radiation.
# LOOKS WRONG: tmean is typed as float or xarray.DataArray only, I would expect pandas.Series to be listed too, because the other daily inputs and the return value allow it.
# NOT SETTLED: "(LAI>4=4)" for lai_eff=2 can mean LAI is capped at 4 (LAI_eff=2) or LAI_eff is 4 when LAI>4; which is intended?
# NOT SETTLED: the documentation does not say how LAI is obtained when both lai and r_s are omitted; is it derived from croph (for example FAO-56 LAI = 24*h), and by which formula?
