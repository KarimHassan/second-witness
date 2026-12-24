import numpy as np
import pandas as pd
import pytest

from pyet.combination import pm_asce

# Expected values use the ASCE-EWRI (2005) daily standardized equation:
# ET = [0.408*D*(Rn-G) + g*Cn/(T+273)*u2*(es-ea)] / [D + g*(1+Cd*u2)]
# e0(T) = 0.6108*exp(17.27*T/(T+237.3)), D = 4098*e0(T)/(T+237.3)^2
# g = 0.000665*P; grass: Cn=900, Cd=0.34; alfalfa: Cn=1600, Cd=0.38
# REL allows for rounding of constants (e.g. 0.408 versus 1/lambda(T)).
REL = 5e-3


def series(value, date="2015-07-06"):
    return pd.Series([value], index=pd.date_range(date, periods=1, freq="D"))


def base(**kwargs):
    args = dict(rn=series(10.0), pressure=101.3, ea=series(1.4))
    args.update(kwargs)
    return pm_asce(series(20.0), series(2.0), **args)


def test_grass_reference():
    # e0(20)=2.338283, D=0.144740, g=0.0673645, es-ea=0.938283
    # num=0.408*0.144740*10 + 0.0673645*900/293*2*0.938283=0.590539+0.388302
    # den=0.144740+0.0673645*1.68=0.257912; ET=3.795253
    result = base()
    assert result.iloc[0] == pytest.approx(3.795253, rel=REL)


def test_alfalfa_reference():
    # num=0.590539+0.0673645*1600/293*2*0.938283=1.280854
    # den=0.144740+0.0673645*1.76=0.263302; ET=4.864580
    result = base(etype="rs")
    assert result.iloc[0] == pytest.approx(4.864580, rel=REL)


def test_soil_heat_flux_is_subtracted():
    # num=0.408*0.144740*(10-2)+0.388302=0.860733; /0.257912=3.337312
    result = base(g=2.0)
    assert result.iloc[0] == pytest.approx(3.337312, rel=REL)


def test_mean_relative_humidity_with_mean_temperature_only():
    # ea=0.60*2.338283=1.402970, es-ea=0.935313
    # num=0.590539+0.387073=0.977612; /0.257912=3.790487
    result = base(ea=None, rh=series(60.0))
    assert result.iloc[0] == pytest.approx(3.790487, rel=REL)


def test_pressure_from_elevation():
    # P=101.3*((293-6.5)/293)^5.26=90.0247, g=0.0598664
    # num=0.590539+0.345082=0.935621
    # den=0.144740+0.0598664*1.68=0.245316; ET=3.813943
    result = base(pressure=None, elevation=1000)
    assert result.iloc[0] == pytest.approx(3.813943, rel=REL)


def test_negative_value_is_clipped_by_default():
    # es-ea=0, so ET=0.408*0.144740*(-5)/0.257912=-1.144848, clipped to 0
    result = base(rn=series(-5.0), ea=series(2.338283))
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-8)


def test_negative_value_kept_without_clipping():
    # 0.408*0.144740*(-5)/0.257912=-1.144848
    result = base(rn=series(-5.0), ea=series(2.338283), clip_zero=False)
    assert result.iloc[0] == pytest.approx(-1.144848, rel=REL)


def test_fao56_example_18_with_net_radiation():
    # es=(2.564421+1.430552)/2=1.997487
    # ea=(1.430552*0.84+2.564421*0.63)/2=1.408625
    # D=0.1221, P=100.1, g=0.0666, Rn=13.28, u2=2.078
    # num=0.408*0.1221*13.28+0.0666*900/289.9*2.078*0.5889=0.6616+0.2531
    # den=0.1221+0.0666*(1+0.34*2.078)=0.2358; ET=3.88
    result = pm_asce(
        series(16.9), series(2.078), rn=series(13.28), tmax=series(21.5),
        tmin=series(12.3), rhmax=series(84.0), rhmin=series(63.0),
        elevation=100,
    )
    assert result.iloc[0] == pytest.approx(3.88, abs=0.02)


def test_fao56_example_18_from_solar_radiation():
    # 6 July, 50.8 deg N: Ra=41.09, Rso=(0.75+2e-5*100)*41.09=30.90
    # Rns=0.77*22.07=16.99
    # Rnl=4.901e-9*(294.66^4+285.46^4)/2*(0.34-0.14*sqrt(1.4086))
    #     *(1.35*22.07/30.90-0.35)=3.71
    # Rn=16.99-3.71=13.28, giving ET=3.88 as above
    result = pm_asce(
        series(16.9), series(2.078), rs=series(22.07), tmax=series(21.5),
        tmin=series(12.3), rhmax=series(84.0), rhmin=series(63.0),
        elevation=100, lat=np.deg2rad(50.8),
    )
    assert result.iloc[0] == pytest.approx(3.88, abs=0.03)


def test_series_values_and_index_are_preserved():
    # day 1 has G=0: ET=3.795253; day 2 has Rn=8: num=0.472431+0.388302,
    # ET=0.860733/0.257912=3.337312
    index = pd.date_range("2020-06-01", periods=2, freq="D")
    result = pm_asce(
        pd.Series([20.0, 20.0], index=index),
        pd.Series([2.0, 2.0], index=index),
        rn=pd.Series([10.0, 8.0], index=index),
        ea=pd.Series([1.4, 1.4], index=index),
        pressure=101.3,
    )
    assert result.index.equals(index)
    np.testing.assert_allclose(result.values, [3.795253, 3.337312], rtol=REL)


# LOOKS WRONG: the Notes give the resistance form of Penman-Monteith (r_a, r_s, K_min, lambda), I would expect the ASCE standardized equation with 0.408, Cn, Cd and u2, because the parameters cn and cd do not appear in the stated equation.
# LOOKS WRONG: defaults are cn=900 and cd=0.34 even with etype="rs", I would expect 1600 and 0.38 for daily alfalfa reference, so the function must override the defaults or "rs" gives a result that mixes the two surfaces.
# LOOKS WRONG: the summary says "potential evapotranspiration" according to Monteith (1965), I would expect "reference evapotranspiration" according to ASCE-EWRI (2005), because the standardized method applies to defined grass or alfalfa surfaces.
# LOOKS WRONG: the example is pm_asce(tmean, wind, rn=rn, rh=rh), I would expect pressure or elevation to be passed as well, because the psychrometric constant cannot be computed without one of them.
# LOOKS WRONG: kab is given in "degrees", I would expect a dimensionless coefficient, because a clear-sky radiation coefficient derived from as1 and bs1 is a fraction of extraterrestrial radiation.
# NOT SETTLED: wind has no stated measurement height; must the caller supply wind speed at 2 m, as the ASCE equation requires?
# NOT SETTLED: with rh and also tmax and tmin, is ea equal to rh/100*e0(tmean) (ASCE) or rh/100*(e0(tmax)+e0(tmin))/2 (FAO-56 equation 19)?
