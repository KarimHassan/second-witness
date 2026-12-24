import numpy as np
import pandas as pd
import pytest

from pyet.combination import kimberly_penman

# Shared values at tmean = 20 degC (FAO-56 definitions):
#   e0(20)  = 0.6108*exp(17.27*20/257.3) = 2.338282 kPa
#   delta   = 4098*2.338282/257.3**2     = 0.144740 kPa/degC
#   gamma   = 0.000665*101.3             = 0.067365 kPa/degC
#   lambda  = 2.45 MJ/kg
#   denom   = 2.45*(0.144740+0.067365)   = 0.519657
# rel=5e-3 allows for a temperature-dependent lambda and gamma.
REL = 5e-3


def series(value, date="2019-06-22"):
    return pd.Series([value], index=pd.date_range(date, periods=1, freq="D"))


def run(date="2019-06-22", tmean=20.0, wind=2.0, rn=15.0, **kwargs):
    params = {"pressure": 101.3, "ea": series(1.4, date)}
    params.update(kwargs)
    return kimberly_penman(
        series(tmean, date), series(wind, date), rn=series(rn, date), **params
    )


def value(result):
    return float(np.asarray(result)[0])


def test_full_equation_day_173():
    # J=173: w = 2*(0.4+0.14*1) + (0.605+0.345*exp(-(70/80)**2))
    #          = 1.08 + 0.765440 = 1.845440
    # (0.144740*15 + 0.067365*(2.338282-1.4)*1.845440)/0.519657
    # = (2.171100+0.116645)/0.519657 = 4.40241
    assert value(run()) == pytest.approx(4.40241, rel=REL)


@pytest.mark.parametrize(
    "date, expected",
    [
        # J=173: w=1.845440; 0.063207*1.845440/0.519657 = 0.224465
        ("2019-06-22", 0.224465),
        # J=243: w = 2*(0.4+0.14*exp(-(70/58)**2)) + 0.95
        #          = 0.865248+0.95 = 1.815248; 0.063207*w/0.519657 = 0.220794
        ("2019-08-31", 0.220794),
        # J=15: w = 2*(0.4+0.14*0.000599) + (0.605+0.345*0.000297)
        #         = 0.800168+0.605102 = 1.405270; 0.063207*w/0.519657 = 0.170926
        ("2019-01-15", 0.170926),
    ],
)
def test_seasonal_wind_function(date, expected):
    # rn=0 isolates the aerodynamic term
    assert value(run(date=date, rn=0.0)) == pytest.approx(expected, rel=REL)


def test_stronger_wind():
    # w = 5*0.54+0.765440 = 3.465440; 0.063207*3.465440/0.519657 = 0.421509
    assert value(run(wind=5.0, rn=0.0)) == pytest.approx(0.421509, rel=REL)


def test_soil_heat_flux_is_subtracted():
    # (0.144740*(15-5) + 0.116645)/0.519657 = 3.00976
    assert value(run(g=5.0)) == pytest.approx(3.00976, rel=REL)


def test_es_is_mean_of_tmax_and_tmin_saturation_pressures():
    # es = (e0(26)+e0(14))/2 = (3.361439+1.598605)/2 = 2.480022
    # 0.067365*(2.480022-1.4)*1.845440/0.519657 = 0.258376
    result = run(rn=0.0, tmax=series(26.0), tmin=series(14.0))
    assert value(result) == pytest.approx(0.258376, rel=REL)


def test_ea_from_rhmax_and_rhmin():
    # ea = (1.598605*0.80 + 3.361439*0.40)/2 = 1.311730
    # 0.067365*(2.480022-1.311730)*1.845440/0.519657 = 0.279492
    result = run(
        rn=0.0,
        ea=None,
        tmax=series(26.0),
        tmin=series(14.0),
        rhmax=series(80.0),
        rhmin=series(40.0),
    )
    assert value(result) == pytest.approx(0.279492, rel=REL)


def test_ea_from_mean_relative_humidity():
    # ea = 0.60*2.338282 = 1.402969
    # 0.067365*(2.338282-1.402969)*1.845440/0.519657 = 0.223756
    result = run(rn=0.0, ea=None, rh=series(60.0))
    assert value(result) == pytest.approx(0.223756, rel=REL)


def test_pressure_from_elevation():
    # P = 101.3*((293-6.5)/293)**5.26 = 90.0247; gamma = 0.000665*P = 0.059866
    # 0.059866*0.938282*1.845440/(2.45*(0.144740+0.059866)) = 0.206789
    result = run(rn=0.0, pressure=None, elevation=1000.0)
    assert value(result) == pytest.approx(0.206789, rel=REL)


def test_negative_values_clipped_by_default():
    # (0.144740*(-5) + 0.116645)/0.519657 = -1.16818, clipped to 0
    assert value(run(rn=-5.0)) == 0.0


def test_negative_values_kept_without_clipping():
    # (0.144740*(-5) + 0.116645)/0.519657 = -1.16818
    result = run(rn=-5.0, clip_zero=False)
    assert value(result) == pytest.approx(-1.16818, rel=REL)


def test_returns_series_with_input_index():
    result = run()
    assert isinstance(result, pd.Series)
    assert result.index.equals(series(0.0).index)


# LOOKS WRONG: w = u2*(0.4+0.14*exp(..173..)) + (0.605+0.345*exp(..243..)); I expect w = (0.4+..173..) + (0.605+..243..)*u2, because in Wright's wind function the second coefficient multiplies wind speed.
# LOOKS WRONG: the first seasonal amplitude is 0.14; I expect 1.4, as in Wright (1982) as tabulated by Jensen et al. (1990).
# LOOKS WRONG: the aerodynamic term is gamma*(es-ea)*w; I expect gamma*6.43*(es-ea)*w with energy in MJ m-2 d-1 and vapour pressure in kPa, otherwise that term is too small by that factor.
# LOOKS WRONG: the Notes say "Following oudin_which_2005" while the summary cites Wright (1982); I expect Wright as the equation's source, because Oudin et al. (2005) is a study of PET inputs for rainfall-runoff models, not the origin of the Kimberly-Penman equation.

# NOT SETTLED: the seasonal terms peak at fixed northern-hemisphere days (173, 243); should J be shifted for southern-hemisphere sites (lat < 0), or used as is?
