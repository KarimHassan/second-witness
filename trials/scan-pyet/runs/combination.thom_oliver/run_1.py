import numpy as np
import pandas as pd
import pytest

from pyet.combination import thom_oliver

# Shared values at tmean = 20 degC, pressure = 101.3 kPa (FAO-56 definitions):
#   es     = 0.6108*exp(17.27*20/257.3)       = 2.338282 kPa
#   delta  = 4098*2.338282/257.3**2           = 0.144740 kPa/degC
#   gamma  = 0.000665*101.3                   = 0.0673645 kPa/degC
#   lambda = 2.501 - 0.002361*20              = 2.453780 MJ/kg
#   lambda*(delta+gamma) = 2.453780*0.2121045 = 0.520458  (r_s = 0)
# REL allows for the usual small differences in how gamma and lambda are computed.
REL = 5e-3
ES = 0.6108 * np.exp(17.27 * 20.0 / (20.0 + 237.3))


def series(*values):
    index = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def run(rn=10.0, wind=2.0, ea=ES - 1.0, **kwargs):
    options = dict(pressure=101.3, r_s=0, aw=2.6, bw=0.536)
    options.update(kwargs)
    return thom_oliver(
        series(20.0), series(wind), rn=series(rn), ea=series(ea), **options
    )


def test_radiation_term_only():
    result = run(ea=ES)
    # 0.144740*10/0.520458 = 2.781012
    assert result.iloc[0] == pytest.approx(2.781012, rel=REL)


def test_soil_heat_flux_is_subtracted():
    result = run(ea=ES, g=series(2.0))
    # 0.144740*(10-2)/0.520458 = 2.224809
    assert result.iloc[0] == pytest.approx(2.224809, rel=REL)


def test_aerodynamic_term_only():
    result = run(rn=0.0)
    # w = 2.6*(1+0.536*2) = 5.3872
    # 2.5*0.0673645*1.0*5.3872/0.520458 = 1.743205
    assert result.iloc[0] == pytest.approx(1.743205, rel=REL)


def test_aerodynamic_term_in_calm_air():
    result = run(rn=0.0, wind=0.0)
    # w = 2.6
    # 2.5*0.0673645*1.0*2.6/0.520458 = 0.841315
    assert result.iloc[0] == pytest.approx(0.841315, rel=REL)


def test_both_terms_are_added():
    result = run()
    # (0.144740*10 + 2.5*0.0673645*5.3872)/0.520458
    # = (1.447400 + 0.907265)/0.520458 = 4.524217
    assert result.iloc[0] == pytest.approx(4.524217, rel=REL)


def test_custom_wind_coefficients():
    result = run(rn=0.0, wind=4.0, aw=1.0, bw=0.5)
    # w = 1*(1+0.5*4) = 3
    # 2.5*0.0673645*3/0.520458 = 0.970749
    assert result.iloc[0] == pytest.approx(0.970749, rel=REL)


def test_surface_resistance_equal_to_aerodynamic_resistance():
    result = run(r_s=104, ra_method=1)
    # ra = 208/2 = 104, rs/ra = 1
    # den = 2.453780*(0.144740 + 0.0673645*2) = 0.685756
    # 2.354665/0.685756 = 3.433678
    assert result.iloc[0] == pytest.approx(3.433678, rel=REL)


def test_surface_resistance_70():
    result = run(r_s=70, ra_method=1)
    # rs/ra = 70/104 = 0.673077
    # den = 2.453780*(0.144740 + 0.0673645*1.673077) = 0.631716
    # 2.354665/0.631716 = 3.727409
    assert result.iloc[0] == pytest.approx(3.727409, rel=REL)


def test_mean_relative_humidity_gives_vapour_pressure_deficit():
    result = thom_oliver(
        series(20.0), series(2.0), rn=series(0.0), rh=series(50.0),
        pressure=101.3, r_s=0, aw=2.6, bw=0.536,
    )
    # es - ea = 2.338282*(1-0.50) = 1.169141
    # 1.743205 (value per 1 kPa deficit) * 1.169141 = 2.038053
    assert result.iloc[0] == pytest.approx(2.038053, rel=REL)


def test_pressure_is_derived_from_elevation():
    result = run(rn=0.0, pressure=None, elevation=1000)
    # P = 101.3*((293-6.5)/293)**5.26 = 90.0247 kPa
    # gamma = 0.000665*90.0247 = 0.059866
    # den = 2.453780*(0.144740 + 0.059866) = 0.502058
    # 2.5*0.059866*5.3872/0.502058 = 1.605946
    assert result.iloc[0] == pytest.approx(1.605946, rel=REL)


def test_negative_values_are_clipped_to_zero():
    result = run(rn=-5.0, ea=ES)
    # 0.144740*(-5)/0.520458 = -1.390506, clipped to 0
    assert result.iloc[0] == 0


def test_negative_values_are_kept_without_clipping():
    result = run(rn=-5.0, ea=ES, clip_zero=False)
    # 0.144740*(-5)/0.520458 = -1.390506
    assert result.iloc[0] == pytest.approx(-1.390506, rel=REL)


def test_daily_series_is_evaluated_elementwise_and_keeps_index():
    tmean = series(20.0, 20.0, 20.0)
    result = thom_oliver(
        tmean, series(2.0, 2.0, 2.0), rn=series(10.0, 0.0, 5.0),
        ea=series(ES, ES - 1.0, ES), pressure=101.3, r_s=0, aw=2.6, bw=0.536,
    )
    # day 1: 0.144740*10/0.520458 = 2.781012
    # day 2: 2.5*0.0673645*5.3872/0.520458 = 1.743205
    # day 3: 0.144740*5/0.520458 = 1.390506
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    np.testing.assert_allclose(
        result.to_numpy(), [2.781012, 1.743205, 1.390506], rtol=REL
    )


# LOOKS WRONG: the equation divides 2.5*gamma*(es-ea)*w by lambda, but I would expect only the radiation term to be divided by lambda, because w = 2.6*(1+0.536*u2) with a deficit in kPa is a Penman wind function already in mm/d (the aerodynamic tests here follow the equation as written, so passing them does not show that it is physically right).
# LOOKS WRONG: the Notes give w = 2.6(1+0.53u2), but the signature default is bw=0.536; one of the two should be corrected so the documented and default results agree.
# LOOKS WRONG: ra_method defaults to 0, but only methods 1 and 2 are documented, so the default aerodynamic resistance is undefined in the documentation.

# NOT SETTLED: which r_a applies with the default ra_method=0 when r_s is above zero; should it be 208/u2, the FAO-1990 equation 36 value, or something else?
# NOT SETTLED: which surface resistance applies when both r_s and lai are omitted; should it come from r_l and croph (and by which LAI relation), or be a fixed value?
