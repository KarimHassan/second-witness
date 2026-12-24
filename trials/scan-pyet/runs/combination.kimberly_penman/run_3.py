import numpy as np
import pandas as pd
import pytest

from pyet.combination import kimberly_penman

# Shared inputs: T = 21.6 degC, P = 101.3 kPa, ea = 1.4 kPa, Rn = 12 MJ m-2 d-1
# es    = 0.6108*exp(17.27*21.6/(21.6+237.3)) = 2.580153 kPa
# Delta = 4098*2.580153/258.9**2 = 0.157744 kPa/degC
# gamma = 0.000665*101.3 = 0.067365 kPa/degC
# lambda = 2.45 MJ/kg (2.501-0.002361*21.6 = 2.450, so both conventions agree)
# lambda*(Delta+gamma) = 2.45*(0.157744+0.067365) = 0.551516
# gamma*(es-ea) = 0.067365*(2.580153-1.4) = 0.079500
TMEAN = 21.6
ES = 2.580153
RTOL = 2e-3


def run(dates, wind=2.0, rn=12.0, g=0, ea=1.4, **kwargs):
    index = pd.DatetimeIndex(dates)

    def series(value):
        return pd.Series(value, index=index, dtype=float)

    return kimberly_penman(
        series(TMEAN),
        series(wind),
        rn=series(rn),
        g=g,
        tmax=series(TMEAN),
        tmin=series(TMEAN),
        ea=series(ea),
        pressure=101.3,
        **kwargs,
    )


def test_value_on_day_173():
    result = run(["2021-06-22"])
    # J=173: w = 2*(0.4+0.14*1) + (0.605+0.345*exp(-(70/80)**2))
    #          = 1.080000 + 0.765440 = 1.845440
    # PET = (0.157744*12 + 0.079500*1.845440)/0.551516 = 3.698245
    assert result.iloc[0] == pytest.approx(3.698245, rel=RTOL)


def test_value_on_day_243():
    result = run(["2021-08-31"])
    # J=243: w = 2*(0.4+0.14*exp(-(70/58)**2)) + (0.605+0.345*1)
    #          = 0.865248 + 0.950000 = 1.815248
    # PET = (1.892928 + 0.079500*1.815248)/0.551516 = 3.693893
    assert result.iloc[0] == pytest.approx(3.693893, rel=RTOL)


def test_value_on_day_1():
    result = run(["2021-01-01"])
    # J=1: w = 2*0.400021 + 0.605037 = 1.405079
    # PET = (1.892928 + 0.079500*1.405079)/0.551516 = 3.634767
    assert result.iloc[0] == pytest.approx(3.634767, rel=RTOL)


def test_zero_wind_keeps_the_wind_independent_term():
    result = run(["2021-06-22"], wind=0.0)
    # w = 0*0.54 + 0.765440 = 0.765440
    # PET = (1.892928 + 0.079500*0.765440)/0.551516 = 3.542565
    assert result.iloc[0] == pytest.approx(3.542565, rel=RTOL)


def test_higher_wind_speed():
    result = run(["2021-06-22"], wind=5.0)
    # w = 5*0.54 + 0.765440 = 3.465440
    # PET = (1.892928 + 0.079500*3.465440)/0.551516 = 3.931766
    assert result.iloc[0] == pytest.approx(3.931766, rel=RTOL)


def test_soil_heat_flux_is_subtracted_from_net_radiation():
    index = pd.DatetimeIndex(["2021-06-22"])
    result = run(index, g=pd.Series(2.0, index=index))
    # PET = (0.157744*(12-2) + 0.146713)/0.551516 = 3.126207
    assert result.iloc[0] == pytest.approx(3.126207, rel=RTOL)


def test_saturated_air_leaves_only_radiation_term():
    result = run(["2021-06-22"], ea=ES)
    # es-ea = 0, so PET = 0.157744*12/0.551516 = 3.432227
    assert result.iloc[0] == pytest.approx(3.432227, rel=RTOL)


def test_negative_value_is_clipped_by_default():
    result = run(["2021-06-22"], rn=-5.0, ea=ES)
    # PET = 0.157744*(-5)/0.551516 = -1.430095, clipped to 0
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_negative_value_is_kept_without_clipping():
    result = run(["2021-06-22"], rn=-5.0, ea=ES, clip_zero=False)
    # PET = 0.157744*(-5)/0.551516 = -1.430095
    assert result.iloc[0] == pytest.approx(-1.430095, rel=RTOL)


def test_each_date_uses_its_own_day_of_year_and_index_is_kept():
    dates = pd.DatetimeIndex(["2021-01-01", "2021-06-22", "2021-08-31"])
    result = run(dates)
    # J = 1, 173, 243; arithmetic as in the single-day tests above
    expected = np.array([3.634767, 3.698245, 3.693893])
    assert isinstance(result, pd.Series)
    assert result.index.equals(dates)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=RTOL)


# LOOKS WRONG: w = u2*(0.4+...) + (0.605+...), expected w = (0.4+...) + u2*(0.605+...), because Wright's wind function is aw + bw*u2; the tests follow the documented form, so passing does not show agreement with Wright (1982).
# LOOKS WRONG: the aw amplitude is stated as 0.14, expected 1.4, because Wright's coefficient is aw = 0.4 + 1.4*exp(-((J-173)/58)^2).
# LOOKS WRONG: the aerodynamic term is gamma*(es-ea)*w, expected 6.43*gamma*(es-ea)*w, because Penman's equation in MJ m-2 d-1 and kPa needs the 6.43 factor with this wind function.
# LOOKS WRONG: the Notes say "Following oudin_which_2005", expected Wright (1982) as in the summary line, because Oudin et al. compare PET formulas for rainfall-runoff modelling and are not the source of this wind function.
# LOOKS WRONG: kab is described as a coefficient in [degrees], expected a dimensionless coefficient, because it is derived from as1 and bs1, which are radiation fractions.

# NOT SETTLED: with tmax and tmin supplied, is es taken at tmean or as the mean of the saturation vapour pressures at tmax and tmin?
# NOT SETTLED: is lambda fixed at 2.45 MJ kg-1 or calculated from tmean?
