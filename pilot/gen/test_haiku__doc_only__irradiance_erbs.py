# generated: haiku / doc-only / irradiance.erbs
import math

import numpy as np
import pytest

from pvlib.irradiance import erbs


def _erbs_df(kt):
    """Erbs (1982) Eq. 1 diffuse fraction as a function of kt."""
    kt = float(kt)
    if kt <= 0.22:
        return 1.0 - 0.09 * kt
    if kt <= 0.80:
        return (0.9511 - 0.1604 * kt + 4.388 * kt**2
                - 16.638 * kt**3 + 12.336 * kt**4)
    return 0.165


def _call(ghi, zenith, doy=172, **kwargs):
    out = erbs(ghi, zenith, doy, **kwargs)
    return {k: float(np.asarray(out[k])) for k in ("dni", "dhi", "kt")}


def test_returns_dni_dhi_kt_keys():
    out = erbs(np.array([300.0, 500.0]), np.array([30.0, 30.0]), 172)
    for key in ("dni", "dhi", "kt"):
        assert key in out


def test_low_kt_branch_df_is_one_minus_009_kt():
    # ghi=10, zenith 0 -> kt = 10 / I0 with I0 in ~[1300, 1420] -> kt ~ 0.007
    # kt <= 0.22 so DF = 1 - 0.09*kt, DHI = DF*10 ~ 9.993
    res = _call(10.0, 0.0)
    assert 0.0 < res["kt"] <= 0.22
    assert 1300.0 < 10.0 / res["kt"] < 1420.0
    assert res["dhi"] == pytest.approx(10.0 * (1.0 - 0.09 * res["kt"]), rel=1e-9)


def test_mid_kt_branch_df_is_polynomial_in_kt():
    # ghi=500, zenith 0 -> kt = 500 / I0 ~ 0.35-0.38, inside (0.22, 0.80]
    # DF = 0.9511 - 0.1604*kt + 4.388*kt^2 - 16.638*kt^3 + 12.336*kt^4
    res = _call(500.0, 0.0)
    assert 0.22 < res["kt"] <= 0.80
    assert res["dhi"] == pytest.approx(500.0 * _erbs_df(res["kt"]), rel=1e-9)


def test_high_kt_branch_df_is_0165():
    # zenith 60 -> cos(Z) = 0.5
    # ghi=1000 -> kt = 1000 / (I0 * 0.5) in (1.41, 1.52) for I0 in [1322, 1414]
    # kt > 0.80 so DF = 0.165 -> DHI = 0.165 * 1000 = 165.0
    res = _call(1000.0, 60.0)
    assert res["kt"] > 0.80
    assert res["dhi"] == pytest.approx(165.0, rel=1e-9)


def test_high_kt_branch_dni_value():
    # DNI = (GHI - DHI) / cos(60 deg) = (1000 - 165) / 0.5 = 1670.0
    res = _call(1000.0, 60.0)
    assert res["dni"] == pytest.approx((1000.0 - 165.0) / 0.5, rel=1e-9)


def test_dni_equals_ghi_minus_dhi_over_cos_zenith():
    # zenith 60 -> cos = 0.5, so DNI * 0.5 must equal GHI - DHI
    res = _call(400.0, 60.0)
    assert res["dni"] * 0.5 == pytest.approx(400.0 - res["dhi"], rel=1e-9)


def test_zenith_zero_dni_equals_ghi_minus_dhi():
    # cos(0) = 1 -> DNI = GHI - DHI
    res = _call(500.0, 0.0)
    assert res["dni"] == pytest.approx(500.0 - res["dhi"], rel=1e-9)


def test_dni_zero_above_max_zenith():
    # zenith 88 > max_zenith 87 -> DNI set to 0; DHI still computed
    res = _call(300.0, 88.0)
    assert res["dni"] == 0.0
    assert res["dhi"] > 0.0


def test_dni_nonzero_below_max_zenith():
    # zenith 86 < 87 -> DNI = (GHI - DHI)/cos(86 deg)
    res = _call(300.0, 86.0)
    cos86 = math.cos(math.radians(86.0))  # ~0.069756
    assert res["dni"] > 0.0
    assert res["dni"] * cos86 == pytest.approx(300.0 - res["dhi"], rel=1e-9)


def test_min_cos_zenith_clips_kt():
    # zenith 88 -> cos = 0.0349 < 0.065, so kt uses cos = 0.065:
    # kt_88 = GHI / (I0 * 0.065) and kt_0 = GHI / I0
    # => kt_88 * 0.065 == kt_0
    kt0 = _call(300.0, 0.0)["kt"]
    kt88 = _call(300.0, 88.0, max_zenith=90)["kt"]
    assert kt88 * 0.065 == pytest.approx(kt0, rel=1e-9)


def test_min_cos_zenith_does_not_clip_when_cos_is_larger():
    # zenith 60 -> cos = 0.5 > min_cos_zenith = 0.0 -> kt_60 = GHI/(I0*0.5) = 2*kt_0
    kt0 = _call(300.0, 0.0, min_cos_zenith=0.0)["kt"]
    kt60 = _call(300.0, 60.0, min_cos_zenith=0.0)["kt"]
    assert kt60 == pytest.approx(2.0 * kt0, rel=1e-9)


def test_zero_ghi_gives_zero_outputs():
    # kt = 0 -> DF = 1 - 0 = 1 -> DHI = 0; DNI = (0 - 0)/cos = 0
    res = _call(0.0, 30.0)
    assert res["kt"] == pytest.approx(0.0, abs=1e-12)
    assert res["dhi"] == pytest.approx(0.0, abs=1e-12)
    assert res["dni"] == pytest.approx(0.0, abs=1e-12)


def test_extraterrestrial_depends_on_day_of_year():
    # I0 is larger near perihelion (doy ~3) than near aphelion (doy ~185).
    # Same GHI and zenith 0: kt = GHI / I0, so kt(doy 3) < kt(doy 185).
    kt_jan = _call(500.0, 0.0, doy=3)["kt"]
    kt_jul = _call(500.0, 0.0, doy=185)["kt"]
    assert kt_jan < kt_jul


def test_kt_implies_constant_extraterrestrial_irradiance_for_fixed_doy():
    # kt = GHI / (I0 * cos Z); for fixed doy and zenith, I0 = GHI / (kt * cos Z)
    # must be the same for every GHI value.
    zenith = 30.0
    cosz = math.cos(math.radians(zenith))
    i0_values = []
    for ghi in (100.0, 200.0, 400.0):
        kt = _call(ghi, zenith)["kt"]
        i0_values.append(ghi / (kt * cosz))
    for i0 in i0_values:
        assert 1300.0 < i0 < 1420.0
        assert i0 == pytest.approx(i0_values[0], rel=1e-9)


def test_dhi_matches_erbs_df_over_grid():
    ghi = np.linspace(5.0, 1100.0, 50)
    zenith = np.full_like(ghi, 30.0)
    out = erbs(ghi, zenith, 172)
    dhi = np.asarray(out["dhi"], dtype=float)
    kt = np.asarray(out["kt"], dtype=float)
    expected = np.array([g * _erbs_df(k) for g, k in zip(ghi, kt)])
    np.testing.assert_allclose(dhi, expected, rtol=1e-9)


def test_physical_bounds_over_ghi_range():
    ghi = np.linspace(0.0, 1000.0, 101)
    zenith = np.full_like(ghi, 30.0)
    out = erbs(ghi, zenith, 172)
    dhi = np.asarray(out["dhi"], dtype=float)
    dni = np.asarray(out["dni"], dtype=float)
    assert np.all(dhi >= 0.0)
    assert np.all(dhi <= ghi + 1e-9)
    assert np.all(dni >= 0.0)


def test_array_input_matches_scalar_calls():
    ghi = np.array([10.0, 300.0, 500.0, 1000.0])
    zenith = np.array([0.0, 30.0, 60.0, 86.0])
    out = erbs(ghi, zenith, 172)
    for i in range(len(ghi)):
        scalar = _call(float(ghi[i]), float(zenith[i]))
        assert float(np.asarray(out["dhi"])[i]) == pytest.approx(scalar["dhi"], rel=1e-9)
        assert float(np.asarray(out["dni"])[i]) == pytest.approx(scalar["dni"], rel=1e-9)
        assert float(np.asarray(out["kt"])[i]) == pytest.approx(scalar["kt"], rel=1e-9)
