import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

A = 2.54e-3  # WR-10 width, 100 mil
B = 1.27e-3  # a/2
C = 299792458.0  # m/s
MU0 = 4e-7 * np.pi  # H/m
ETA = MU0 * C  # about 376.73 ohm, empty guide
RHO_CU = 1 / 58e6  # documented default, ohm*m
NPOINTS = 11


def freq():
    return Frequency(75, 110, NPOINTS, unit="GHz")


def guide(**kw):
    kw.setdefault("a", A)
    kw.setdefault("b", B)
    return RectangularWaveguide(freq(), **kw)


def te10_alpha_parts(rho_a, rho_b):
    """TE10 power-loss attenuation in Np/m, split by wall pair."""
    f = freq().f
    r = C / (2 * A) / f  # fc/f, with fc = c/(2a), about 59.01 GHz
    s = np.sqrt(1 - r**2)
    rs_a = np.sqrt(np.pi * f * MU0 * rho_a)  # surface resistance, walls of width a
    rs_b = np.sqrt(np.pi * f * MU0 * rho_b)  # surface resistance, walls of width b
    part_a = rs_a / (B * ETA * s)  # the two walls of width a
    part_b = rs_b * 2 * r**2 / (A * ETA * s)  # the two walls of width b
    return part_a + part_b


def test_default_rho_is_annealed_copper():
    # 1/58e6 = 1.7241e-8 ohm*m
    np.testing.assert_allclose(guide().rho, RHO_CU, rtol=1e-12)


@pytest.mark.parametrize("value", [2.8e-8, 1e-7, 1.0e-6])
def test_constructor_float_is_returned(value):
    np.testing.assert_allclose(guide(rho=value).rho, value, rtol=1e-12)


def test_setter_float_is_returned():
    wg = guide()
    wg.rho = 2.8e-8
    np.testing.assert_allclose(wg.rho, 2.8e-8, rtol=1e-12)


def test_setter_array_is_returned():
    values = np.linspace(2e-8, 5e-8, NPOINTS)
    wg = guide()
    wg.rho = values
    np.testing.assert_allclose(wg.rho, values, rtol=1e-12)


@pytest.mark.parametrize("name", ["al", "aluminum"])
def test_string_gives_numeric_aluminium_resistivity(name):
    wg = guide()
    wg.rho = name
    value = np.asarray(wg.rho, dtype=float)
    # handbook aluminium is about 2.65e-8 to 2.82e-8 ohm*m
    assert np.all(value > 2.5e-8)
    assert np.all(value < 3.0e-8)


def test_string_aliases_agree():
    wg1 = guide()
    wg2 = guide()
    wg1.rho = "al"
    wg2.rho = "aluminum"
    np.testing.assert_allclose(wg1.rho, wg2.rho, rtol=1e-12)
    np.testing.assert_allclose(wg1.gamma, wg2.gamma, rtol=1e-12)


def test_string_in_constructor_matches_setter():
    wg = guide()
    wg.rho = "al"
    np.testing.assert_allclose(guide(rho="al").gamma, wg.gamma, rtol=1e-12)


def test_string_behaves_as_its_numeric_value():
    named = guide(rho="al")
    numeric = guide(rho=named.rho)
    np.testing.assert_allclose(named.gamma, numeric.gamma, rtol=1e-12)


@pytest.mark.parametrize("value", [0, None])
@pytest.mark.parametrize("model", ["lomakin", "marcuvitz"])
def test_perfect_conductor_from_constructor_has_no_loss(value, model):
    wg = guide(rho=value, model=model)
    # no wall loss and lossless filling: Re(gamma) = 0 above cutoff
    np.testing.assert_allclose(wg.gamma.real, 0, atol=1e-9)
    # beta = sqrt(k0^2 - (pi/a)^2)
    k0 = 2 * np.pi * freq().f / C
    np.testing.assert_allclose(wg.gamma.imag, np.sqrt(k0**2 - (np.pi / A) ** 2), rtol=1e-6)


@pytest.mark.parametrize("value", [0, None])
def test_setter_perfect_conductor_removes_loss(value):
    wg = guide()
    assert np.all(wg.gamma.real > 0)
    wg.rho = value
    np.testing.assert_allclose(wg.gamma.real, 0, atol=1e-9)


def test_rho_is_in_ohm_metre_for_all_four_walls():
    wg = guide(rho=2.8e-8, model="marcuvitz")
    # Rs = sqrt(pi f mu0 2.8e-8), alpha = Rs (1 + 2b/a (fc/f)^2) / (b eta s)
    expected = te10_alpha_parts(2.8e-8, 2.8e-8)
    np.testing.assert_allclose(wg.gamma.real, expected, rtol=1e-3)
    np.testing.assert_allclose(wg.alpha_c, expected, rtol=1e-3)


def test_array_rho_applies_per_frequency():
    values = np.linspace(2e-8, 8e-8, NPOINTS)
    wg = guide(rho=values, model="marcuvitz")
    # same TE10 formula, with rho[i] used at f[i]
    np.testing.assert_allclose(wg.gamma.real, te10_alpha_parts(values, values), rtol=1e-3)


@pytest.mark.parametrize("model", ["lomakin", "marcuvitz"])
def test_setting_rho_updates_gamma_like_a_new_object(model):
    wg = guide(model=model)
    before = np.array(wg.gamma)
    wg.rho = 1e-7
    assert np.all(wg.gamma.real > before.real)
    np.testing.assert_allclose(wg.gamma, guide(rho=1e-7, model=model).gamma, rtol=1e-12)


def test_roughness_is_not_folded_into_rho():
    wg = guide(rho=2.8e-8, roughness=1e-6)
    np.testing.assert_allclose(wg.rho, 2.8e-8, rtol=1e-12)


def test_rho_describes_b_walls_when_wall_a_is_given():
    wg = guide(rho=1e-7, wall_a={"sigma": 58e6}, model="marcuvitz")
    # walls of width a: rho = 1/58e6; walls of width b: rho = 1e-7
    np.testing.assert_allclose(wg.gamma.real, te10_alpha_parts(RHO_CU, 1e-7), rtol=1e-3)
    np.testing.assert_allclose(wg.rho, 1e-7, rtol=1e-12)


def test_rho_describes_a_walls_when_wall_b_is_given():
    wg = guide(rho=1e-7, wall_b={"sigma": 58e6}, model="marcuvitz")
    # walls of width a: rho = 1e-7; walls of width b: rho = 1/58e6
    np.testing.assert_allclose(wg.gamma.real, te10_alpha_parts(1e-7, RHO_CU), rtol=1e-3)


@pytest.mark.parametrize("model", ["lomakin", "marcuvitz"])
def test_rho_has_no_effect_when_both_wall_pairs_are_given(model):
    wall = {"sigma": 41e6}
    wg = guide(wall_a=wall, wall_b=wall, model=model)
    before = np.array(wg.gamma)
    wg.rho = 1e-6
    np.testing.assert_allclose(wg.gamma, before, rtol=1e-12)


# LOOKS WRONG: the `rho` property is called "Resistivity of all four walls", I would expect "default resistivity of walls not described by `wall_a` or `wall_b`", since its own next paragraph says those arguments take precedence.

# NOT SETTLED: the value read back after `rho = None` is not stated; should the getter return None or 0?
