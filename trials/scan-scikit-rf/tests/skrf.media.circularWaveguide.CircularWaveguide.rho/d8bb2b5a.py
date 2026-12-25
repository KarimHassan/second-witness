import numpy as np
import pytest

from skrf.data import materials
from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

# TE11 cutoff for r = 1.195 mm is 1.8412 * 299792458 / (2*pi*1.195e-3) = 73.5 GHz,
# so the whole 88-110 GHz band propagates.
RADIUS = 0.5 * 2.39e-3  # 1.195e-3 m
NPOINTS = 101


def make_frequency():
    return Frequency(88, 110, NPOINTS, "GHz")


def make_waveguide(**kwargs):
    return CircularWaveguide(make_frequency(), r=RADIUS, **kwargs)


def material_numbers(name):
    entry = materials[name]
    values = entry.values() if isinstance(entry, dict) else [entry]
    return [v for v in values if isinstance(v, (int, float))]


@pytest.mark.parametrize("value", [2.8e-8, 1.7e-8, 1e-6])
def test_scalar_set_is_returned(value):
    wg = make_waveguide()
    wg.rho = value
    # stored resistivity in ohm*m is the value given, with no conversion
    np.testing.assert_allclose(wg.rho, value, rtol=1e-12, atol=0)


@pytest.mark.parametrize("value", [2.8e-8, 1.7e-8])
def test_scalar_from_constructor_is_returned(value):
    wg = make_waveguide(rho=value)
    # constructor rho is the same quantity as the property
    np.testing.assert_allclose(wg.rho, value, rtol=1e-12, atol=0)


def test_uniform_array_is_returned():
    wg = make_waveguide()
    wg.rho = 2.8e-8 * np.ones(len(wg.frequency))
    # 101 points, each 2.8e-8 * 1 = 2.8e-8
    np.testing.assert_allclose(wg.rho, np.full(NPOINTS, 2.8e-8), rtol=1e-12, atol=0)


def test_varying_array_keeps_order():
    values = np.linspace(1e-8, 3e-8, NPOINTS)
    wg = make_waveguide()
    wg.rho = values
    # element i is 1e-8 + i * (3e-8 - 1e-8) / 100, returned unchanged
    np.testing.assert_allclose(wg.rho, values, rtol=1e-12, atol=0)


def test_list_is_accepted_as_array_like():
    values = [2.8e-8] * NPOINTS
    wg = make_waveguide()
    wg.rho = values
    # a list of 101 entries of 2.8e-8 holds the same numbers when read back
    np.testing.assert_allclose(np.asarray(wg.rho), np.full(NPOINTS, 2.8e-8), rtol=1e-12, atol=0)


@pytest.mark.parametrize("name", ["al", "aluminum"])
def test_string_takes_value_from_materials(name):
    wg = make_waveguide()
    wg.rho = name
    result = np.asarray(wg.rho, dtype=float)
    # expected: a number stored in skrf.data.materials under this key
    assert any(np.allclose(result, v, rtol=1e-12, atol=0) for v in material_numbers(name))


def test_al_and_aluminum_are_the_same():
    wg_short = make_waveguide()
    wg_long = make_waveguide()
    wg_short.rho = "al"
    wg_long.rho = "aluminum"
    # both names denote one metal, so one resistivity
    np.testing.assert_allclose(wg_short.rho, wg_long.rho, rtol=1e-12, atol=0)


def test_string_from_constructor_matches_setter():
    from_init = make_waveguide(rho="aluminum")
    from_setter = make_waveguide()
    from_setter.rho = "aluminum"
    # the same key must resolve to the same resistivity
    np.testing.assert_allclose(from_init.rho, from_setter.rho, rtol=1e-12, atol=0)


def test_reassignment_replaces_value():
    wg = make_waveguide(rho="al")
    wg.rho = 5e-8
    # last assignment wins: 5e-8
    np.testing.assert_allclose(wg.rho, 5e-8, rtol=1e-12, atol=0)


def test_setter_affects_loss_like_constructor():
    from_init = make_waveguide(rho=2.8e-8)
    from_setter = make_waveguide()
    from_setter.rho = 2.8e-8
    # identical geometry and resistivity give identical wall loss
    np.testing.assert_allclose(from_setter.alpha_c, from_init.alpha_c, rtol=1e-12, atol=0)
    np.testing.assert_allclose(from_setter.gamma, from_init.gamma, rtol=1e-12, atol=0)


def test_higher_resistivity_gives_more_wall_loss():
    wg = make_waveguide(rho=1e-8)
    low = np.real(wg.alpha_c).copy()
    wg.rho = 4e-8
    high = np.real(wg.alpha_c)
    # a poorer conductor dissipates more, and any finite resistivity gives loss > 0
    assert np.all(low > 0)
    assert np.all(high > low)


# LOOKS WRONG: the rho property says "conductivity of sidewalls in ohm*m", I would expect "resistivity", since ohm*m is the unit of resistivity and the class parameter list calls it that.
# LOOKS WRONG: the class table equates the longitudinal wave number k_z with `gamma`, but a propagation constant is normally gamma = j*k_z, so the two differ by a factor of j.
# LOOKS WRONG: the class table lists transverse wave numbers `kx` and `ky`, which are rectangular-coordinate quantities that I would not expect for a circular waveguide.
# NOT SETTLED: when no resistivity is provided the walls are perfect conductors, but should reading `rho` then return None or 0?
