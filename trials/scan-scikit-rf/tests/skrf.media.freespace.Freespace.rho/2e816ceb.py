import numpy as np
import pytest

from skrf.data import materials
from skrf.frequency import Frequency
from skrf.media.freespace import Freespace


def make_frequency():
    return Frequency(75, 110, 101, "GHz")


def make_media(**kwargs):
    return Freespace(frequency=make_frequency(), **kwargs)


def material_values(key):
    entry = materials[key]
    return list(entry.values()) if isinstance(entry, dict) else [entry]


def test_default_rho_is_none():
    # documented default: None (lossless)
    assert make_media().rho is None


def test_scalar_rho_from_constructor():
    wg = make_media(rho=2.8e-8)
    # input is already in ohm*m, so expected = 2.8e-8
    np.testing.assert_allclose(wg.rho, 2.8e-8, rtol=1e-12, atol=0)


@pytest.mark.parametrize("value", [2.8e-8, 1.7e-8, 1.0, 100.0])
def test_scalar_rho_from_setter(value):
    wg = make_media()
    wg.rho = value
    # resistivity in ohm*m is returned unchanged: expected = value
    np.testing.assert_allclose(wg.rho, value, rtol=1e-12, atol=0)


def test_constant_array_rho():
    wg = make_media()
    wg.rho = 2.8e-8 * np.ones(len(wg.frequency))
    # 101 points, each 2.8e-8 * 1 = 2.8e-8
    assert np.shape(wg.rho) == (101,)
    np.testing.assert_allclose(wg.rho, np.full(101, 2.8e-8), rtol=1e-12, atol=0)


def test_varying_array_rho_from_setter_preserves_order():
    wg = make_media()
    value = np.linspace(1e-8, 2e-8, 101)
    wg.rho = value.copy()
    # expected[i] = 1e-8 + i * (2e-8 - 1e-8) / 100 = 1e-8 + i * 1e-10
    expected = 1e-8 + np.arange(101) * 1e-10
    np.testing.assert_allclose(wg.rho, expected, rtol=1e-12, atol=0)


def test_varying_array_rho_from_constructor():
    wg = make_media(rho=np.linspace(1e-8, 2e-8, 101))
    # expected[i] = 1e-8 + i * 1e-10
    expected = 1e-8 + np.arange(101) * 1e-10
    np.testing.assert_allclose(wg.rho, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("key", ["al", "aluminum"])
def test_string_rho_comes_from_materials(key):
    wg = make_media()
    wg.rho = key
    # expected = the resistivity stored under this key in skrf.data.materials
    assert any(
        np.allclose(wg.rho, v, rtol=1e-12, atol=0)
        for v in material_values(key)
        if not isinstance(v, str)
    )


def test_al_and_aluminum_give_same_rho():
    short = make_media()
    long = make_media()
    short.rho = "al"
    long.rho = "aluminum"
    # both name the same metal, so rho(al) = rho(aluminum)
    np.testing.assert_allclose(short.rho, long.rho, rtol=1e-12, atol=0)


def test_string_rho_from_constructor_matches_setter():
    from_constructor = make_media(rho="al")
    from_setter = make_media()
    from_setter.rho = "al"
    # the same key must give the same resistivity by either route
    np.testing.assert_allclose(from_constructor.rho, from_setter.rho, rtol=1e-12, atol=0)


def test_setter_replaces_previous_value():
    wg = make_media(rho="al")
    wg.rho = 5e-7
    # the latest assignment wins: expected = 5e-7
    np.testing.assert_allclose(wg.rho, 5e-7, rtol=1e-12, atol=0)


# LOOKS WRONG: the rho docstring says "Conductivity in ohm*m", I would expect "Resistivity in ohm*m", because ohm*m is the unit of resistivity (conductivity is in S/m) and the parameter text calls it resistivity.
# LOOKS WRONG: rho is described as the "resistivity (ohm-m) of the conductor walls", I would expect the resistivity of the medium, because a free-space plane wave has no walls and ep_with_rho absorbs rho into the permittivity.
