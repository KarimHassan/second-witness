import numpy as np
import pytest

from skrf.network import renormalize_s, s2z, z2s


ALL_DEFS = ["power", "pseudo", "traveling"]


def one_port(value):
    return np.array([[[value]]], dtype=complex)


def shunt_50_in_50():
    # Shunt 50 ohm, 50 ohm reference: y = 50/50 = 1
    # S11 = -y/(2+y) = -1/3, S21 = 2/(2+y) = 2/3
    return np.array([[[-1 / 3, 2 / 3], [2 / 3, -1 / 3]]], dtype=complex)


def test_documented_example_matched_load_50_to_25():
    s = np.zeros(shape=(101, 2, 2))
    result = renormalize_s(s, 50, 25)
    # Each port: Z = 50; (50-25)/(50+25) = 1/3; no coupling between ports
    expected = np.tile(np.eye(2) / 3, (101, 1, 1))
    assert result.shape == (101, 2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("s_def", ALL_DEFS)
def test_one_port_real_impedances(s_def):
    result = renormalize_s(one_port(0.5), 50, 75, s_def=s_def)
    # Z = 50*(1+0.5)/(1-0.5) = 150; (150-75)/(150+75) = 1/3
    np.testing.assert_allclose(result, one_port(1 / 3), atol=1e-12)


@pytest.mark.parametrize("s_def", ALL_DEFS)
def test_shunt_resistor_two_port(s_def):
    result = renormalize_s(shunt_50_in_50(), 50, 100, s_def=s_def)
    # y = 100/50 = 2; S11 = -2/(2+2) = -0.5, S21 = 2/(2+2) = 0.5
    expected = np.array([[[-0.5, 0.5], [0.5, -0.5]]])
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("s_def", ALL_DEFS)
def test_nonreciprocal_two_port(s_def):
    # Z = [[100, 0], [50, 50]]
    # At 50: (Z-50I)(Z+50I)^-1 = [[1/3, 0], [1/3, 0]]
    s = np.array([[[1 / 3, 0], [1 / 3, 0]]], dtype=complex)
    result = renormalize_s(s, 50, 100, s_def=s_def)
    # Z-100I = [[0, 0], [50, -50]]
    # (Z+100I)^-1 = [[1/200, 0], [-1/600, 1/150]]
    # product = [[0, 0], [50/200+50/600, -50/150]] = [[0, 0], [1/3, -1/3]]
    expected = np.array([[[0, 0], [1 / 3, -1 / 3]]])
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_frequencies_are_independent():
    s = np.array([[[0.0]], [[0.5]], [[-0.5]]], dtype=complex)
    result = renormalize_s(s, 50, 25)
    # Z = 50:   (50-25)/(50+25) = 1/3
    # Z = 150:  (150-25)/(150+25) = 5/7
    # Z = 50/3: (50/3-25)/(50/3+25) = -1/5
    expected = np.array([[[1 / 3]], [[5 / 7]], [[-1 / 5]]])
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_complex_old_impedance_default_is_power():
    result = renormalize_s(one_port(0), 50 + 50j, 50)
    # Power wave S=0 means Z = conj(z_old) = 50-50j
    # (Z-50)/(Z+50) = -50j/(100-50j) = 0.2-0.4j
    np.testing.assert_allclose(result, one_port(0.2 - 0.4j), atol=1e-12)


def test_complex_old_impedance_pseudo():
    result = renormalize_s(one_port(0), 50 + 50j, 50, s_def="pseudo")
    # Pseudo wave S=0 means Z = z_old = 50+50j
    # (Z-50)/(Z+50) = 50j/(100+50j) = 0.2+0.4j
    np.testing.assert_allclose(result, one_port(0.2 + 0.4j), atol=1e-12)


def test_complex_new_impedance_power():
    result = renormalize_s(one_port(0), 50, 50 + 50j, s_def="power")
    # Z = 50; (Z-conj(z))/(Z+z) = 50j/(100+50j) = 0.2+0.4j
    np.testing.assert_allclose(result, one_port(0.2 + 0.4j), atol=1e-12)


def test_complex_new_impedance_pseudo():
    result = renormalize_s(one_port(0), 50, 50 + 50j, s_def="pseudo")
    # Z = 50; (Z-z)/(Z+z) = -50j/(100+50j) = -0.2-0.4j
    np.testing.assert_allclose(result, one_port(-0.2 - 0.4j), atol=1e-12)


def test_convert_power_to_pseudo():
    z = 50 + 50j
    result = renormalize_s(one_port(0), z, z, s_def="pseudo", s_def_old="power")
    # Z = conj(z) = 50-50j; (Z-z)/(Z+z) = -100j/100 = -j
    np.testing.assert_allclose(result, one_port(-1j), atol=1e-12)


def test_convert_pseudo_to_power():
    z = 50 + 50j
    result = renormalize_s(one_port(0), z, z, s_def="power", s_def_old="pseudo")
    # Z = z = 50+50j; (Z-conj(z))/(Z+z) = 100j/(100+100j) = 0.5+0.5j
    np.testing.assert_allclose(result, one_port(0.5 + 0.5j), atol=1e-12)


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_s_def_old_none_copies_s_def(s_def):
    z = 50 + 50j
    result = renormalize_s(one_port(0.25), z, z, s_def=s_def, s_def_old=None)
    # Same definition and impedance on both sides: S is unchanged
    np.testing.assert_allclose(result, one_port(0.25), atol=1e-12)


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_round_trip_complex_impedances(s_def):
    s = np.array([[[0.1 + 0.2j, 0.3], [0.4j, -0.2]]])
    there = renormalize_s(s, 40 + 10j, 70 - 20j, s_def=s_def)
    back = renormalize_s(there, 70 - 20j, 40 + 10j, s_def=s_def)
    # Both conversions preserve Z, so the original S is recovered
    np.testing.assert_allclose(back, s, atol=1e-12)


def test_matches_documented_composition():
    s = np.array([[[0.1 + 0.2j, 0.3], [0.4j, -0.2]]])
    result = renormalize_s(s, 40 + 10j, 70 - 20j, s_def="pseudo", s_def_old="power")
    # Documented as z2s(s2z(s, z_old, s_def_old), z_new, s_def)
    expected = z2s(s2z(s, z0=40 + 10j, s_def="power"), z0=70 - 20j, s_def="pseudo")
    np.testing.assert_allclose(result, expected, atol=1e-12)


# LOOKS WRONG: z_old and z_new are documented as shape `fxnxn` or scalar, but port impedances would be expected as shape `fxn`, one value per frequency and port (so per-port arrays are not tested here).

# NOT SETTLED: 'traveling' is described only as "the initial implementation", so which formula should it follow for complex port impedances?
