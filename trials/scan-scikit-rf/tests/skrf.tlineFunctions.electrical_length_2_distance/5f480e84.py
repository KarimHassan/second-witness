import numpy as np
import pytest

from skrf.tlineFunctions import electrical_length_2_distance

# Only lossless lines (gamma = j*beta) are tested. There, a real distance with
# forward propagation on +Im(gamma) means d = theta_rad / beta.


def test_default_is_degrees():
    d = electrical_length_2_distance(180.0, 1j * np.pi, 1e9)
    # 180 deg = pi rad; pi / pi = 1 m
    assert d == pytest.approx(1.0)


def test_explicit_degrees():
    d = electrical_length_2_distance(90.0, 2j * np.pi, 1e9, deg=True)
    # 90 deg = pi/2 rad; (pi/2) / (2*pi) = 0.25 m
    assert d == pytest.approx(0.25)


def test_radians():
    d = electrical_length_2_distance(3.0, 1.5j, 1e9, deg=False)
    # 3.0 rad / 1.5 rad/m = 2.0 m
    assert d == pytest.approx(2.0)


def test_result_is_real():
    d = electrical_length_2_distance(90.0, 2j * np.pi, 1e9)
    assert not np.iscomplexobj(d)


def test_negative_length_gives_negative_distance():
    d = electrical_length_2_distance(-90.0, 2j * np.pi, 1e9)
    # (-pi/2) / (2*pi) = -0.25 m
    assert d == pytest.approx(-0.25)


def test_callable_gamma_receives_frequency_in_hz():
    v = 2e8

    def gamma(f):
        return 1j * 2 * np.pi * f / v

    d = electrical_length_2_distance(360.0, gamma, 1e9)
    # wavelength = v / f = 2e8 / 1e9 = 0.2 m; 360 deg is one wavelength
    assert d == pytest.approx(0.2)


def test_array_theta():
    theta = np.array([0.0, 90.0, 180.0, 720.0])
    d = electrical_length_2_distance(theta, 1j * np.pi, 1e9)
    # [0, pi/2, pi, 4*pi] / pi = [0, 0.5, 1, 4] m
    np.testing.assert_allclose(d, [0.0, 0.5, 1.0, 4.0])


def test_array_frequency_with_callable_gamma():
    v = 3e8

    def gamma(f):
        return 1j * 2 * np.pi * f / v

    f0 = np.array([1e9, 2e9, 3e9])
    d = electrical_length_2_distance(360.0, gamma, f0)
    # one wavelength v / f = [0.3, 0.15, 0.1] m
    np.testing.assert_allclose(d, [0.3, 0.15, 0.1])


def test_array_gamma():
    gamma = 1j * np.array([1.0, 2.0, 4.0])
    f0 = np.array([1e9, 2e9, 4e9])
    d = electrical_length_2_distance(8.0, gamma, f0, deg=False)
    # 8 / [1, 2, 4] = [8, 4, 2] m
    np.testing.assert_allclose(d, [8.0, 4.0, 2.0])


# LOOKS WRONG: the formula d = theta / gamma(f0), I would expect d = theta / Im(gamma(f0)) or theta / (-j*gamma(f0)), because forward propagation is on +Im(gamma), so theta / (j*beta) is imaginary while d is documented as real.
# LOOKS WRONG: `deg` is described as "return in degrees or not", I would expect "theta is given in degrees or not", because the return value is a distance in m and the `theta` entry says its units depend on `deg`.

# NOT SETTLED: distance for a lossy line (Re(gamma) != 0): should it be theta / Im(gamma), or the real part of theta / (-j*gamma)?
