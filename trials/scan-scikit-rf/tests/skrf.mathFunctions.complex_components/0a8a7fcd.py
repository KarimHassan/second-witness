import numpy as np
import pytest

from skrf.mathFunctions import complex_components


def test_returns_five_components():
    result = complex_components(3 + 4j)
    assert len(result) == 5


def test_first_quadrant_scalar():
    real, imag, angle, mag, arc = complex_components(3 + 4j)
    assert real == pytest.approx(3.0)  # Re(3+4j) = 3
    assert imag == pytest.approx(4.0)  # Im(3+4j) = 4
    assert angle == pytest.approx(53.13010235415598)  # atan(4/3)*180/pi
    assert mag == pytest.approx(5.0)  # sqrt(3^2+4^2) = 5
    assert arc == pytest.approx(4.636476090008061)  # arclength = atan(4/3) rad * 5


def test_scalar_input_gives_scalar_outputs():
    for component in complex_components(1 + 1j):
        assert np.ndim(component) == 0


def test_positive_real_number():
    real, imag, angle, mag, arc = complex_components(2.0)
    assert real == pytest.approx(2.0)  # Re(2) = 2
    assert imag == pytest.approx(0.0)  # Im(2) = 0
    assert angle == pytest.approx(0.0)  # on the positive real axis
    assert mag == pytest.approx(2.0)  # |2| = 2
    assert arc == pytest.approx(0.0)  # 0 rad * 2


def test_positive_imaginary_axis():
    real, imag, angle, mag, arc = complex_components(2j)
    assert real == pytest.approx(0.0)  # Re(2j) = 0
    assert imag == pytest.approx(2.0)  # Im(2j) = 2
    assert angle == pytest.approx(90.0)  # quarter turn
    assert mag == pytest.approx(2.0)  # |2j| = 2
    assert arc == pytest.approx(np.pi)  # pi/2 * 2


def test_second_quadrant():
    real, imag, angle, mag, arc = complex_components(-1 + 1j)
    assert real == pytest.approx(-1.0)  # Re = -1
    assert imag == pytest.approx(1.0)  # Im = 1
    assert angle == pytest.approx(135.0)  # 180 - 45
    assert mag == pytest.approx(np.sqrt(2))  # sqrt(1+1)
    assert arc == pytest.approx(3 * np.pi / 4 * np.sqrt(2))  # 135 deg in rad * sqrt(2)


@pytest.mark.parametrize(
    "z, expected_angle",
    [
        (-1 - 1j, 225.0),  # 180 + 45, equivalent to -135
        (1 - 1j, 315.0),  # 360 - 45, equivalent to -45
        (-2j, 270.0),  # three quarter turns, equivalent to -90
    ],
)
def test_lower_half_plane(z, expected_angle):
    real, imag, angle, mag, arc = complex_components(z)
    assert real == pytest.approx(z.real)  # real part of input
    assert imag == pytest.approx(z.imag)  # imaginary part of input
    # difference from expected, wrapped into [-180, 180), must be 0
    assert (angle - expected_angle + 180) % 360 - 180 == pytest.approx(0.0, abs=1e-9)
    assert mag == pytest.approx(np.hypot(z.real, z.imag))  # sqrt(re^2+im^2)
    assert arc == pytest.approx(np.radians(angle) * mag)  # angle in rad * magnitude


@pytest.mark.parametrize("as_array", [False, True])
def test_sequence_input(as_array):
    z = [1 + 0j, 1j, 3 + 4j]
    if as_array:
        z = np.array(z)
    real, imag, angle, mag, arc = complex_components(z)
    np.testing.assert_allclose(real, [1, 0, 3], atol=1e-12)  # real parts
    np.testing.assert_allclose(imag, [0, 1, 4], atol=1e-12)  # imaginary parts
    # 0, quarter turn, atan(4/3)*180/pi
    np.testing.assert_allclose(angle, [0, 90, 53.13010235415598], atol=1e-12)
    np.testing.assert_allclose(mag, [1, 1, 5])  # 1, 1, sqrt(9+16)
    # 0*1, pi/2*1, atan(4/3)*5
    np.testing.assert_allclose(arc, [0, np.pi / 2, 4.636476090008061], atol=1e-12)


def test_two_dimensional_shape_preserved():
    z = np.array([[1 + 1j, 2j], [3 + 0j, -1 + 1j]])
    for component in complex_components(z):
        assert np.shape(component) == (2, 2)  # same shape as input


def test_input_not_modified():
    z = np.array([3 + 4j, -1 + 1j])
    original = z.copy()
    complex_components(z)
    np.testing.assert_array_equal(z, original)  # decomposition only reads z


# LOOKS WRONG: c_angle is in degrees and c_arc is "angle*magnitude", I would expect angle in radians times magnitude, because degrees times magnitude is not an arclength (the tests use radians).

# NOT SETTLED: angle range below the real axis (and hence the sign and size of c_arc), should it be (-180, 180] or [0, 360)?
