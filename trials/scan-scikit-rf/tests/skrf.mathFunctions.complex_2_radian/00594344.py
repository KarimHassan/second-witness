import numpy as np
import pytest

from skrf.mathFunctions import complex_2_radian


@pytest.mark.parametrize(
    "z, expected",
    [
        (1 + 0j, 0.0),  # positive real axis: 0
        (1j, np.pi / 2),  # quarter turn counterclockwise: pi/2
        (-1 + 0j, np.pi),  # half turn, upper end of (-pi, pi]: +pi
        (-1j, -np.pi / 2),  # quarter turn clockwise: -pi/2
        (1 + 1j, np.pi / 4),  # atan(1/1) = pi/4
        (-1 + 1j, 3 * np.pi / 4),  # pi - pi/4 = 3pi/4
        (-1 - 1j, -3 * np.pi / 4),  # -pi + pi/4 = -3pi/4
        (1 - 1j, -np.pi / 4),  # -atan(1/1) = -pi/4
        (1 + np.sqrt(3) * 1j, np.pi / 3),  # atan(sqrt(3)) = pi/3
        (-np.sqrt(3) + 1j, 5 * np.pi / 6),  # pi - atan(1/sqrt(3)) = pi - pi/6
        (3 + 4j, 0.9272952180016122),  # atan(4/3)
    ],
)
def test_known_angles(z, expected):
    assert complex_2_radian(z) == pytest.approx(expected, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("scale", [1e-200, 1e-3, 1.0, 7.5, 1e200])
def test_angle_is_independent_of_magnitude(scale):
    # arg(scale * (1 + 1j)) = atan(scale/scale) = pi/4
    z = complex(scale, scale)
    assert complex_2_radian(z) == pytest.approx(np.pi / 4, rel=1e-12)


@pytest.mark.parametrize(
    "z, expected",
    [
        (5, 0.0),  # positive real: 0
        (2.5, 0.0),  # positive real: 0
        (-3, np.pi),  # negative real: pi
        (-0.5, np.pi),  # negative real: pi
    ],
)
def test_real_number_input(z, expected):
    result = complex_2_radian(z)
    assert result == pytest.approx(expected, abs=1e-15)
    assert np.asarray(result).dtype == np.float64


def test_scalar_input_returns_float64_scalar():
    result = complex_2_radian(1j)  # pi/2
    assert np.ndim(result) == 0
    assert np.asarray(result).dtype == np.float64
    assert result == pytest.approx(np.pi / 2)


def test_list_input():
    result = complex_2_radian([1, 1j, -1, -1j])
    # quarter turns: 0, pi/2, pi, -pi/2
    expected = np.array([0.0, np.pi / 2, np.pi, -np.pi / 2])
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)


def test_multidimensional_array_keeps_shape():
    z = np.array([[1 + 1j, -1 + 1j], [-1 - 1j, 1 - 1j]])
    # quadrant diagonals: pi/4, 3pi/4, -3pi/4, -pi/4
    expected = np.array([[np.pi / 4, 3 * np.pi / 4], [-3 * np.pi / 4, -np.pi / 4]])
    result = complex_2_radian(z)
    assert result.shape == (2, 2)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_complex64_array_returns_float64():
    z = np.array([1 + 1j, -1j], dtype=np.complex64)
    result = complex_2_radian(z)
    assert result.dtype == np.float64
    # atan(1/1) = pi/4; clockwise quarter turn = -pi/2
    np.testing.assert_allclose(result, [np.pi / 4, -np.pi / 2], rtol=1e-6)


def test_complex64_scalar_returns_float64():
    result = complex_2_radian(np.complex64(1j))  # pi/2
    assert np.asarray(result).dtype == np.float64
    assert result == pytest.approx(np.pi / 2, rel=1e-6)


def test_round_trip_from_polar_form():
    theta = np.linspace(-3.1, 3.1, 63)  # all inside (-pi, pi]
    z = 2.0 * np.exp(1j * theta)  # arg(2 * exp(j*theta)) = theta
    np.testing.assert_allclose(complex_2_radian(z), theta, rtol=1e-12, atol=1e-14)


def test_just_above_and_below_negative_real_axis():
    result = complex_2_radian(np.array([-1 + 1e-9j, -1 - 1e-9j]))
    # pi - atan(1e-9) = pi - 1e-9; -pi + atan(1e-9) = -pi + 1e-9
    expected = np.array([np.pi - 1e-9, -np.pi + 1e-9])
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-14)


def test_negative_zero_imaginary_part_stays_in_documented_range():
    # the point -1 has angle pi; -pi is excluded from (-pi, pi]
    result = complex_2_radian(complex(-1.0, -0.0))
    assert result == pytest.approx(np.pi)


def test_input_array_is_not_modified():
    z = np.array([1 + 2j, -3 - 4j])
    original = z.copy()
    complex_2_radian(z)
    np.testing.assert_array_equal(z, original)
