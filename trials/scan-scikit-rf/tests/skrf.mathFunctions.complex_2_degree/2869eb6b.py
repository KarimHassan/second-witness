import numpy as np
import pytest

from skrf.mathFunctions import complex_2_degree


def assert_same_direction(actual, expected):
    """Compare angles in degrees, ignoring whole turns of 360."""
    difference = (np.asarray(actual) - np.asarray(expected) + 180.0) % 360.0 - 180.0
    np.testing.assert_allclose(difference, 0.0, atol=1e-10)


@pytest.mark.parametrize(
    "z, expected",
    [
        (1 + 0j, 0.0),  # positive real axis: 0 rad * 180/pi = 0
        (1j, 90.0),  # positive imaginary axis: pi/2 * 180/pi = 90
        (1 + 1j, 45.0),  # atan(1/1) = pi/4 = 45
        (-1 + 1j, 135.0),  # 180 - atan(1/1) = 180 - 45 = 135
        (np.sqrt(3) + 1j, 30.0),  # atan(1/sqrt(3)) = pi/6 = 30
        (1 + np.sqrt(3) * 1j, 60.0),  # atan(sqrt(3)/1) = pi/3 = 60
        (-np.sqrt(3) + 1j, 150.0),  # 180 - 30 = 150
    ],
)
def test_upper_half_plane_values(z, expected):
    assert complex_2_degree(z) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(
    "z, expected",
    [
        (-1j, 270.0),  # three quarter turns: 3 * 90 = 270 (same direction as -90)
        (1 - 1j, 315.0),  # 360 - 45 = 315 (same direction as -45)
        (-1 - 1j, 225.0),  # 180 + 45 = 225 (same direction as -135)
        (1 - np.sqrt(3) * 1j, 300.0),  # 360 - 60 = 300 (same direction as -60)
    ],
)
def test_lower_half_plane_directions(z, expected):
    assert_same_direction(complex_2_degree(z), expected)


def test_negative_real_axis():
    # half a turn: pi * 180/pi = 180
    assert_same_direction(complex_2_degree(-2 + 0j), 180.0)


@pytest.mark.parametrize("magnitude", [1e-12, 0.5, 7.0, 1e12])
def test_angle_is_independent_of_magnitude(magnitude):
    # arg(r * (1 + 1j)) = atan(r/r) = 45 for any r > 0
    z = magnitude * (1 + 1j)
    assert complex_2_degree(z) == pytest.approx(45.0, abs=1e-10)


def test_real_number_input():
    # 5 lies on the positive real axis, so its angle is 0
    assert complex_2_degree(5.0) == pytest.approx(0.0, abs=1e-10)


def test_scalar_input_gives_scalar():
    assert np.ndim(complex_2_degree(1 + 1j)) == 0


def test_array_input_is_elementwise():
    z = np.array([1 + 0j, 1 + 1j, 1j, -1 + 1j])
    # 0, atan(1) = 45, pi/2 = 90, 180 - 45 = 135
    expected = np.array([0.0, 45.0, 90.0, 135.0])
    result = complex_2_degree(z)
    assert result.shape == z.shape
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_two_dimensional_array_keeps_shape():
    z = np.array([[1 + 0j, 1j], [1 + 1j, -1 + 1j]])
    # 0, 90; 45, 135
    expected = np.array([[0.0, 90.0], [45.0, 135.0]])
    result = complex_2_degree(z)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_list_input():
    # 1j is at 90; 1 + 1j is at 45
    result = complex_2_degree([1j, 1 + 1j])
    np.testing.assert_allclose(result, [90.0, 45.0], atol=1e-10)


# NOT SETTLED: the output range for angles below the real axis, -1j could give -90 or 270; should the result lie in (-180, 180] or [0, 360)?
