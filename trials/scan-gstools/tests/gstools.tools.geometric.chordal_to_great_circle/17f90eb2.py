import numpy as np
import pytest

from gstools.tools.geometric import chordal_to_great_circle

# A chord of length c subtends a central angle theta with c = 2 r sin(theta / 2).
# The great circle distance is r * theta = 2 r arcsin(c / (2 r)).


@pytest.mark.parametrize(
    "dist, expected",
    [
        (0.0, 0.0),  # 2 * arcsin(0 / 2) = 0
        (1.0, np.pi / 3),  # 2 * arcsin(1 / 2) = 2 * pi/6
        (np.sqrt(2.0), np.pi / 2),  # 2 * arcsin(sqrt(2) / 2) = 2 * pi/4
        (np.sqrt(3.0), 2 * np.pi / 3),  # 2 * arcsin(sqrt(3) / 2) = 2 * pi/3
        (2.0, np.pi),  # 2 * arcsin(2 / 2) = 2 * pi/2
    ],
)
def test_known_angles_default_radius(dist, expected):
    assert np.allclose(chordal_to_great_circle(dist), expected)


@pytest.mark.parametrize("radius", [0.5, 1.0, 3.0, 6371.0])
def test_known_angles_scaled_radius(radius):
    dist = radius * np.array([0.0, 1.0, np.sqrt(2.0), np.sqrt(3.0), 2.0])
    # r * [0, pi/3, pi/2, 2 pi/3, pi]
    expected = radius * np.array(
        [0.0, np.pi / 3, np.pi / 2, 2 * np.pi / 3, np.pi]
    )
    result = chordal_to_great_circle(dist, radius=radius)
    assert np.allclose(result, expected)


def test_radius_as_positional_argument():
    # 2 * 5 * arcsin(5 / 10) = 10 * pi/6 = 5 pi/3
    assert np.allclose(chordal_to_great_circle(5.0, 5.0), 5 * np.pi / 3)


def test_small_distance_is_nearly_unchanged():
    # 2 * arcsin(1e-6 / 2) = 1e-6 + (1e-6)**3 / 24 + ... ~= 1e-6
    result = chordal_to_great_circle(1e-6)
    assert np.allclose(result, 1e-6, rtol=1e-9, atol=0.0)


def test_round_trip_from_central_angle():
    radius = 2.5
    theta = np.linspace(0.0, 3.0, 31)
    dist = 2 * radius * np.sin(theta / 2)  # chord for central angle theta
    expected = radius * theta  # arc length = r * theta
    result = chordal_to_great_circle(dist, radius=radius)
    assert np.allclose(result, expected)


def test_list_input_returns_ndarray():
    result = chordal_to_great_circle([0.0, 1.0, 2.0])
    assert isinstance(result, np.ndarray)
    # [2 arcsin(0), 2 arcsin(1/2), 2 arcsin(1)] = [0, pi/3, pi]
    assert np.allclose(result, [0.0, np.pi / 3, np.pi])


def test_multidimensional_shape_is_preserved():
    dist = np.array([[0.0, 1.0], [np.sqrt(2.0), 2.0]])
    result = chordal_to_great_circle(dist)
    assert result.shape == (2, 2)
    # [[0, pi/3], [pi/2, pi]]
    expected = np.array([[0.0, np.pi / 3], [np.pi / 2, np.pi]])
    assert np.allclose(result, expected)


@pytest.mark.parametrize("radius", [1.0, 10.0])
def test_values_above_diameter_are_truncated(radius):
    dist = np.array([2.001 * radius, 3.0 * radius, 100.0 * radius])
    # truncated to 2r: 2 r arcsin(1) = pi r
    result = chordal_to_great_circle(dist, radius=radius)
    assert np.allclose(result, np.pi * radius)


@pytest.mark.parametrize("radius", [1.0, 10.0])
def test_negative_values_are_truncated(radius):
    dist = np.array([-0.001, -1.0, -100.0]) * radius
    # truncated to 0: 2 r arcsin(0) = 0
    result = chordal_to_great_circle(dist, radius=radius)
    assert np.allclose(result, 0.0)
