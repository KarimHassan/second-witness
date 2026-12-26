import numpy as np
import pytest

from gstools.tools.geometric import great_circle_to_chordal

# A great circle arc of length d on a sphere of radius r subtends the central
# angle theta = d / r. The straight line (chord) between its end points is
# 2 * r * sin(theta / 2) = 2 * r * sin(d / (2 * r)).


def test_zero_distance_gives_zero_chord():
    # 2 * 1 * sin(0 / 2) = 0
    assert great_circle_to_chordal(0.0) == pytest.approx(0.0, abs=1e-15)


def test_antipodal_points_on_unit_sphere():
    # 2 * 1 * sin(pi / 2) = 2 (the diameter)
    assert great_circle_to_chordal(np.pi) == pytest.approx(2.0)


def test_quarter_circle_on_unit_sphere():
    # 2 * 1 * sin(pi / 4) = sqrt(2)
    assert great_circle_to_chordal(np.pi / 2) == pytest.approx(np.sqrt(2.0))


def test_sixth_of_circle_equals_radius():
    # 2 * 1 * sin(pi / 6) = 1
    assert great_circle_to_chordal(np.pi / 3) == pytest.approx(1.0)


def test_unit_arc_on_unit_sphere():
    # 2 * sin(1 / 2) = 2 * 0.479425538604203 = 0.958851077208406
    assert great_circle_to_chordal(1.0) == pytest.approx(0.958851077208406)


def test_antipodal_points_with_custom_radius():
    # 2 * 5 * sin(5 * pi / (2 * 5)) = 10 * sin(pi / 2) = 10
    result = great_circle_to_chordal(5.0 * np.pi, radius=5.0)
    assert result == pytest.approx(10.0)


def test_quarter_circle_with_radius_below_one():
    # 2 * 0.5 * sin((pi / 4) / (2 * 0.5)) = sin(pi / 4) = sqrt(2) / 2
    result = great_circle_to_chordal(np.pi / 4, radius=0.5)
    assert result == pytest.approx(np.sqrt(2.0) / 2.0)


def test_earth_radius():
    # theta = pi / 3, so chord = 2 * 6371 * sin(pi / 6) = 6371
    result = great_circle_to_chordal(6371.0 * np.pi / 3, radius=6371.0)
    assert result == pytest.approx(6371.0)


def test_radius_passed_positionally():
    # 2 * 3 * sin(3 * pi / (2 * 3)) = 6 * 1 = 6
    assert great_circle_to_chordal(3.0 * np.pi, 3.0) == pytest.approx(6.0)


def test_small_distance_approaches_arc_length():
    # chord = d - d**3 / (24 * r**2) + ...; for d = 1e-4, r = 1 the
    # correction is about 4.2e-14, so chord = 1e-4 - 1e-12 / 24
    expected = 1e-4 - 1e-12 / 24.0
    result = great_circle_to_chordal(1e-4)
    assert result == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_array_input():
    dist = np.array([0.0, np.pi / 3, np.pi / 2, np.pi])
    # 2 * sin(d / 2): 0, 2 * sin(pi/6) = 1, 2 * sin(pi/4) = sqrt(2), 2
    expected = np.array([0.0, 1.0, np.sqrt(2.0), 2.0])
    result = great_circle_to_chordal(dist)
    assert isinstance(result, np.ndarray)
    assert result.shape == (4,)
    np.testing.assert_allclose(result, expected, atol=1e-15)


def test_list_input():
    # radius 2: 4 * sin(d / 4)
    # d = 2 * pi / 3 -> 4 * sin(pi / 6) = 2; d = 2 * pi -> 4 * sin(pi / 2) = 4
    result = great_circle_to_chordal([2.0 * np.pi / 3, 2.0 * np.pi], radius=2.0)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, [2.0, 4.0])


def test_two_dimensional_input_keeps_shape():
    dist = np.array([[0.0, np.pi], [np.pi / 3, np.pi / 2]])
    # 2 * sin(d / 2) element-wise
    expected = np.array([[0.0, 2.0], [1.0, np.sqrt(2.0)]])
    result = great_circle_to_chordal(dist)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-15)


def test_input_array_is_not_modified():
    dist = np.array([0.5, 1.0, 1.5])
    original = dist.copy()
    great_circle_to_chordal(dist, radius=2.0)
    np.testing.assert_array_equal(dist, original)
