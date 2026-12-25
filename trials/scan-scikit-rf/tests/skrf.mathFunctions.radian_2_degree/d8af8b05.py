import numpy as np
import pytest

from skrf.mathFunctions import radian_2_degree


def test_zero():
    # 0 * 180 / pi = 0
    assert radian_2_degree(0.0) == pytest.approx(0.0)


def test_pi():
    # pi * 180 / pi = 180
    assert radian_2_degree(np.pi) == pytest.approx(180.0)


def test_half_pi():
    # (pi / 2) * 180 / pi = 90
    assert radian_2_degree(np.pi / 2) == pytest.approx(90.0)


def test_one_radian():
    # 1 * 180 / 3.141592653589793 = 57.29577951308232
    assert radian_2_degree(1.0) == pytest.approx(57.29577951308232)


def test_integer_input():
    # 2 * 180 / pi = 2 * 57.29577951308232 = 114.59155902616465
    assert radian_2_degree(2) == pytest.approx(114.59155902616465)


def test_negative_angle():
    # (-pi / 4) * 180 / pi = -45
    assert radian_2_degree(-np.pi / 4) == pytest.approx(-45.0)


def test_angle_above_full_turn_is_not_wrapped():
    # 3 * pi * 180 / pi = 540
    assert radian_2_degree(3 * np.pi) == pytest.approx(540.0)


def test_numpy_array():
    rad = np.array([-np.pi, 0.0, np.pi / 6, 2 * np.pi])
    # -pi -> -180; 0 -> 0; pi/6 -> 180/6 = 30; 2*pi -> 360
    expected = np.array([-180.0, 0.0, 30.0, 360.0])
    result = radian_2_degree(rad)
    assert np.shape(result) == (4,)
    np.testing.assert_allclose(result, expected)


def test_two_dimensional_array():
    rad = np.array([[np.pi, np.pi / 2], [np.pi / 3, np.pi / 4]])
    # 180, 180/2 = 90, 180/3 = 60, 180/4 = 45
    expected = np.array([[180.0, 90.0], [60.0, 45.0]])
    result = radian_2_degree(rad)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected)


def test_list_input():
    # documented as array_like: pi -> 180; pi/2 -> 90
    result = radian_2_degree([np.pi, np.pi / 2])
    np.testing.assert_allclose(result, [180.0, 90.0])


def test_input_array_not_modified():
    rad = np.array([np.pi, 1.0])
    original = rad.copy()
    radian_2_degree(rad)
    np.testing.assert_array_equal(rad, original)
