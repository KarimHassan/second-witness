import numpy as np
import pytest

from skrf.mathFunctions import degree_2_radian


@pytest.mark.parametrize(
    "deg, expected",
    [
        (0, 0.0),                      # 0 * pi / 180 = 0
        (1, 0.017453292519943295),     # 1 * pi / 180 = pi / 180
        (30, np.pi / 6),               # 30 * pi / 180 = pi / 6
        (45, np.pi / 4),               # 45 * pi / 180 = pi / 4
        (90, np.pi / 2),               # 90 * pi / 180 = pi / 2
        (180, np.pi),                  # 180 * pi / 180 = pi
        (360, 2 * np.pi),              # 360 * pi / 180 = 2 pi
        (720, 4 * np.pi),              # 720 * pi / 180 = 4 pi
        (-90, -np.pi / 2),             # -90 * pi / 180 = -pi / 2
        (12.5, 0.21816615649929119),   # 12.5 * pi / 180 = 5 pi / 72
    ],
)
def test_scalar_values(deg, expected):
    assert degree_2_radian(deg) == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_ndarray_input():
    deg = np.array([-180.0, 0.0, 60.0, 270.0])
    # deg * pi / 180 = [-pi, 0, pi/3, 3 pi/2]
    expected = np.array([-np.pi, 0.0, np.pi / 3, 3 * np.pi / 2])
    result = degree_2_radian(deg)
    assert result.shape == (4,)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)


def test_integer_ndarray_is_not_truncated():
    deg = np.array([1, 90, 180])
    # deg * pi / 180 = [pi/180, pi/2, pi]
    expected = np.array([np.pi / 180, np.pi / 2, np.pi])
    np.testing.assert_allclose(degree_2_radian(deg), expected, rtol=1e-12)


def test_2d_array_keeps_shape():
    deg = np.array([[0.0, 90.0], [180.0, 360.0]])
    # deg * pi / 180 = [[0, pi/2], [pi, 2 pi]]
    expected = np.array([[0.0, np.pi / 2], [np.pi, 2 * np.pi]])
    result = degree_2_radian(deg)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)


def test_list_input():
    # [0, 90, 180] * pi / 180 = [0, pi/2, pi]
    expected = np.array([0.0, np.pi / 2, np.pi])
    result = degree_2_radian([0, 90, 180])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)


def test_input_array_not_modified():
    deg = np.array([90.0, 180.0])
    degree_2_radian(deg)
    np.testing.assert_array_equal(deg, np.array([90.0, 180.0]))


# LOOKS WRONG: parameter `deg` is documented as "Angle in radian", I would expect "Angle in degree", because the name and summary say the function converts from degrees.
# LOOKS WRONG: return `rad` is documented as "Angle in degree", I would expect "Angle in radian", because the name and summary say the function converts to radians.
