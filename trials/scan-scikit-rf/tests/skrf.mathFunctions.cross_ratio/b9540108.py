import numpy as np
import pytest

from skrf.mathFunctions import cross_ratio


@pytest.mark.parametrize(
    "a, b, c, d, expected",
    [
        # (0-1)(2-3) / ((0-3)(2-1)) = 1 / -3
        (0, 1, 2, 3, -1 / 3),
        # (1-2)(4-8) / ((1-8)(4-2)) = 4 / -14
        (1, 2, 4, 8, -2 / 7),
        # (5-1)(3-2) / ((5-2)(3-1)) = 4 / 6
        (5, 1, 3, 2, 2 / 3),
        # (-2-3)(-5-7) / ((-2-7)(-5-3)) = 60 / 72
        (-2, 3, -5, 7, 5 / 6),
        # (0.5-1.5)(4-2) / ((0.5-2)(4-1.5)) = -2 / -3.75
        (0.5, 1.5, 4.0, 2.0, 8 / 15),
        # harmonic set: (0-4)(6-12) / ((0-12)(6-4)) = 24 / -24
        (0, 4, 6, 12, -1.0),
    ],
)
def test_scalar_values(a, b, c, d, expected):
    assert cross_ratio(a, b, c, d) == pytest.approx(expected)


def test_array_inputs_are_elementwise():
    a = np.array([0, 1, 5])
    b = np.array([1, 2, 1])
    c = np.array([2, 4, 3])
    d = np.array([3, 8, 2])
    # 1 / -3, 4 / -14, 4 / 6
    expected = np.array([-1 / 3, -2 / 7, 2 / 3])
    result = cross_ratio(a, b, c, d)
    assert result.shape == (3,)
    np.testing.assert_allclose(result, expected)


def test_list_inputs_are_accepted_as_array_like():
    # 1 / -3, 4 / -14
    expected = [-1 / 3, -2 / 7]
    result = cross_ratio([0, 1], [1, 2], [2, 4], [3, 8])
    np.testing.assert_allclose(result, expected)


def test_scalars_broadcast_with_array():
    d = np.array([3.0, 4.0])
    # d=3: (0-1)(2-3) / ((0-3)(2-1)) = 1 / -3
    # d=4: (0-1)(2-4) / ((0-4)(2-1)) = 2 / -4
    expected = np.array([-1 / 3, -1 / 2])
    np.testing.assert_allclose(cross_ratio(0.0, 1.0, 2.0, d), expected)


@pytest.mark.parametrize(
    "points",
    [
        (1, 0, 3, 2),  # (b, a, d, c)
        (2, 3, 0, 1),  # (c, d, a, b)
        (3, 2, 1, 0),  # (d, c, b, a)
    ],
)
def test_double_transpositions_leave_ratio_unchanged(points):
    values = (1.0, 2.0, 4.0, 8.0)
    # (1-2)(4-8) / ((1-8)(4-2)) = 4 / -14
    result = cross_ratio(*(values[i] for i in points))
    assert result == pytest.approx(-2 / 7)


def test_swapping_a_and_c_gives_reciprocal():
    # (4-2)(1-8) / ((4-8)(1-2)) = -14 / 4
    assert cross_ratio(4.0, 2.0, 1.0, 8.0) == pytest.approx(-7 / 2)


def test_invariant_under_mobius_transformation():
    def f(x):
        return (2 * x + 1) / (x + 5)

    # (0-1)(2-3) / ((0-3)(2-1)) = 1 / -3, preserved by a projective map
    result = cross_ratio(f(0.0), f(1.0), f(2.0), f(3.0))
    assert result == pytest.approx(-1 / 3)
