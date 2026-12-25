import numpy as np
import pytest

from skrf.mathFunctions import find_closest


def check(result, expected):
    result = np.asarray(result)
    expected = np.asarray(expected)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_picks_z1_when_z1_is_closer():
    z1 = np.array([1.0, 2.0, 3.0])
    z2 = np.array([10.0, 20.0, 30.0])
    z_approx = np.array([1.5, 2.5, 3.5])
    # |z1 - za| = [0.5, 0.5, 0.5]; |z2 - za| = [8.5, 17.5, 26.5] -> all z1
    check(find_closest(z1, z2, z_approx), [1.0, 2.0, 3.0])


def test_picks_z2_when_z2_is_closer():
    z1 = np.array([1.0, 2.0, 3.0])
    z2 = np.array([10.0, 20.0, 30.0])
    z_approx = np.array([9.0, 18.0, 29.0])
    # |z1 - za| = [8, 16, 26]; |z2 - za| = [1, 2, 1] -> all z2
    check(find_closest(z1, z2, z_approx), [10.0, 20.0, 30.0])


def test_selection_is_elementwise():
    z1 = np.array([0.0, 0.0, 5.0, 5.0])
    z2 = np.array([4.0, 4.0, -5.0, -5.0])
    z_approx = np.array([1.0, 3.0, 2.0, -2.0])
    # distances (z1, z2): (1, 3), (3, 1), (3, 7), (7, 3)
    # picks: z1, z2, z1, z2
    check(find_closest(z1, z2, z_approx), [0.0, 4.0, 5.0, -5.0])


def test_closeness_uses_signed_values_not_magnitudes():
    z1 = np.array([-3.0, 3.0])
    z2 = np.array([1.0, -1.0])
    z_approx = np.array([3.0, -3.0])
    # distances (z1, z2): (6, 2), (6, 2) -> z2, z2
    check(find_closest(z1, z2, z_approx), [1.0, -1.0])


def test_complex_conjugate_roots():
    z1 = np.array([1 + 2j, 1 + 2j])
    z2 = np.array([1 - 2j, 1 - 2j])
    z_approx = np.array([1 + 1j, 1 - 1j])
    # distances (z1, z2): (1, 3), (3, 1) -> z1, z2
    check(find_closest(z1, z2, z_approx), [1 + 2j, 1 - 2j])


def test_complex_distance_uses_both_parts():
    z1 = np.array([3 + 0j, 0 + 1j])
    z2 = np.array([2 + 2j, 4 + 1j])
    z_approx = np.array([0 + 0j, 3 + 1j])
    # element 0: |3| = 3; |2+2j| = sqrt(8) = 2.83 -> z2
    # element 1: |-3| = 3; |1| = 1 -> z2
    check(find_closest(z1, z2, z_approx), [2 + 2j, 4 + 1j])


def test_exact_match_is_returned():
    z1 = np.array([1 + 1j, 7 - 2j])
    z2 = np.array([5 + 5j, -4 + 3j])
    z_approx = np.array([5 + 5j, 7 - 2j])
    # element 0 equals z2 (distance 0); element 1 equals z1 (distance 0)
    check(find_closest(z1, z2, z_approx), [5 + 5j, 7 - 2j])


def test_swapping_roots_gives_same_result():
    z1 = np.array([1.0, 8.0, -2.0])
    z2 = np.array([6.0, 3.0, 4.0])
    z_approx = np.array([2.0, 4.0, 3.0])
    # distances (z1, z2): (1, 4), (4, 1), (5, 1) -> [1, 3, 4]
    expected = [1.0, 3.0, 4.0]
    check(find_closest(z1, z2, z_approx), expected)
    check(find_closest(z2, z1, z_approx), expected)


def test_two_dimensional_arrays():
    z1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    z2 = np.array([[5.0, 6.0], [7.0, 8.0]])
    z_approx = np.array([[0.0, 7.0], [6.0, 4.5]])
    # distances (z1, z2): (1, 5), (5, 1), (3, 1), (0.5, 3.5)
    check(find_closest(z1, z2, z_approx), [[1.0, 6.0], [7.0, 4.0]])


def test_list_inputs():
    # distances (z1, z2): (1, 8), (8, 1) -> z1, z2
    check(find_closest([1.0, 1.0], [10.0, 10.0], [2.0, 9.0]), [1.0, 10.0])


@pytest.mark.parametrize(
    "z_approx, expected",
    [
        (2.0, 1.0),  # |1 - 2| = 1 < |10 - 2| = 8
        (9.0, 10.0),  # |10 - 9| = 1 < |1 - 9| = 8
    ],
)
def test_scalar_inputs(z_approx, expected):
    check(find_closest(1.0, 10.0, z_approx), expected)


def test_real_z1_complex_z2_keeps_imaginary_part():
    z1 = np.array([10.0, 1.0])
    z2 = np.array([1 + 1j, 8 + 3j])
    z_approx = np.array([1 + 0j, 1 + 0j])
    # element 0: |10 - 1| = 9; |1j| = 1 -> z2
    # element 1: |1 - 1| = 0; |7 + 3j| = 7.62 -> z1
    check(find_closest(z1, z2, z_approx), [1 + 1j, 1 + 0j])


def test_integer_z1_float_z2_keeps_fraction():
    z1 = np.array([10, 1])
    z2 = np.array([2.5, 7.5])
    z_approx = np.array([2.0, 1.0])
    # distances (z1, z2): (8, 0.5), (0, 6.5) -> [2.5, 1]
    check(find_closest(z1, z2, z_approx), [2.5, 1.0])
