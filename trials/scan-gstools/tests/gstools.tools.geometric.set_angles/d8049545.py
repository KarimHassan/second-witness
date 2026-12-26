import numpy as np
import pytest

from gstools.tools.geometric import set_angles

# A rotation in `dim` dimensions has one angle per coordinate plane:
# count = dim * (dim - 1) / 2


def check(result, expected):
    result = np.atleast_1d(result)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "dim, expected",
    [
        (2, [0.0]),  # 2 * 1 / 2 = 1 angle
        (3, [0.0, 0.0, 0.0]),  # 3 * 2 / 2 = 3 angles
        (4, [0.0] * 6),  # 4 * 3 / 2 = 6 angles
    ],
)
def test_zero_angle_is_filled_to_dimension(dim, expected):
    check(set_angles(dim, 0.0), expected)


def test_one_dimension_has_no_angles():
    # 1 * 0 / 2 = 0 angles
    check(set_angles(1, 0.5), [])


def test_2d_float_angle_is_kept():
    # 1 angle needed, 1 given
    check(set_angles(2, 0.5), [0.5])


def test_2d_single_element_list_is_kept():
    # 1 angle needed, 1 given
    check(set_angles(2, [1.25]), [1.25])


def test_3d_float_is_filled_with_zeros():
    # 3 needed - 1 given = 2 zeros appended
    check(set_angles(3, 0.5), [0.5, 0.0, 0.0])


def test_3d_two_angles_are_filled_with_one_zero():
    # 3 needed - 2 given = 1 zero appended
    check(set_angles(3, [0.5, 1.0]), [0.5, 1.0, 0.0])


def test_3d_full_list_is_unchanged():
    # 3 needed, 3 given
    check(set_angles(3, [0.1, 0.2, 0.3]), [0.1, 0.2, 0.3])


def test_3d_negative_angles_are_kept():
    # 3 needed - 2 given = 1 zero appended; signs unchanged
    check(set_angles(3, [-0.5, -1.0]), [-0.5, -1.0, 0.0])


def test_4d_partial_list_is_filled_with_zeros():
    # 6 needed - 2 given = 4 zeros appended
    check(set_angles(4, [0.1, 0.2]), [0.1, 0.2, 0.0, 0.0, 0.0, 0.0])


def test_4d_full_list_is_unchanged():
    # 6 needed, 6 given
    angles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    check(set_angles(4, angles), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


# LOOKS WRONG: the return type is stated as `float`, I would expect an array of floats, because 3 or more dimensions need several angles and too few are filled up with 0.

# NOT SETTLED: the documentation covers too few angles only; should surplus angles be dropped (and from which end) or rejected with an error?
