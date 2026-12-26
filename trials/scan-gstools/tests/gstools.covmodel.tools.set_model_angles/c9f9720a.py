import numpy as np
import pytest

from gstools.covmodel.tools import set_model_angles

# A rotation in d dimensions has one angle per coordinate plane: d * (d - 1) / 2.


def check(result, expected):
    result = np.atleast_1d(result)
    expected = np.asarray(expected, dtype=float)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "dim, angles",
    [
        (2, [0.3]),  # 2 * 1 / 2 = 1 angle
        (3, [0.1, 0.2, 0.3]),  # 3 * 2 / 2 = 3 angles
        (4, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),  # 4 * 3 / 2 = 6 angles
    ],
)
def test_complete_angles_are_returned_unchanged(dim, angles):
    check(set_model_angles(dim, angles), angles)


def test_scalar_angle_in_2d():
    # 2 * 1 / 2 = 1 angle, so nothing to fill
    check(set_model_angles(2, 0.7), [0.7])


def test_scalar_angle_in_3d_is_filled_with_zeros():
    # 3 angles needed, 1 given, 3 - 1 = 2 zeros appended
    check(set_model_angles(3, 0.7), [0.7, 0.0, 0.0])


def test_two_angles_in_3d_are_filled_with_one_zero():
    # 3 angles needed, 2 given, 3 - 2 = 1 zero appended
    check(set_model_angles(3, [0.4, 0.5]), [0.4, 0.5, 0.0])


def test_partial_angles_in_4d_are_filled_with_zeros():
    # 6 angles needed, 2 given, 6 - 2 = 4 zeros appended
    check(set_model_angles(4, [0.4, 0.5]), [0.4, 0.5, 0.0, 0.0, 0.0, 0.0])


def test_tuple_input_is_filled_with_zeros():
    # 3 angles needed, 2 given, 1 zero appended
    check(set_model_angles(3, (0.2, 0.1)), [0.2, 0.1, 0.0])


def test_array_input_is_filled_with_zeros():
    # 3 angles needed, 1 given, 2 zeros appended
    check(set_model_angles(3, np.array([0.25])), [0.25, 0.0, 0.0])


def test_integer_angle_does_not_truncate_type_of_result():
    # documented return type is float; 1 given, 2 zeros appended
    result = set_model_angles(3, 1)
    check(result, [1.0, 0.0, 0.0])
    assert np.issubdtype(np.asarray(result).dtype, np.floating)


def test_1d_has_no_rotation_angles():
    # 1 * 0 / 2 = 0 angles
    check(set_model_angles(1, []), [])


def test_default_flags_match_explicit_false():
    # both flags default to False; 3 angles needed, 1 given, 2 zeros appended
    result = set_model_angles(3, 0.6, latlon=False, temporal=False)
    check(result, [0.6, 0.0, 0.0])
    check(set_model_angles(3, 0.6), [0.6, 0.0, 0.0])


# LOOKS WRONG: the return value is documented as a float, I would expect an array of floats, because `angles` may be a list and dimensions of 3 or more need several angles.

# NOT SETTLED: with temporal=True, does `dim` (called the spatial dimension) include the time axis, and are the space-time rotation angles forced to zero or settable by the user?
# NOT SETTLED: with latlon=True, how many angles are returned (especially with temporal=True), and are supplied angles ignored and set to zero?
