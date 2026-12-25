import numpy as np
import pytest

from skrf.mathFunctions import unwrap_rad

PI = np.pi
ATOL = 1e-10


def wrap(x):
    """Wrap a phase into [-pi, pi)."""
    return (np.asarray(x) + PI) % (2 * PI) - PI


def test_continuous_phase_is_unchanged():
    phi = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    # every step is 0.5 rad < pi, so there is nothing to unwrap
    expected = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    np.testing.assert_allclose(unwrap_rad(phi), expected, atol=ATOL)


def test_positive_wrap_is_removed():
    phi = np.array([3.0, -3.0])
    # step is -3 - 3 = -6 rad, so add 2*pi: -3 + 2*pi = 3.28318...
    expected = np.array([3.0, -3.0 + 2 * PI])
    np.testing.assert_allclose(unwrap_rad(phi), expected, atol=ATOL)


def test_negative_wrap_is_removed():
    phi = np.array([-3.0, 3.0])
    # step is 3 - (-3) = +6 rad, so subtract 2*pi: 3 - 2*pi = -3.28318...
    expected = np.array([-3.0, 3.0 - 2 * PI])
    np.testing.assert_allclose(unwrap_rad(phi), expected, atol=ATOL)


def test_correction_carries_to_later_samples():
    phi = np.array([2.5, -3.0, -2.5, -2.0])
    # step -3.0 - 2.5 = -5.5 rad, so 2*pi is added from index 1 onward
    expected = np.array([2.5, -3.0 + 2 * PI, -2.5 + 2 * PI, -2.0 + 2 * PI])
    np.testing.assert_allclose(unwrap_rad(phi), expected, atol=ATOL)


@pytest.mark.parametrize("slope", [2.0, -2.0])
def test_multiple_turns_recover_linear_phase(slope):
    # true phase is slope*n for n = 0..19, spanning 2*19 = 38 rad (about 6 turns)
    expected = slope * np.arange(20)
    np.testing.assert_allclose(unwrap_rad(wrap(expected)), expected, atol=ATOL)


def test_jump_of_several_turns_is_removed():
    phi = np.array([0.0, 0.1 + 4 * PI, 0.2])
    # 0.1 + 4*pi is two turns above 0.1; 0.2 then follows 0.1 by 0.1 rad
    expected = np.array([0.0, 0.1, 0.2])
    np.testing.assert_allclose(unwrap_rad(phi), expected, atol=ATOL)


def test_first_sample_is_reference():
    phi = np.array([10.0, 10.5, 11.0])
    # steps are 0.5 rad, so the starting value 10.0 is not rewrapped
    expected = np.array([10.0, 10.5, 11.0])
    np.testing.assert_allclose(unwrap_rad(phi), expected, atol=ATOL)


def test_list_input():
    result = unwrap_rad([3.0, -3.0])
    # -3 + 2*pi = 3.28318...
    expected = [3.0, -3.0 + 2 * PI]
    np.testing.assert_allclose(result, expected, atol=ATOL)


@pytest.mark.parametrize("value", [1.25, -2.0, 7.0])
def test_scalar_input(value):
    # a single phase has no neighbouring sample, so there is no jump to remove
    expected = value
    np.testing.assert_allclose(unwrap_rad(value), expected, atol=ATOL)


def test_output_shape_matches_input():
    phi = wrap(np.linspace(0.0, 20.0, 41))
    # 41 samples in, 41 samples out
    assert np.shape(unwrap_rad(phi)) == (41,)


# LOOKS WRONG: the return type is stated as "number of array_like", expected "number or array_like" as in the parameter, since "of" appears to be a typo.

# NOT SETTLED: the unwrapping axis for multidimensional input; should it run along the first axis (for example frequency) or the last?
