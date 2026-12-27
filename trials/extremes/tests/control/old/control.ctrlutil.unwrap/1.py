import math

import numpy as np
import pytest

from control.ctrlutil import unwrap

PI = math.pi


def check(result, expected):
    assert isinstance(result, np.ndarray)
    expected = np.asarray(expected, dtype=float)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


def test_docstring_already_continuous():
    theta = np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * np.pi
    # all steps are 0.5*pi < pi, so nothing changes
    check(unwrap(theta), np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * np.pi)


def test_docstring_wrapped():
    theta = np.array([1.0, 1.5, 0.0, 0.5, 1.0]) * np.pi
    # step 1.5pi -> 0 is -1.5pi, so add 2pi from there on: 2, 2.5, 3 (times pi)
    check(unwrap(theta), np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * np.pi)


def test_upward_jump_is_removed():
    # -3 -> 3 is +6 > pi, so 3 - 2pi; next 2.8 - 2pi
    check(unwrap(np.array([-3.0, 3.0, 2.8])), [-3.0, 3.0 - 2 * PI, 2.8 - 2 * PI])


def test_downward_jump_is_removed():
    # 3 -> -3 is -6 < -pi, so -3 + 2pi; next -2.8 + 2pi
    check(unwrap(np.array([3.0, -3.0, -2.8])), [3.0, -3.0 + 2 * PI, -2.8 + 2 * PI])


def test_list_input():
    # 0 -> 6 is +6 > pi, so 6 - 2pi
    check(unwrap([0.0, 6.0]), [0.0, 6.0 - 2 * PI])


def test_integer_input_default_period():
    # 0 -> 6 is +6 > pi, so 6 - 2pi (not truncated to an integer)
    check(unwrap(np.array([0, 6])), [0.0, 6.0 - 2 * PI])


def test_step_just_below_half_period_is_kept():
    # steps of 0.99*pi < pi
    theta = [0.0, 0.99 * PI, 1.98 * PI]
    check(unwrap(theta), [0.0, 0.99 * PI, 1.98 * PI])


def test_step_just_above_half_period_is_removed():
    # +1.01pi > pi, so 1.01pi - 2pi = -0.99pi
    check(unwrap([0.0, 1.01 * PI]), [0.0, -0.99 * PI])


def test_jump_of_several_periods():
    # 4pi + 0.5 - 2*(2pi) = 0.5
    check(unwrap([0.0, 4 * PI + 0.5]), [0.0, 0.5])


def test_repeated_wraps_accumulate():
    true = np.arange(0.0, 30.0, 1.0)
    wrapped = np.mod(true + PI, 2 * PI) - PI
    # true steps are 1 < pi and the first sample is 0, so the result is 0, 1, ..., 29
    check(unwrap(wrapped), true)


def test_repeated_wraps_decreasing():
    true = -np.arange(0.0, 30.0, 1.0)
    wrapped = np.mod(true + PI, 2 * PI) - PI
    # true steps are -1 and the first sample is 0, so the result is 0, -1, ..., -29
    check(unwrap(wrapped), true)


def test_period_in_degrees():
    theta = [170.0, -170.0, -150.0, 170.0]
    # -170+360 = 190; -150+360 = 210; 170 is 40 below 210, so stays 170
    check(unwrap(theta, period=360.0), [170.0, 190.0, 210.0, 170.0])


def test_period_positional():
    # 0.9 -> 0.1 is -0.8 < -0.5, so 0.1 + 1 = 1.1; 0.3 + 1 = 1.3
    check(unwrap([0.9, 0.1, 0.3], 1.0), [0.9, 1.1, 1.3])


def test_integer_input_integer_period():
    # 270 - 360 = -90; 10 is 100 above -90 (< 180), so stays 10
    check(unwrap(np.array([0, 270, 10]), period=360), [0.0, -90.0, 10.0])


@pytest.mark.parametrize("period", [1.0, 2 * PI, 360.0])
def test_result_properties(period):
    fractions = np.array([0.05, 0.8, 0.3, 0.95, 0.1, 0.7, 0.72])
    theta = fractions * period
    result = unwrap(theta, period=period)
    # steps in periods: .75->-.25, -.5 is avoided: -.5 does not occur exactly
    # .05, .8-1=-.2, .3-1=-.7 would step -.5, so only check the general properties
    cycles = (result - theta) / period
    np.testing.assert_allclose(cycles, np.round(cycles), rtol=0, atol=1e-9)
    assert np.all(np.abs(np.diff(result)) <= period / 2 * (1 + 1e-9))
    assert result[0] == pytest.approx(theta[0])


# LOOKS WRONG: the Returns section says "jumps of period/2 eliminated", I would expect "jumps greater than period/2 removed by adding multiples of period", since larger jumps must also go and a step of size period/2 has no unique correction.

# NOT SETTLED: "array_like" does not limit the number of dimensions; for a 2-D input, which axis should be unwrapped?
