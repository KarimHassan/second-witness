import math

import numpy as np
import pytest

from control.ctrlutil import unwrap

PI = math.pi


def check(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == np.shape(expected)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


def test_example_already_continuous():
    # All steps are +0.5*pi, below period/2 = pi, so nothing changes
    theta = np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * PI
    # expected = [1, 1.5, 2, 2.5, 3]*pi
    check(unwrap(theta), np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * PI)


def test_example_wrapped():
    theta = np.array([1.0, 1.5, 0.0, 0.5, 1.0]) * PI
    # step 1.5pi -> 0 is -1.5pi, so add 2pi from there on:
    # 0+2 = 2, 0.5+2 = 2.5, 1+2 = 3 (times pi)
    check(unwrap(theta), np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * PI)


def test_upward_jump_is_removed():
    # step 0.25 -> 1.75 (pi) is +1.5pi, so subtract 2pi:
    # 1.75-2 = -0.25, 1.5-2 = -0.5
    theta = np.array([0.5, 0.25, 1.75, 1.5]) * PI
    check(unwrap(theta), np.array([0.5, 0.25, -0.25, -0.5]) * PI)


def test_repeated_wraps_accumulate():
    theta = [0.0, 2.0, -2.0, 0.0, 2.0, -2.0]
    expected = [
        0.0,
        2.0,
        -2.0 + 2 * PI,  # step -4 < -pi: offset +2pi
        0.0 + 2 * PI,   # step +2: offset unchanged
        2.0 + 2 * PI,   # step +2: offset unchanged
        -2.0 + 4 * PI,  # step -4: offset +4pi
    ]
    check(unwrap(theta), expected)


def test_jump_spanning_several_periods():
    # step is 4.25*2pi = 8.5pi; removing 4 periods (8pi) leaves 0.5pi
    theta = [0.0, 8.5 * PI]
    # expected second value = 8.5pi - 8pi = 0.5pi
    check(unwrap(theta), [0.0, 0.5 * PI])


def test_jump_just_below_half_period_is_kept():
    # step 3.0 < pi = 3.14159..., so it is not a wrap
    check(unwrap([0.0, 3.0, 0.0]), [0.0, 3.0, 0.0])


def test_jump_just_above_half_period_is_removed():
    # step 3.3 > pi, so the second value becomes 3.3 - 2pi
    check(unwrap([0.0, 3.3]), [0.0, 3.3 - 2 * PI])


def test_period_in_degrees():
    theta = [170.0, -170.0, -150.0, 170.0]
    # -170+360 = 190; -150+360 = 210; 210 -> 170 is a step of -40, so 170
    check(unwrap(theta, period=360), [170.0, 190.0, 210.0, 170.0])


def test_small_period():
    theta = [0.1, 0.4, 0.9, 0.2]
    # period 1: 0.4 -> 0.9 is +0.5 boundary-free only if not exactly half;
    # use the next test values instead
    theta = [0.1, 0.4, 0.8, 0.1]
    # steps: +0.3, +0.4 (kept), -0.7 (add 1): 0.1+1 = 1.1
    check(unwrap(theta, period=1.0), [0.1, 0.4, 0.8, 1.1])


def test_first_value_outside_principal_range_is_kept():
    # start at 10 rad; step to 10.5 is 0.5, so no change
    check(unwrap([10.0, 10.5]), [10.0, 10.5])


def test_integer_input_with_default_period():
    # step 3 -> -3 is -6 < -pi, so -3 + 2pi = 3.28318...
    check(unwrap([3, -3]), [3.0, -3.0 + 2 * PI])


def test_integer_input_with_integer_period():
    # -170 + 360 = 190
    check(unwrap(np.array([170, -170]), period=360), [170, 190])


@pytest.mark.parametrize("period", [2 * PI, 360.0, 5.0])
def test_recovers_wrapped_ramp(period):
    # true curve steps by 0.3*period, below period/2
    truth = 0.3 * period * np.arange(20)
    # wrapped into [0, period); first value is 0, same as truth
    wrapped = np.mod(truth, period)
    check(unwrap(wrapped, period=period), truth)

# LOOKS WRONG: the Returns section says "jumps of period/2 eliminated"; I would expect "jumps greater than period/2 removed by adding multiples of period", since a continuous curve can still have smaller steps and it is the larger ones that indicate wrapping.
# NOT SETTLED: the axis for multidimensional input; should a 2-D array be unwrapped along the last axis, along the first, or as one flattened sequence?
