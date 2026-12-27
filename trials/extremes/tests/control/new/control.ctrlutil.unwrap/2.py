import math

import numpy as np
import pytest

from control.ctrlutil import unwrap


def check(got, expected):
    """Compare ordinary-sized results."""
    assert np.shape(got) == np.shape(expected)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-9)


def test_already_continuous_is_unchanged():
    theta = np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * np.pi
    # every step is 0.5*pi < period/2 = pi, so nothing changes
    expected = np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * np.pi
    check(unwrap(theta), expected)


def test_documented_wrapped_example():
    theta = np.array([1.0, 1.5, 0.0, 0.5, 1.0]) * np.pi
    # step 1.5pi -> 0 is -1.5pi, so add 2pi from there on: 2pi, 2.5pi, 3pi
    expected = np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * np.pi
    check(unwrap(theta), expected)


def test_upward_jump_is_removed():
    theta = np.array([-3.0, 3.0, 2.5])
    # -3 -> 3 is +6 > pi, so subtract 2pi from the later samples
    expected = np.array([-3.0, 3.0 - 2 * math.pi, 2.5 - 2 * math.pi])
    check(unwrap(theta), expected)


def test_steps_below_half_period_are_kept():
    theta = np.array([0.0, 3.0, 0.0, -3.0, 0.0])
    # every |step| = 3 < pi
    expected = np.array([0.0, 3.0, 0.0, -3.0, 0.0])
    check(unwrap(theta), expected)


def test_degrees_downward_wrap():
    theta = np.array([170.0, -170.0, -160.0])
    # -340 step: add 360 -> 190, 200
    expected = np.array([170.0, 190.0, 200.0])
    check(unwrap(theta, period=360), expected)


def test_degrees_upward_wrap():
    theta = np.array([10.0, 350.0, 340.0])
    # +340 step: subtract 360 -> -10, -20
    expected = np.array([10.0, -10.0, -20.0])
    check(unwrap(theta, period=360), expected)


def test_corrections_accumulate_over_several_turns():
    theta = np.array([0.0, 90, 180, -90, 0, 90, 180, -90, 0])
    # steady +90 per sample: 0, 90, ..., 8*90 = 720
    expected = np.arange(9) * 90.0
    check(unwrap(theta, period=360), expected)


def test_jump_of_more_than_one_period():
    theta = np.array([10.0, 740.0, 750.0])
    # 740 - 2*360 = 20; 750 - 2*360 = 30
    expected = np.array([10.0, 20.0, 30.0])
    check(unwrap(theta, period=360), expected)


def test_unit_period():
    theta = np.array([0.1, 0.9, 0.2])
    # 0.9 - 1 = -0.1; then 0.2 is 0.3 above -0.1, so it stays
    expected = np.array([0.1, -0.1, 0.2])
    check(unwrap(theta, period=1.0), expected)


def test_list_input():
    theta = [10.0, 350.0, 20.0]
    # 350 - 360 = -10; 20 is 30 above -10
    expected = np.array([10.0, -10.0, 20.0])
    check(unwrap(theta, period=360), expected)


def test_integer_array_with_default_period():
    theta = np.array([0, 6])
    # 6 - 2pi = -0.28318...
    expected = np.array([0.0, 6.0 - 2 * math.pi])
    check(unwrap(theta), expected)


def test_very_small_units():
    scale = 1e-12
    theta = np.array([1.0, 1.5, 0.0, 0.5, 1.0]) * np.pi * scale
    # same as the documented example, in units 1e12 times larger
    expected = np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * np.pi * scale
    got = unwrap(theta, period=2 * math.pi * scale)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_very_large_units():
    scale = 1e12
    theta = np.array([10.0, 350.0, 20.0]) * scale
    # [10, 350 - 360, 20] * 1e12
    expected = np.array([10.0, -10.0, 20.0]) * scale
    got = unwrap(theta, period=360 * scale)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_tiny_angles_with_default_period():
    theta = np.array([1e-12, 3e-12, 2e-12])
    # steps +2e-12 and -1e-12 are far below pi, so nothing changes
    expected = np.array([1e-12, 3e-12, 2e-12])
    got = unwrap(theta)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_second_call_with_different_period_on_same_array():
    theta = np.array([10.0, 350.0, 20.0])
    # period 360: [10, 350 - 360, 20]
    check(unwrap(theta, period=360), np.array([10.0, -10.0, 20.0]))
    # period 1000: steps +340 and -330 are below 500, so nothing changes
    check(unwrap(theta, period=1000), np.array([10.0, 350.0, 20.0]))


def test_second_call_after_changing_an_element():
    theta = np.array([10.0, 20.0, 30.0])
    check(unwrap(theta, period=360), np.array([10.0, 20.0, 30.0]))
    theta[1] = 350.0
    # [10, 350 - 360, 30]
    check(unwrap(theta, period=360), np.array([10.0, -10.0, 30.0]))


# LOOKS WRONG: "jumps of period/2 eliminated", I would expect "jumps larger than period/2 removed by adding multiples of period", since a jump of exactly period/2 is ambiguous and larger jumps are the ones to correct.

# NOT SETTLED: The axis for multidimensional input is not stated; should a 2-D array be unwrapped along the last axis, the first axis, or as a flattened sequence?
