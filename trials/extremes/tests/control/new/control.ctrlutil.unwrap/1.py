import math

import numpy as np
import pytest

from control.ctrlutil import unwrap


def check(got, expected, rtol=1e-9):
    got = np.asarray(got)
    expected = np.asarray(expected, dtype=float)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=0)


def test_already_continuous_is_unchanged():
    theta = np.array([1.0, 1.5, 2.0, 2.5, 3.0]) * np.pi
    # every step is 0.5*pi < pi, so nothing changes
    check(unwrap(theta), [np.pi, 1.5*np.pi, 2*np.pi, 2.5*np.pi, 3*np.pi])


def test_documented_wrapped_example():
    theta = np.array([1.0, 1.5, 0.0, 0.5, 1.0]) * np.pi
    # step 1.5pi -> 0 is -1.5pi; add 2pi from there on: 2pi, 2.5pi, 3pi
    check(unwrap(theta), [np.pi, 1.5*np.pi, 2*np.pi, 2.5*np.pi, 3*np.pi])


def test_downward_wrap():
    # step is +6 > pi; subtract 2pi: 3 - 2pi
    check(unwrap(np.array([-3.0, 3.0])), [-3.0, 3.0 - 2*math.pi])


def test_degrees_period():
    theta = np.array([170.0, -170.0, -150.0])
    # step -340 -> +20; -170+360 = 190, -150+360 = 210
    check(unwrap(theta, period=360), [170.0, 190.0, 210.0])


def test_repeated_wraps_accumulate():
    theta = np.array([100.0, 220.0, 340.0, 100.0, 220.0, 340.0, 100.0])
    # steps of -240 become +120; offsets 0,0,0,360,360,360,720
    # 100+360=460, 220+360=580, 340+360=700, 100+720=820
    check(unwrap(theta, period=360),
          [100.0, 220.0, 340.0, 460.0, 580.0, 700.0, 820.0])


def test_jump_of_several_periods():
    theta = np.array([10.0, 735.0, 740.0])
    # 735 - 2*360 = 15; 740 - 2*360 = 20
    check(unwrap(theta, period=360), [10.0, 15.0, 20.0])


def test_list_input():
    # step 5 > pi; 6 - 2pi
    check(unwrap([1.0, 6.0]), [1.0, 6.0 - 2*math.pi])


def test_integer_input_with_default_period():
    # step 5 > pi; 6 - 2pi (not an integer)
    check(unwrap(np.array([1, 6])), [1.0, 6.0 - 2*math.pi])


def test_very_small_units():
    theta = np.array([1.0, 1.5, 0.0, 0.5, 1.0]) * 1e-12
    # period 2e-12; step -1.5e-12 -> +0.5e-12
    check(unwrap(theta, period=2e-12),
          [1e-12, 1.5e-12, 2e-12, 2.5e-12, 3e-12])


def test_very_large_units():
    theta = np.array([170.0, -170.0, -150.0]) * 1e12
    # period 360e12; -170e12+360e12 = 190e12, -150e12+360e12 = 210e12
    check(unwrap(theta, period=360e12), [170e12, 190e12, 210e12])


def test_very_small_continuous_angles_default_period():
    theta = np.array([1e-12, 2e-12, 3e-12])
    # steps of 1e-12 are far below pi, so nothing changes
    check(unwrap(theta), [1e-12, 2e-12, 3e-12], rtol=1e-6)


def test_second_call_with_changed_period():
    theta = np.array([1.0, 6.0, 7.0])
    # period 2pi: step 5 > pi, so subtract 2pi from 6 and 7
    check(unwrap(theta, period=2*math.pi),
          [1.0, 6.0 - 2*math.pi, 7.0 - 2*math.pi])
    # period 20: steps 5 and 1 are < 10, so unchanged
    check(unwrap(theta, period=20.0), [1.0, 6.0, 7.0])


def test_second_call_with_changed_angle():
    theta = np.array([170.0, -170.0])
    # -170 + 360 = 190
    check(unwrap(theta, period=360), [170.0, 190.0])
    theta = np.array([170.0, 160.0])
    # step -10 is continuous
    check(unwrap(theta, period=360), [170.0, 160.0])


# LOOKS WRONG: "jumps of period/2 eliminated", I would expect "jumps larger than period/2 removed by adding multiples of period", since the wording does not say that larger jumps are the ones corrected.
# NOT SETTLED: For multidimensional angle arrays, which axis should be unwrapped, or should such input be rejected?
