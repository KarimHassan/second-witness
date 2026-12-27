import numpy as np
import pytest

from control.descfcn import relay_hysteresis_nonlinearity

# For A > c, with input A*sin(t), the relay switches to +b when A*sin(t) = c
# and to -b when A*sin(t) = -c.  The output is a square wave of height b that
# lags by asin(c/A).  Its first harmonic divided by A is (FBS2e, Example 10.12)
#     N(A) = 4*b/(pi*A) * (sqrt(1 - (c/A)**2) - 1j*c/A)


def check(got, real, imag):
    # Real and imaginary parts are compared separately, so that a small part
    # is not hidden by a large one.
    np.testing.assert_allclose(np.real(got), real, rtol=1e-6, atol=0)
    np.testing.assert_allclose(np.imag(got), imag, rtol=1e-6, atol=0)


def test_half_ratio():
    F = relay_hysteresis_nonlinearity(1, 1)
    # c/A = 1/2, 4*1/(pi*2) = 2/pi
    # real = 2/pi * sqrt(3)/2 = sqrt(3)/pi
    # imag = -2/pi * 1/2 = -1/pi
    check(F.describing_function(2), np.sqrt(3) / np.pi, -1 / np.pi)


def test_three_four_five_ratio():
    F = relay_hysteresis_nonlinearity(3, 3)
    # c/A = 0.6, sqrt(1 - 0.36) = 0.8, 4*3/(pi*5) = 2.4/pi
    # real = 2.4*0.8/pi = 1.92/pi
    # imag = -2.4*0.6/pi = -1.44/pi
    check(F.describing_function(5), 1.92 / np.pi, -1.44 / np.pi)


def test_b_differs_from_c():
    F = relay_hysteresis_nonlinearity(2, 5)
    # c/A = 5/13, sqrt(1 - 25/169) = 12/13, 4*2/(pi*13) = 8/(13*pi)
    # real = 8/(13*pi) * 12/13 = 96/(169*pi)
    # imag = -8/(13*pi) * 5/13 = -40/(169*pi)
    check(F.describing_function(13), 96 / (169 * np.pi), -40 / (169 * np.pi))


def test_amplitude_just_above_threshold():
    F = relay_hysteresis_nonlinearity(1, 1)
    A = 1.25
    # c/A = 0.8, sqrt(1 - 0.64) = 0.6, 4/(pi*1.25) = 3.2/pi
    # real = 3.2*0.6/pi = 1.92/pi
    # imag = -3.2*0.8/pi = -2.56/pi
    check(F.describing_function(A), 1.92 / np.pi, -2.56 / np.pi)


def test_very_large_signal_units_give_very_small_result():
    F = relay_hysteresis_nonlinearity(1, 3e12)
    # c/A = 0.6, 4*1/(pi*5e12) = 8e-13/pi
    # real = 8e-13*0.8/pi = 6.4e-13/pi
    # imag = -8e-13*0.6/pi = -4.8e-13/pi
    check(F.describing_function(5e12), 6.4e-13 / np.pi, -4.8e-13 / np.pi)


def test_very_small_signal_units_give_very_large_result():
    F = relay_hysteresis_nonlinearity(1, 3e-12)
    # c/A = 0.6, 4*1/(pi*5e-12) = 8e11/pi
    # real = 8e11*0.8/pi = 6.4e11/pi
    # imag = -8e11*0.6/pi = -4.8e11/pi
    check(F.describing_function(5e-12), 6.4e11 / np.pi, -4.8e11 / np.pi)


def test_very_small_output_bound():
    F = relay_hysteresis_nonlinearity(3e-12, 3)
    # c/A = 0.6, 4*3e-12/(pi*5) = 2.4e-12/pi
    # real = 2.4e-12*0.8/pi = 1.92e-12/pi
    # imag = -2.4e-12*0.6/pi = -1.44e-12/pi
    check(F.describing_function(5), 1.92e-12 / np.pi, -1.44e-12 / np.pi)


def test_very_large_output_bound():
    F = relay_hysteresis_nonlinearity(3e12, 3)
    # c/A = 0.6, 4*3e12/(pi*5) = 2.4e12/pi
    # real = 2.4e12*0.8/pi = 1.92e12/pi
    # imag = -2.4e12*0.6/pi = -1.44e12/pi
    check(F.describing_function(5), 1.92e12 / np.pi, -1.44e12 / np.pi)


def test_amplitude_much_larger_than_hysteresis():
    F = relay_hysteresis_nonlinearity(1, 1)
    # c/A = 1e-12, sqrt(1 - 1e-24) = 1 to double precision
    # real = 4/(pi*1e12) = 4e-12/pi
    # imag = -4e-12/pi * 1e-12 = -4e-24/pi
    check(F.describing_function(1e12), 4e-12 / np.pi, -4e-24 / np.pi)


def test_second_call_with_new_amplitude():
    F = relay_hysteresis_nonlinearity(3, 3)
    # A = 5: real = 1.92/pi, imag = -1.44/pi (as above)
    check(F.describing_function(5), 1.92 / np.pi, -1.44 / np.pi)
    # A = 6: c/A = 0.5, 4*3/(pi*6) = 2/pi
    # real = 2/pi * sqrt(3)/2 = sqrt(3)/pi, imag = -2/pi * 0.5 = -1/pi
    check(F.describing_function(6), np.sqrt(3) / np.pi, -1 / np.pi)
    # back to A = 5
    check(F.describing_function(5), 1.92 / np.pi, -1.44 / np.pi)


def test_describing_function_unaffected_by_hysteresis_state():
    F = relay_hysteresis_nonlinearity(3, 3)
    # c/A = 0.6: real = 1.92/pi, imag = -1.44/pi, whichever branch is active
    F(10)
    check(F.describing_function(5), 1.92 / np.pi, -1.44 / np.pi)
    F(-10)
    check(F.describing_function(5), 1.92 / np.pi, -1.44 / np.pi)


# LOOKS WRONG: the return type of describing_function is stated as float, but it should be complex, since a hysteretic relay has phase lag and N(A) has imaginary part -4*b*c/(pi*A**2).
# LOOKS WRONG: c is called the "width of hysteresis region", but the region is stated as -c <= x <= c, so c is the half-width (switching threshold) and the full width is 2c.

# NOT SETTLED: for 0 < A < c the relay never switches, so should describing_function return nan (undefined), zero, or something else?
