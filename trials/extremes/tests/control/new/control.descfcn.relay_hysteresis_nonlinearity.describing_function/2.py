import numpy as np
import pytest

from control.descfcn import relay_hysteresis_nonlinearity

# For x = A sin(t) with A > c, the relay switches to +b at t0 = asin(c/A)
# and to -b at pi + t0. The output is a square wave of height b lagging by t0.
# Its fundamental has amplitude 4b/pi, so
#   N(A) = 4b/(pi A) * (sqrt(1 - (c/A)^2) - 1j c/A)


def check(got, real, imag):
    # Compare the parts separately so that a small part cannot hide
    # behind a large one.
    np.testing.assert_allclose(np.real(got), real, rtol=1e-6)
    np.testing.assert_allclose(np.imag(got), imag, rtol=1e-6)


def test_ordinary_amplitude():
    F = relay_hysteresis_nonlinearity(1, 1)
    # real = 4/(2 pi) * sqrt(1 - 1/4) = 0.6366197724 * 0.8660254038 = 0.5513288954
    # imag = -4/(2 pi) * 1/2 = -0.3183098862
    check(F.describing_function(2), 0.5513288954217921, -0.3183098861837907)


def test_three_four_five_triangle():
    F = relay_hysteresis_nonlinearity(2, 3)
    # c/A = 3/5, sqrt(1 - 9/25) = 4/5, 4b/(pi A) = 8/(5 pi)
    # real = 8/(5 pi) * 4/5 = 32/(25 pi)
    # imag = -8/(5 pi) * 3/5 = -24/(25 pi)
    check(F.describing_function(5), 32 / (25 * np.pi), -24 / (25 * np.pi))


@pytest.mark.parametrize("A", [1.01, 1.5, 3.0, 10.0])
def test_magnitude_and_phase(A):
    b, c = 3.0, 1.0
    got = relay_hysteresis_nonlinearity(b, c).describing_function(A)
    # |N| = 4b/(pi A) = 12/(pi A)
    np.testing.assert_allclose(np.abs(got), 12 / (np.pi * A), rtol=1e-6)
    # phase = -asin(c/A) = -asin(1/A), a lag
    np.testing.assert_allclose(np.angle(got), -np.arcsin(1 / A), rtol=1e-6)


def test_very_small_result_from_large_input_units():
    F = relay_hysteresis_nonlinearity(1, 1e12)
    # real = 4/(pi * 2e12) * sqrt(3)/2 = sqrt(3)/(pi * 1e12)
    # imag = -4/(pi * 2e12) * 1/2 = -1/(pi * 1e12)
    check(F.describing_function(2e12),
          np.sqrt(3) / (np.pi * 1e12), -1 / (np.pi * 1e12))


def test_very_large_result_from_small_input_units():
    F = relay_hysteresis_nonlinearity(1, 1e-12)
    # real = 4/(pi * 2e-12) * sqrt(3)/2 = sqrt(3) * 1e12/pi
    # imag = -4/(pi * 2e-12) * 1/2 = -1e12/pi
    check(F.describing_function(2e-12),
          np.sqrt(3) * 1e12 / np.pi, -1e12 / np.pi)


def test_very_small_output_bound():
    F = relay_hysteresis_nonlinearity(1e-12, 3)
    # real = 4e-12/(5 pi) * 4/5 = 16e-12/(25 pi)
    # imag = -4e-12/(5 pi) * 3/5 = -12e-12/(25 pi)
    check(F.describing_function(5),
          16e-12 / (25 * np.pi), -12e-12 / (25 * np.pi))


def test_very_large_output_bound():
    F = relay_hysteresis_nonlinearity(1e12, 3)
    # real = 4e12/(5 pi) * 4/5 = 16e12/(25 pi)
    # imag = -4e12/(5 pi) * 3/5 = -12e12/(25 pi)
    check(F.describing_function(5),
          16e12 / (25 * np.pi), -12e12 / (25 * np.pi))


def test_amplitude_much_larger_than_hysteresis():
    F = relay_hysteresis_nonlinearity(1, 1)
    # real = 4/(pi * 1e12) * sqrt(1 - 1e-24), which is 4/(pi * 1e12)
    # imag = -4/(pi * 1e12) * 1e-12 = -4/(pi * 1e24)
    check(F.describing_function(1e12),
          4 / (np.pi * 1e12), -4 / (np.pi * 1e24))


def test_second_call_with_new_amplitude():
    F = relay_hysteresis_nonlinearity(2, 3)
    # A = 5: 32/(25 pi) - 24j/(25 pi)
    check(F.describing_function(5), 32 / (25 * np.pi), -24 / (25 * np.pi))
    # A = 6: c/A = 1/2, 4b/(pi A) = 4/(3 pi)
    # real = 4/(3 pi) * sqrt(3)/2 = 2 sqrt(3)/(3 pi)
    # imag = -4/(3 pi) * 1/2 = -2/(3 pi)
    check(F.describing_function(6),
          2 * np.sqrt(3) / (3 * np.pi), -2 / (3 * np.pi))
    # Back to A = 5 gives the first value again
    check(F.describing_function(5), 32 / (25 * np.pi), -24 / (25 * np.pi))


def test_call_unaffected_by_relay_state():
    F = relay_hysteresis_nonlinearity(2, 3)
    # Switching the relay changes its branch, not its describing function
    F(10)
    check(F.describing_function(5), 32 / (25 * np.pi), -24 / (25 * np.pi))
    F(-10)
    check(F.describing_function(5), 32 / (25 * np.pi), -24 / (25 * np.pi))


# LOOKS WRONG: the return value is documented as "float", I would expect "complex", because hysteresis causes a phase lag of asin(c/A) and so a nonzero imaginary part.
# LOOKS WRONG: c is documented as the "Width of hysteresis region", I would expect "half-width" (or switching threshold), because the stated region -c <= x <= c has width 2c.

# NOT SETTLED: amplitudes A < c never switch the relay, so should the method return NaN, zero or something else?
