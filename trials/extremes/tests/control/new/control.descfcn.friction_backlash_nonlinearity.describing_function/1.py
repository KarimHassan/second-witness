import numpy as np
import pytest

from control.descfcn import friction_backlash_nonlinearity

# Expected values follow from the documented behaviour (play of total width b).
# For input A*sin(wt) with A > b/2, the first Fourier harmonic of the output,
# divided by A, is (with x = b/A):
#   Re = (pi/2 + asin(1 - x) + (1 - x)*sqrt(1 - (1 - x)**2)) / pi
#   Im = -(2*x/pi) * (1 - x/2)      (negative because the output lags)
# For A < b/2 the output never leaves 0, so the describing function is 0.


def test_amplitude_equal_to_backlash():
    nl = friction_backlash_nonlinearity(2)
    # x = 2/2 = 1: Re = (pi/2 + 0 + 0)/pi = 0.5; Im = -(2/pi)*(1/2) = -1/pi
    expected = 0.5 - 1j / np.pi
    np.testing.assert_allclose(nl.describing_function(2), expected, rtol=1e-6)


def test_amplitude_twice_backlash():
    nl = friction_backlash_nonlinearity(2)
    # x = 2/4 = 0.5
    # Re = (pi/2 + pi/6 + 0.5*sqrt(3)/2)/pi = 2/3 + sqrt(3)/(4*pi)
    # Im = -(2*0.5/pi)*(1 - 0.25) = -0.75/pi
    expected = 2 / 3 + np.sqrt(3) / (4 * np.pi) - 0.75j / np.pi
    np.testing.assert_allclose(nl.describing_function(4), expected, rtol=1e-6)


def test_amplitude_smaller_than_backlash_but_above_half():
    nl = friction_backlash_nonlinearity(3)
    # x = 3/2 = 1.5
    # Re = (pi/2 - pi/6 - 0.5*sqrt(3)/2)/pi = 1/3 - sqrt(3)/(4*pi)
    # Im = -(2*1.5/pi)*(1 - 0.75) = -0.75/pi
    expected = 1 / 3 - np.sqrt(3) / (4 * np.pi) - 0.75j / np.pi
    np.testing.assert_allclose(nl.describing_function(2), expected, rtol=1e-6)


@pytest.mark.parametrize("A", [0.1, 0.5, 0.99])
def test_amplitude_inside_deadband_gives_zero(A):
    nl = friction_backlash_nonlinearity(2)
    # A < b/2 = 1: the output stays at 0
    assert nl.describing_function(A) == 0


def test_zero_backlash_is_unit_gain():
    nl = friction_backlash_nonlinearity(0)
    # x = 0: Re = (pi/2 + pi/2 + 0)/pi = 1; Im = 0
    np.testing.assert_allclose(nl.describing_function(3), 1.0, rtol=1e-6)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_change_of_units_leaves_value_unchanged(scale):
    nl = friction_backlash_nonlinearity(2 * scale)
    # x = (2*scale)/(2*scale) = 1: 0.5 - 1j/pi, independent of the units
    expected = 0.5 - 1j / np.pi
    np.testing.assert_allclose(
        nl.describing_function(2 * scale), expected, rtol=1e-6)


def test_very_large_amplitude_gives_very_small_phase_lag():
    nl = friction_backlash_nonlinearity(1.0)
    got = nl.describing_function(1e10)
    # x = 1e-10: Im = -(2e-10/pi)*(1 - 5e-11)
    expected_imag = -(2e-10 / np.pi) * (1 - 5e-11)
    np.testing.assert_allclose(np.imag(got), expected_imag, rtol=1e-6)
    # Re = 1 - O(x**1.5), which is 1 to within about 1e-15
    np.testing.assert_allclose(np.real(got), 1.0, rtol=1e-6)


def test_second_call_with_new_amplitude():
    nl = friction_backlash_nonlinearity(2)
    # x = 1: 0.5 - 1j/pi
    np.testing.assert_allclose(
        nl.describing_function(2), 0.5 - 1j / np.pi, rtol=1e-6)
    # x = 0.5: 2/3 + sqrt(3)/(4*pi) - 0.75j/pi
    expected = 2 / 3 + np.sqrt(3) / (4 * np.pi) - 0.75j / np.pi
    np.testing.assert_allclose(nl.describing_function(4), expected, rtol=1e-6)
    # A = 0.5 < b/2 = 1: zero
    assert nl.describing_function(0.5) == 0


def test_result_does_not_depend_on_internal_state():
    nl = friction_backlash_nonlinearity(2)
    nl(10.0)  # moves the center to 10 - 1 = 9
    # x = 1: 0.5 - 1j/pi
    np.testing.assert_allclose(
        nl.describing_function(2), 0.5 - 1j / np.pi, rtol=1e-6)


@pytest.mark.parametrize("A", [1.25, 3.0, 10.0])
def test_matches_first_harmonic_of_simulated_output(A):
    b = 2.0
    simulated = friction_backlash_nonlinearity(b)
    n = 20000
    theta = 2 * np.pi * (np.arange(n) + 0.5) / n
    u = A * np.sin(theta)
    for value in u:  # first period removes the start-up transient
        simulated(value)
    y = np.array([simulated(value) for value in u])
    # N = (b1 + 1j*a1)/A, b1 = 2*mean(y*sin), a1 = 2*mean(y*cos)
    expected = 2 * np.mean(y * (np.sin(theta) + 1j * np.cos(theta))) / A

    got = friction_backlash_nonlinearity(b).describing_function(A)
    np.testing.assert_allclose(got, expected, rtol=1e-4)


# LOOKS WRONG: describing_function is documented to return a float, but I would expect a complex value, because backlash has hysteresis and its first harmonic lags the input by a nonzero phase for A > b/2.
