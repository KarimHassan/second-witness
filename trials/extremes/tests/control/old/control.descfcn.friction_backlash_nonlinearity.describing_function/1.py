import numpy as np
import pytest

from control.descfcn import friction_backlash_nonlinearity

# For backlash of total width b (half-width b/2) driven by u = A sin(t), the
# first harmonic of the output divided by A is, for A > b/2:
#   x  = 1 - b/A
#   Re = (pi/2 + asin(x) + x*sqrt(1 - x^2)) / pi
#   Im = -(b/(pi*A)) * (2 - b/A)
# For A < b/2 the output never moves from its initial value of 0, so N = 0.


def test_amplitude_equal_to_backlash():
    N = friction_backlash_nonlinearity(2).describing_function(2)
    # x = 0: Re = (pi/2)/pi = 0.5; Im = -(2/(2 pi))*(2 - 1) = -1/pi
    assert N == pytest.approx(0.5 - 1j / np.pi)


def test_amplitude_twice_backlash():
    N = friction_backlash_nonlinearity(2).describing_function(4)
    # x = 0.5: Re = (pi/2 + pi/6 + 0.5*sqrt(3)/2)/pi = 2/3 + sqrt(3)/(4 pi)
    # Im = -(2/(4 pi))*(2 - 0.5) = -3/(4 pi)
    expected = 2 / 3 + np.sqrt(3) / (4 * np.pi) - 3j / (4 * np.pi)
    assert N == pytest.approx(expected)


def test_amplitude_below_backlash_but_above_half():
    N = friction_backlash_nonlinearity(2).describing_function(4 / 3)
    # x = -0.5: Re = (pi/2 - pi/6 - 0.5*sqrt(3)/2)/pi = 1/3 - sqrt(3)/(4 pi)
    # Im = -(1.5/pi)*(2 - 1.5) = -3/(4 pi)
    expected = 1 / 3 - np.sqrt(3) / (4 * np.pi) - 3j / (4 * np.pi)
    assert N == pytest.approx(expected)


@pytest.mark.parametrize("A", [0.1, 0.5, 0.99])
def test_zero_when_input_cannot_overcome_backlash(A):
    # b/2 = 1 and A < 1, so the output stays at 0
    N = friction_backlash_nonlinearity(2).describing_function(A)
    assert N == pytest.approx(0, abs=1e-12)


def test_large_amplitude_approaches_unity_gain():
    N = friction_backlash_nonlinearity(1).describing_function(1e6)
    # b/A = 1e-6: Re is about 1, Im is about -2e-6/pi
    assert N.real == pytest.approx(1, abs=1e-5)
    assert N.imag == pytest.approx(-2e-6 / np.pi, rel=1e-3)


def test_output_lags_input():
    N = friction_backlash_nonlinearity(1).describing_function(3)
    # hysteresis delays the output, so the phase is negative
    assert N.imag < 0
    assert N.real > 0


@pytest.mark.parametrize("scale", [0.01, 7.0, 250.0])
def test_depends_only_on_ratio_of_amplitude_to_backlash(scale):
    reference = friction_backlash_nonlinearity(1).describing_function(1.7)
    N = friction_backlash_nonlinearity(scale).describing_function(1.7 * scale)
    assert N == pytest.approx(reference)


@pytest.mark.parametrize("b, A", [(2, 1.2), (2, 3), (0.5, 2), (3, 10)])
def test_matches_fundamental_of_documented_behaviour(b, A):
    n = 20000
    theta = 2 * np.pi * np.arange(n) / n
    u = A * np.sin(theta)
    center = 0.0
    y = np.zeros(n)
    # first period removes the start-up transient; the second is kept
    for _ in range(2):
        for i, value in enumerate(u):
            if value - center > b / 2:
                center = value - b / 2
            elif value - center < -b / 2:
                center = value + b / 2
            y[i] = center
    # N = (b1 + j a1)/A, with b1 and a1 the sine and cosine coefficients
    expected = 2 / (n * A) * (
        np.sum(y * np.sin(theta)) + 1j * np.sum(y * np.cos(theta)))
    N = friction_backlash_nonlinearity(b).describing_function(A)
    assert N == pytest.approx(expected, abs=2e-3)


def test_independent_of_internal_state():
    nl = friction_backlash_nonlinearity(2)
    before = nl.describing_function(3)
    nl(10)
    after = nl.describing_function(3)
    assert after == pytest.approx(before)


def test_does_not_disturb_internal_state():
    nl = friction_backlash_nonlinearity(2)
    assert nl(2) == pytest.approx(1)  # center = 2 - 1
    nl.describing_function(5)
    assert nl(1) == pytest.approx(1)  # within 1 of the center, unchanged

# LOOKS WRONG: describing_function is documented to return a float, but I would expect a complex value for A > b/2, because backlash has hysteresis and so a phase lag.
