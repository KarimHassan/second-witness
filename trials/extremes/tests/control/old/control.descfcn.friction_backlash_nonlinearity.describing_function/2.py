import numpy as np
import pytest

from control.descfcn import friction_backlash_nonlinearity


# For input A*sin(t) and A > b/2, the steady-state backlash output is
# A*sin(t) - b/2 while rising, A*sin(t) + b/2 while falling, and held in
# between. Its first harmonic divided by A, with r = 1 - b/A, is
#   Re N = (pi/2 + asin(r) + r*sqrt(1 - r**2)) / pi
#   Im N = -(b / (pi*A)) * (2 - b/A)
# Im N is negative because the output lags the input.


def test_amplitude_equal_to_backlash():
    nl = friction_backlash_nonlinearity(2)
    # r = 1 - 2/2 = 0
    # Re = (pi/2 + 0 + 0)/pi = 0.5
    # Im = -(2/(2*pi))*(2 - 1) = -1/pi
    expected = complex(0.5, -1 / np.pi)
    assert nl.describing_function(2) == pytest.approx(expected, abs=1e-9)


def test_amplitude_twice_backlash():
    nl = friction_backlash_nonlinearity(2)
    # r = 1 - 2/4 = 0.5, asin(r) = pi/6, sqrt(1 - r**2) = sqrt(3)/2
    # Re = (pi/2 + pi/6 + sqrt(3)/4)/pi = 2/3 + sqrt(3)/(4*pi)
    # Im = -(2/(4*pi))*(2 - 0.5) = -0.75/pi
    expected = complex(2 / 3 + np.sqrt(3) / (4 * np.pi), -0.75 / np.pi)
    assert nl.describing_function(4) == pytest.approx(expected, abs=1e-9)


def test_amplitude_between_half_backlash_and_backlash():
    nl = friction_backlash_nonlinearity(2)
    A = 4 / 3
    # r = 1 - 2/(4/3) = -0.5, asin(r) = -pi/6
    # Re = (pi/2 - pi/6 - sqrt(3)/4)/pi = 1/3 - sqrt(3)/(4*pi)
    # Im = -(2/(pi*4/3))*(2 - 1.5) = -0.75/pi
    expected = complex(1 / 3 - np.sqrt(3) / (4 * np.pi), -0.75 / np.pi)
    assert nl.describing_function(A) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("A", [0.1, 0.5, 0.99])
def test_amplitude_too_small_to_overcome_backlash(A):
    nl = friction_backlash_nonlinearity(2)
    # A < b/2 = 1, so the output stays at 0 and N = 0
    assert nl.describing_function(A) == pytest.approx(0, abs=1e-12)


def test_large_amplitude_approaches_unit_gain():
    nl = friction_backlash_nonlinearity(2)
    # r = 1 - 2e-6, so Re -> (pi/2 + pi/2)/pi = 1
    # Im -> -(2*2)/(pi*1e6) = -1.3e-6
    assert nl.describing_function(1e6) == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("b, A", [(0.5, 1.0), (3.0, 6.0), (10.0, 20.0)])
def test_depends_only_on_ratio_of_amplitude_to_backlash(b, A):
    nl = friction_backlash_nonlinearity(b)
    # A/b = 2 in every case, so the value matches b=2, A=4:
    # 2/3 + sqrt(3)/(4*pi) - 0.75j/pi
    expected = complex(2 / 3 + np.sqrt(3) / (4 * np.pi), -0.75 / np.pi)
    assert nl.describing_function(A) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("A", [1.2, 2.0, 3.0, 10.0])
def test_matches_first_harmonic_of_simulated_output(A):
    b = 2
    sim = friction_backlash_nonlinearity(b)
    n = 4000
    t = 2 * np.pi * np.arange(n) / n
    u = A * np.sin(t)
    # first cycle removes the start-up transient
    for x in u:
        sim(x)
    y = np.array([sim(x) for x in u])
    # N = (b1 + j*a1)/A, with b1 and a1 the sine and cosine coefficients
    b1 = 2 * np.mean(y * np.sin(t))
    a1 = 2 * np.mean(y * np.cos(t))
    expected = complex(b1, a1) / A

    nl = friction_backlash_nonlinearity(b)
    assert nl.describing_function(A) == pytest.approx(expected, abs=1e-3)


def test_independent_of_internal_state():
    nl = friction_backlash_nonlinearity(2)
    nl(5)  # moves the center away from zero
    # r = 0, so N = 0.5 - 1j/pi
    expected = complex(0.5, -1 / np.pi)
    assert nl.describing_function(2) == pytest.approx(expected, abs=1e-9)


# LOOKS WRONG: describing_function is documented to return a float, I would expect a complex value, because backlash has hysteresis and its first harmonic lags the input (e.g. 0.5 - 0.318j at A = b).
