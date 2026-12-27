import numpy as np
import pytest

from control.descfcn import friction_backlash_nonlinearity

# The documented behaviour is a play operator with half-width c = b/2.
# For x = A sin(wt) with A > b/2, the fundamental of its steady-state output,
# divided by A, is (with r = 1 - b/A):
#   Re N = (pi/2 + asin(r) + r*sqrt(1 - r^2)) / pi
#   Im N = -(b / (pi*A)) * (2 - b/A)      (negative: the output lags the input)
# For A < b/2 the output never moves, so N = 0.


def check(got, expected):
    got = complex(got)
    # Real and imaginary parts are compared separately so that a small part
    # is not hidden by a large one.
    np.testing.assert_allclose(got.real, expected.real, rtol=1e-6)
    np.testing.assert_allclose(got.imag, expected.imag, rtol=1e-6)


@pytest.mark.parametrize("b, A, expected", [
    # r = 0: Re = (pi/2)/pi = 0.5; Im = -(1/pi)*(2 - 1) = -1/pi
    (3.0, 3.0, complex(0.5, -1 / np.pi)),
    # r = 0.5: Re = (pi/2 + pi/6 + 0.5*sqrt(3)/2)/pi = 2/3 + sqrt(3)/(4 pi)
    #          Im = -(0.5/pi)*(2 - 0.5) = -3/(4 pi)
    (2.0, 4.0, complex(2 / 3 + np.sqrt(3) / (4 * np.pi), -3 / (4 * np.pi))),
    # r = -0.5: Re = (pi/2 - pi/6 - 0.5*sqrt(3)/2)/pi = 1/3 - sqrt(3)/(4 pi)
    #           Im = -(1.5/pi)*(2 - 1.5) = -3/(4 pi)
    (3.0, 2.0, complex(1 / 3 - np.sqrt(3) / (4 * np.pi), -3 / (4 * np.pi))),
])
def test_ordinary_amplitudes(b, A, expected):
    nl = friction_backlash_nonlinearity(b)
    check(nl.describing_function(A), expected)


@pytest.mark.parametrize("A", [0.1, 0.5, 0.9])
def test_amplitude_too_small_to_overcome_backlash(A):
    # A < b/2 = 1: the output is constant, so there is no fundamental
    nl = friction_backlash_nonlinearity(2.0)
    assert complex(nl.describing_function(A)) == 0


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_units(scale):
    # N depends only on b/A. Here b/A = 0.5, as in the r = 0.5 case:
    # Re = 2/3 + sqrt(3)/(4 pi); Im = -3/(4 pi)
    nl = friction_backlash_nonlinearity(2.0 * scale)
    expected = complex(2 / 3 + np.sqrt(3) / (4 * np.pi), -3 / (4 * np.pi))
    check(nl.describing_function(4.0 * scale), expected)


def test_very_large_amplitude_ratio_gives_very_small_phase_lag():
    # b/A = 1e-12: Re = 1 - O((b/A)^1.5), which is 1 to within 1e-6
    # Im = -(1e-12/pi)*(2 - 1e-12)
    nl = friction_backlash_nonlinearity(1.0)
    expected = complex(1.0, -(1e-12 / np.pi) * (2 - 1e-12))
    check(nl.describing_function(1e12), expected)


def test_second_call_with_new_amplitude():
    nl = friction_backlash_nonlinearity(2.0)
    # b/A = 1: Re = 0.5; Im = -1/pi
    check(nl.describing_function(2.0), complex(0.5, -1 / np.pi))
    # b/A = 0.5: Re = 2/3 + sqrt(3)/(4 pi); Im = -3/(4 pi)
    check(nl.describing_function(4.0),
          complex(2 / 3 + np.sqrt(3) / (4 * np.pi), -3 / (4 * np.pi)))
    # A = 0.5 < b/2 = 1: N = 0
    assert complex(nl.describing_function(0.5)) == 0


def test_result_does_not_depend_on_internal_center():
    nl = friction_backlash_nonlinearity(2.0)
    nl(10.0)  # moves the center of the mechanism
    # b/A = 1: Re = 0.5; Im = -1/pi
    check(nl.describing_function(2.0), complex(0.5, -1 / np.pi))


# LOOKS WRONG: describing_function is documented to return a float, but I would expect a complex value, because the documented backlash has hysteresis and its fundamental lags the input (Im N = -(b/(pi*A))*(2 - b/A) for A > b/2).
