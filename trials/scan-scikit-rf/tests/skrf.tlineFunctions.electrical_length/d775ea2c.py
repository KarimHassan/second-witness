import numpy as np
import pytest

from skrf.tlineFunctions import electrical_length


def test_scalar_lossless_radians():
    # theta = gamma * d = 2j * 3 = 6j
    result = electrical_length(2j, 1e9, 3.0)
    np.testing.assert_allclose(result, 6j)


def test_scalar_lossy_radians():
    # theta = (0.5 + 4j) * 2 = 1 + 8j
    result = electrical_length(0.5 + 4j, 1e9, 2.0)
    np.testing.assert_allclose(result, 1 + 8j)


def test_default_is_radians():
    # theta = (pi/2 j) * 1 = 1.5707963267948966j
    default = electrical_length(1j * np.pi / 2, 1e9, 1.0)
    explicit = electrical_length(1j * np.pi / 2, 1e9, 1.0, deg=False)
    np.testing.assert_allclose(default, 1j * np.pi / 2)
    np.testing.assert_allclose(explicit, 1j * np.pi / 2)


def test_degrees_quarter_wave():
    # theta = (pi/2 j) * 1 rad = (pi/2) * 180/pi j = 90j deg
    result = electrical_length(1j * np.pi / 2, 1e9, 1.0, deg=True)
    np.testing.assert_allclose(result, 90j)


def test_degrees_more_than_one_turn_is_not_wrapped():
    # theta = 5*pi j * 1 rad = 5 * 180 j = 900j deg
    result = electrical_length(5j * np.pi, 1e9, 1.0, deg=True)
    np.testing.assert_allclose(result, 900j)


def test_callable_gamma_receives_frequency_in_hz():
    received = []

    def gamma(f):
        received.append(f)
        return 1j * f * 1e-9

    # gamma(2e9) = 2j; theta = 2j * 0.25 = 0.5j
    result = electrical_length(gamma, 2e9, 0.25)
    np.testing.assert_allclose(result, 0.5j)
    assert received
    for f in received:
        np.testing.assert_allclose(f, 2e9)


def test_callable_gamma_array_frequency():
    c = 299792458.0

    def gamma(f):
        return 1j * 2 * np.pi * f / c

    f = np.array([c / 4, c / 2, c])
    # d = 1 m, wavelengths are 4, 2, 1 m
    # theta = 2*pi*f/c * d = [pi/2, pi, 2*pi] j
    result = electrical_length(gamma, f, 1.0)
    np.testing.assert_allclose(result, 1j * np.array([np.pi / 2, np.pi, 2 * np.pi]))


def test_callable_gamma_array_frequency_degrees():
    c = 299792458.0

    def gamma(f):
        return 1j * 2 * np.pi * f / c

    f = np.array([c / 4, c / 2, c])
    # theta = 360 * f * d / c = [90, 180, 360] j deg
    result = electrical_length(gamma, f, 1.0, deg=True)
    np.testing.assert_allclose(result, np.array([90j, 180j, 360j]))


def test_array_gamma():
    gamma = np.array([1j, 0.1 + 2j, 0.2 + 3j])
    f = np.array([1e9, 2e9, 3e9])
    # theta = gamma * 2 = [2j, 0.2 + 4j, 0.4 + 6j]
    result = electrical_length(gamma, f, 2.0)
    np.testing.assert_allclose(result, np.array([2j, 0.2 + 4j, 0.4 + 6j]))


def test_array_length():
    d = np.array([0.5, 1.0, 2.0])
    # theta = 4j * d = [2j, 4j, 8j]
    result = electrical_length(4j, 1e9, d)
    np.testing.assert_allclose(result, np.array([2j, 4j, 8j]))


@pytest.mark.parametrize("sign", [1, -1])
def test_sign_of_gamma_is_preserved(sign):
    # theta = (sign * 3j) * 2 = sign * 6j
    result = electrical_length(sign * 3j, 1e9, 2.0)
    np.testing.assert_allclose(result, sign * 6j)

# LOOKS WRONG: theta = gamma*d is returned as "electrical length in radians or degrees", I would expect Im(gamma)*d or an explicitly complex result, because gamma*d is complex and its real part is attenuation in nepers.
# NOT SETTLED: deg=True with lossy gamma: should the real part (nepers) also be multiplied by 180/pi, or only the imaginary (phase) part?
