import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.distributedCircuit import DistributedCircuit


def make_freq():
    # 1, 2, 3 GHz
    return Frequency(1, 3, 3, unit="GHz")


def assert_admittance(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual.real, expected.real, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(actual.imag, expected.imag, rtol=1e-12, atol=1e-15)


def test_returns_ndarray_with_one_value_per_frequency():
    media = DistributedCircuit(make_freq(), C=1e-10, G=0.01)
    assert isinstance(media.Y, np.ndarray)
    assert media.Y.shape == (3,)


def test_default_C_and_G():
    media = DistributedCircuit(make_freq())
    # defaults: G = 0, C = 9e-11
    # Y = j*2*pi*f*C; 2*pi*1e9*9e-11 = 2*pi*0.09, then x2 and x3
    expected = [
        1j * 2 * np.pi * 0.09,
        1j * 2 * np.pi * 0.18,
        1j * 2 * np.pi * 0.27,
    ]
    assert_admittance(media.Y, expected)


def test_scalar_C_and_G():
    media = DistributedCircuit(make_freq(), C=2e-10, G=0.05)
    # Y = G + j*2*pi*f*C; 1e9*2e-10 = 0.2, 2e9*2e-10 = 0.4, 3e9*2e-10 = 0.6
    expected = [
        0.05 + 1j * 2 * np.pi * 0.2,
        0.05 + 1j * 2 * np.pi * 0.4,
        0.05 + 1j * 2 * np.pi * 0.6,
    ]
    assert_admittance(media.Y, expected)


def test_vector_C():
    media = DistributedCircuit(make_freq(), C=np.array([1e-10, 2e-10, 3e-10]), G=0.02)
    # f*C: 1e9*1e-10 = 0.1, 2e9*2e-10 = 0.4, 3e9*3e-10 = 0.9
    expected = [
        0.02 + 1j * 2 * np.pi * 0.1,
        0.02 + 1j * 2 * np.pi * 0.4,
        0.02 + 1j * 2 * np.pi * 0.9,
    ]
    assert_admittance(media.Y, expected)


def test_vector_G():
    media = DistributedCircuit(make_freq(), C=1e-10, G=np.array([0.1, 0.2, 0.3]))
    # f*C: 0.1, 0.2, 0.3; real part is G at each point
    expected = [
        0.1 + 1j * 2 * np.pi * 0.1,
        0.2 + 1j * 2 * np.pi * 0.2,
        0.3 + 1j * 2 * np.pi * 0.3,
    ]
    assert_admittance(media.Y, expected)


def test_zero_C_gives_pure_conductance():
    media = DistributedCircuit(make_freq(), C=0, G=0.4)
    # Y = 0.4 + j*w*0 = 0.4 at every frequency
    assert_admittance(media.Y, [0.4, 0.4, 0.4])


@pytest.mark.parametrize("R, L", [(0, 2.8e-7), (5.0, 1e-6), (100.0, 0)])
def test_independent_of_R_and_L(R, L):
    media = DistributedCircuit(make_freq(), C=1e-10, G=0.01, R=R, L=L)
    # Y = G + j*w*C has no R or L; f*C = 0.1, 0.2, 0.3
    expected = [
        0.01 + 1j * 2 * np.pi * 0.1,
        0.01 + 1j * 2 * np.pi * 0.2,
        0.01 + 1j * 2 * np.pi * 0.3,
    ]
    assert_admittance(media.Y, expected)


@pytest.mark.parametrize(
    "value, unit",
    [(5e8, "Hz"), (5e5, "kHz"), (500, "MHz"), (0.5, "GHz")],
)
def test_uses_absolute_frequency_in_any_unit(value, unit):
    freq = Frequency(value, value, 1, unit=unit)
    media = DistributedCircuit(freq, C=4e-11, G=0.003)
    # f = 5e8 Hz; f*C = 5e8*4e-11 = 0.02; Y = 0.003 + j*2*pi*0.02
    assert_admittance(media.Y, [0.003 + 1j * 2 * np.pi * 0.02])


# LOOKS WRONG: "-Im{gamma} = forward propagation", I would expect +Im{gamma}, because gamma = sqrt(Z'Y') with Z' = R' + jwL' and Y' = G' + jwC' has a non-negative imaginary part on the principal branch.
# LOOKS WRONG: the wave-behavior table gives the characteristic impedance method as Z0, I would expect z0_characteristic, because that is the property listed in the class outline.
