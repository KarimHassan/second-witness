import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.distributedCircuit import DistributedCircuit


def make_freq():
    # 1, 2, 3 GHz, so f = [1e9, 2e9, 3e9] Hz
    return Frequency(1, 3, 3, unit="GHz")


def check(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual.real, expected.real, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual.imag, expected.imag, rtol=1e-12, atol=1e-12)


def test_scalar_r_and_l():
    media = DistributedCircuit(make_freq(), R=5.0, L=2e-7, C=1e-10, G=0.0)
    # omega*L = 2*pi*f*2e-7 = 2*pi*[200, 400, 600]
    expected = [
        5 + 1j * 2 * np.pi * 200,  # 5 + j1256.637...
        5 + 1j * 2 * np.pi * 400,  # 5 + j2513.274...
        5 + 1j * 2 * np.pi * 600,  # 5 + j3769.911...
    ]
    check(media.Z, expected)


def test_default_r_and_l():
    media = DistributedCircuit(make_freq())
    # R = 0, L = 2.8e-7: omega*L = 2*pi*[280, 560, 840]
    expected = [
        1j * 2 * np.pi * 280,
        1j * 2 * np.pi * 560,
        1j * 2 * np.pi * 840,
    ]
    check(media.Z, expected)


def test_vector_r_and_l():
    media = DistributedCircuit(
        make_freq(),
        R=np.array([1.0, 2.0, 3.0]),
        L=np.array([1e-7, 2e-7, 3e-7]),
    )
    # omega*L = 2*pi*[1e9*1e-7, 2e9*2e-7, 3e9*3e-7] = 2*pi*[100, 400, 900]
    expected = [
        1 + 1j * 2 * np.pi * 100,
        2 + 1j * 2 * np.pi * 400,
        3 + 1j * 2 * np.pi * 900,
    ]
    check(media.Z, expected)


def test_z_does_not_depend_on_c_and_g():
    media = DistributedCircuit(make_freq(), R=7.0, L=1e-7, C=5e-10, G=0.3)
    # Z = R + j*omega*L = 7 + j*2*pi*[100, 200, 300]; C and G belong to Y
    expected = [
        7 + 1j * 2 * np.pi * 100,
        7 + 1j * 2 * np.pi * 200,
        7 + 1j * 2 * np.pi * 300,
    ]
    check(media.Z, expected)


@pytest.mark.parametrize(
    "start, unit",
    [(5e6, "Hz"), (5e3, "kHz"), (5.0, "MHz"), (0.005, "GHz")],
)
def test_frequency_unit_is_converted_to_hz(start, unit):
    freq = Frequency(start, start, 1, unit=unit)
    media = DistributedCircuit(freq, R=2.0, L=1e-6)
    # f = 5e6 Hz: omega*L = 2*pi*5e6*1e-6 = 2*pi*5
    check(media.Z, [2 + 1j * 2 * np.pi * 5])


def test_z_is_not_affected_by_port_or_override_impedance():
    media = DistributedCircuit(
        make_freq(), z0_port=50, z0_override=75, R=4.0, L=3e-7
    )
    # Z = 4 + j*2*pi*[300, 600, 900]
    expected = [
        4 + 1j * 2 * np.pi * 300,
        4 + 1j * 2 * np.pi * 600,
        4 + 1j * 2 * np.pi * 900,
    ]
    check(media.Z, expected)


# LOOKS WRONG: "-Im{gamma} = forward propagation" is stated, but +Im{gamma} is expected, since gamma = sqrt(Z'Y') has a positive imaginary part (omega*sqrt(L'C') when lossless) for a forward wave exp(-gamma*z).
