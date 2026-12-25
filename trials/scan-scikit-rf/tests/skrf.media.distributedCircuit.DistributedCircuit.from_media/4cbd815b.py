import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.distributedCircuit import DistributedCircuit
from skrf.media.media import Media


class GivenMedia(Media):
    """Minimal Media with a prescribed propagation constant and impedance."""

    def __init__(self, frequency, gamma, z0):
        super().__init__(frequency=frequency)
        n = len(frequency.f)
        self._test_gamma = np.asarray(gamma, dtype=complex) * np.ones(n)
        self._test_z0 = np.asarray(z0, dtype=complex) * np.ones(n)

    @property
    def gamma(self):
        return self._test_gamma

    @property
    def z0_characteristic(self):
        return self._test_z0

    @property
    def z0(self):
        return self._test_z0


def make_freq():
    return Frequency(1, 3, 3, unit="GHz")  # 1, 2, 3 GHz


def omega():
    return 2 * np.pi * np.array([1e9, 2e9, 3e9])


def check(actual, expected, atol=0.0):
    expected = np.asarray(expected)
    actual = np.broadcast_to(np.asarray(actual), expected.shape)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=atol)


def test_returns_distributed_circuit_on_same_frequency():
    media = GivenMedia(make_freq(), gamma=0.1 + 30j, z0=50)
    result = DistributedCircuit.from_media(media)
    assert isinstance(result, DistributedCircuit)
    np.testing.assert_allclose(result.frequency.f, [1e9, 2e9, 3e9])


def test_lossless_line():
    w = omega()
    # beta = w / v, v = 2e8 m/s, z0 = 50 ohm
    media = GivenMedia(make_freq(), gamma=1j * w / 2e8, z0=50)
    result = DistributedCircuit.from_media(media)
    # L = z0 / v = 50 / 2e8 = 2.5e-7 H/m
    check(result.L, np.full(3, 2.5e-7))
    # C = 1 / (z0 * v) = 1 / (50 * 2e8) = 1e-10 F/m
    check(result.C, np.full(3, 1e-10))
    # R = Re(gamma * z0) = 0
    check(result.R, np.zeros(3), atol=1e-9)
    # G = Re(gamma / z0) = 0
    check(result.G, np.zeros(3), atol=1e-12)


def test_lossy_line_with_real_impedance():
    w = omega()
    beta = np.array([30.0, 60.0, 90.0])
    media = GivenMedia(make_freq(), gamma=0.1 + 1j * beta, z0=50)
    result = DistributedCircuit.from_media(media)
    # R = alpha * z0 = 0.1 * 50 = 5 ohm/m
    check(result.R, np.full(3, 5.0))
    # G = alpha / z0 = 0.1 / 50 = 0.002 S/m
    check(result.G, np.full(3, 0.002))
    # L = beta * z0 / w
    check(result.L, beta * 50 / w)
    # C = beta / (z0 * w)
    check(result.C, beta / (50 * w))


def test_complex_impedance():
    w = omega()
    media = GivenMedia(make_freq(), gamma=8 + 20j, z0=40 - 10j)
    result = DistributedCircuit.from_media(media)
    # Z = gamma * z0 = (8+20j)(40-10j) = 520 + 720j
    check(result.R, np.full(3, 520.0))
    check(result.L, 720.0 / w)
    # Y = gamma / z0 = (8+20j)(40+10j) / 1700 = (120 + 880j) / 1700
    check(result.G, np.full(3, 120.0 / 1700))
    check(result.C, 880.0 / 1700 / w)


def test_result_reproduces_gamma_and_z0_of_source():
    gamma = np.array([0.2 + 25j, 0.4 + 50j, 0.9 + 77j])
    z0 = np.array([50 - 1j, 62 - 2j, 75 + 3j])
    media = GivenMedia(make_freq(), gamma=gamma, z0=z0)
    result = DistributedCircuit.from_media(media)
    # sqrt(Z*Y) = sqrt((gamma*z0) * (gamma/z0)) = gamma
    check(result.gamma, gamma)
    # sqrt(Z/Y) = sqrt((gamma*z0) / (gamma/z0)) = z0
    check(result.z0_characteristic, z0)
    check(result.z0, z0)


def test_result_impedance_and_admittance():
    gamma = np.array([1 + 10j, 2 + 20j, 3 + 30j])
    media = GivenMedia(make_freq(), gamma=gamma, z0=50)
    result = DistributedCircuit.from_media(media)
    # Z = gamma * z0
    check(result.Z, gamma * 50)
    # Y = gamma / z0
    check(result.Y, gamma / 50)


@pytest.mark.parametrize(
    "R, L, G, C",
    [
        (0.0, 2.8e-7, 0.0, 9e-11),
        (2.0, 3e-7, 1e-3, 1.2e-10),
        (
            np.array([1.0, 2.0, 3.0]),
            np.array([2e-7, 2.5e-7, 3e-7]),
            np.array([1e-4, 2e-4, 3e-4]),
            np.array([8e-11, 9e-11, 1e-10]),
        ),
    ],
)
def test_round_trip_from_distributed_circuit(R, L, G, C):
    source = DistributedCircuit(frequency=make_freq(), R=R, L=L, G=G, C=C)
    result = DistributedCircuit.from_media(source)
    # Z = R + jwL and Y = G + jwC, so splitting them returns the inputs
    check(result.R, R * np.ones(3), atol=1e-9)
    check(result.L, L * np.ones(3))
    check(result.G, G * np.ones(3), atol=1e-12)
    check(result.C, C * np.ones(3))


# LOOKS WRONG: DistributedCircuit says -Im{gamma} is forward propagation, but +Im{gamma} is expected, because gamma = sqrt(Z'Y') gives +j*w*sqrt(LC) when lossless and Media states positive imag(gamma) is forward.
# NOT SETTLED: z0 of a source with z0_override: should R, L, G, C be derived from the overridden z0 or from z0_characteristic?
# NOT SETTLED: port impedance: should the source's z0_port (and z0_override) carry over to the new object when not passed in kwargs?
