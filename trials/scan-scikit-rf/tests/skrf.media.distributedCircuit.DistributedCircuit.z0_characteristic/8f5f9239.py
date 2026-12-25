import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.distributedCircuit import DistributedCircuit


def make_freq():
    # f = [1, 2, 3] GHz
    return Frequency(1, 3, 3, unit="GHz")


def test_lossless_line_is_sqrt_l_over_c():
    media = DistributedCircuit(make_freq(), L=2.5e-7, C=1e-10, R=0, G=0)
    # sqrt(jwL / jwC) = sqrt(2.5e-7 / 1e-10) = sqrt(2500) = 50 ohm
    expected = np.full(3, 50 + 0j)
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-12)


def test_default_parameters():
    media = DistributedCircuit(make_freq())
    # defaults C=9e-11, L=2.8e-7, R=G=0
    # sqrt(2.8e-7 / 9e-11) = sqrt(28000 / 9) = 55.777335102...
    expected = np.full(3, np.sqrt(28000 / 9) + 0j)
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-12)


def test_series_resistance_equal_to_reactance():
    freq = Frequency(1, 1, 1, unit="GHz")
    # R = wL = 2*pi*1e9 * 2.5e-7 = 500*pi ohm/m
    media = DistributedCircuit(freq, L=2.5e-7, C=1e-10, R=500 * np.pi, G=0)
    # Z/Y = wL(1+j) / (jwC) = 2500 * (1-j) = 2500*sqrt(2) * exp(-j*pi/4)
    # sqrt -> 50 * 2**0.25 * exp(-j*pi/8)
    expected = np.array([50 * 2**0.25 * np.exp(-1j * np.pi / 8)])
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-12)


def test_shunt_conductance_equal_to_susceptance():
    freq = Frequency(1, 1, 1, unit="GHz")
    # G = wC = 2*pi*1e9 * 1e-10 = 0.2*pi S/m
    media = DistributedCircuit(freq, L=2.5e-7, C=1e-10, R=0, G=0.2 * np.pi)
    # Z/Y = jwL / (wC(1+j)) = 2500 * (1+j)/2 = 2500/sqrt(2) * exp(j*pi/4)
    # sqrt -> 50 * 2**-0.25 * exp(j*pi/8)
    expected = np.array([50 * 2**-0.25 * np.exp(1j * np.pi / 8)])
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-12)


def test_distortionless_line_is_real():
    # R/L = 5 / 2.5e-7 = 2e7 and G/C = 0.002 / 1e-10 = 2e7
    media = DistributedCircuit(make_freq(), L=2.5e-7, C=1e-10, R=5, G=0.002)
    # Z = L(2e7 + jw), Y = C(2e7 + jw), so Z/Y = L/C = 2500 -> 50 ohm
    expected = np.full(3, 50 + 0j)
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-12)


def test_general_lossy_line_matches_formula():
    freq = make_freq()
    media = DistributedCircuit(freq, L=3e-7, C=1.2e-10, R=20, G=0.01)
    # w = 2*pi*[1, 2, 3]e9
    w = 2 * np.pi * np.array([1e9, 2e9, 3e9])
    # Z0 = sqrt((R + jwL) / (G + jwC))
    expected = np.sqrt((20 + 1j * w * 3e-7) / (0.01 + 1j * w * 1.2e-10))
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-12)


def test_vector_parameters_are_applied_per_frequency():
    L = np.array([1e-7, 4e-7, 9e-7])
    C = np.array([1e-10, 1e-10, 1e-10])
    media = DistributedCircuit(make_freq(), L=L, C=C)
    # sqrt([1e-7, 4e-7, 9e-7] / 1e-10) = sqrt([1000, 4000, 9000])
    expected = np.sqrt([1000.0, 4000.0, 9000.0]) + 0j
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-12)


def test_low_frequency_tends_to_sqrt_r_over_g():
    freq = Frequency(1, 1, 1, unit="Hz")
    media = DistributedCircuit(freq, L=2.5e-7, C=1e-10, R=100, G=0.01)
    # wL and wC are negligible at 1 Hz: sqrt(100 / 0.01) = 100 ohm
    expected = np.array([100 + 0j])
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-6)


@pytest.mark.parametrize("R, G", [(0, 0), (50, 0), (0, 0.5), (50, 0.5)])
def test_passive_line_has_positive_real_part(R, G):
    media = DistributedCircuit(make_freq(), L=2.5e-7, C=1e-10, R=R, G=G)
    # principal root: arg(Z/Y) lies in [-pi/2, pi/2], so Re(Z0) > 0
    assert np.all(np.real(media.z0_characteristic) > 0)


def test_port_impedance_does_not_change_characteristic_impedance():
    media = DistributedCircuit(make_freq(), z0_port=75, L=2.5e-7, C=1e-10)
    # z0_port only renormalizes networks: sqrt(2.5e-7 / 1e-10) = 50 ohm
    expected = np.full(3, 50 + 0j)
    np.testing.assert_allclose(media.z0_characteristic, expected, rtol=1e-12)


# LOOKS WRONG: "-Im{gamma} = forward propagation", I would expect +Im{gamma}, because gamma = sqrt((R+jwL)(G+jwC)) has a non-negative imaginary part for a passive line with forward wave exp(-gamma*z).
# LOOKS WRONG: the table names the characteristic impedance method "Z0", I would expect "z0_characteristic", because that is the property documented here.

# NOT SETTLED: z0_override is said to override the media's characteristic impedance; should z0_characteristic then return the override or still sqrt(Z/Y)?
