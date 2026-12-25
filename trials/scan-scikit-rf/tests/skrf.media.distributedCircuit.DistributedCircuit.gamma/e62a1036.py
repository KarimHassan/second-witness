import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.distributedCircuit import DistributedCircuit


def single_freq(f_hz):
    return Frequency(f_hz, f_hz, 1, unit="Hz")


def check(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_lossless_line_is_purely_imaginary():
    line = DistributedCircuit(single_freq(1e9), L=2.5e-7, C=1e-10, R=0, G=0)
    # sqrt((j w L)(j w C)) = j w sqrt(LC) = j * 2pi*1e9 * sqrt(2.5e-17)
    # = j * 2pi*1e9 * 5e-9 = j*10pi
    check(line.gamma, [10j * np.pi])


def test_default_parameters():
    line = DistributedCircuit(single_freq(1e9))
    # defaults L=2.8e-7, C=9e-11, R=G=0: j * 2pi*1e9 * sqrt(2.8e-7 * 9e-11)
    # = j * 2pi*1e9 * sqrt(2.52e-17)
    check(line.gamma, [1j * 2 * np.pi * 1e9 * np.sqrt(2.52e-17)])


def test_distortionless_line():
    line = DistributedCircuit(single_freq(1e9), L=2.5e-7, C=1e-10, R=5, G=0.002)
    # R/L = G/C = 2e7, so gamma = sqrt(RG) + j w sqrt(LC)
    # sqrt(5*0.002) = 0.1 ; 2pi*1e9*5e-9 = 10pi
    check(line.gamma, [0.1 + 10j * np.pi])


def test_all_four_parameters_general_case():
    line = DistributedCircuit(single_freq(1e9 / (2 * np.pi)),
                              R=3, L=4e-9, G=4, C=3e-9)
    # w = 1e9 ; Z = 3+4j ; Y = 4+3j ; ZY = 25j
    # sqrt(25j) = 5*(1+j)/sqrt(2)
    check(line.gamma, [5 * (1 + 1j) / np.sqrt(2)])


def test_rc_line():
    line = DistributedCircuit(single_freq(1e9 / (2 * np.pi)),
                              R=100, L=0, G=0, C=1e-10)
    # ZY = 100 * j*1e9*1e-10 = 10j ; sqrt(10j) = sqrt(5)*(1+j)
    check(line.gamma, [np.sqrt(5) * (1 + 1j)])


def test_conductance_only_loss():
    line = DistributedCircuit(single_freq(1e9 / (2 * np.pi)),
                              R=0, L=1e-7, G=0.1, C=0)
    # Z = j*1e9*1e-7 = 100j ; Y = 0.1 ; ZY = 10j ; sqrt = sqrt(5)*(1+j)
    check(line.gamma, [np.sqrt(5) * (1 + 1j)])


def test_dc_resistive_line():
    line = DistributedCircuit(single_freq(0), R=4, G=0.25, L=2.5e-7, C=1e-10)
    # w = 0 ; sqrt(R*G) = sqrt(4*0.25) = 1
    check(line.gamma, [1 + 0j])


def test_frequency_dependence():
    freq = Frequency(1, 3, 3, unit="GHz")
    line = DistributedCircuit(freq, L=2.5e-7, C=1e-10)
    # j * 2pi*f*5e-9 for f = 1, 2, 3 GHz = j*10pi, j*20pi, j*30pi
    check(line.gamma, [10j * np.pi, 20j * np.pi, 30j * np.pi])


def test_vector_parameters():
    freq = Frequency(1, 2, 2, unit="GHz")
    line = DistributedCircuit(freq,
                              L=np.array([2.5e-7, 1e-6]),
                              C=np.array([1e-10, 4e-10]),
                              R=np.array([5, 20]),
                              G=np.array([0.002, 0.008]))
    # point 0: sqrt(5*0.002)=0.1 ; 2pi*1e9*sqrt(2.5e-17)=10pi
    # point 1: sqrt(20*0.008)=0.4 ; 2pi*2e9*sqrt(4e-16)=80pi
    # both points satisfy R/L = G/C = 2e7
    check(line.gamma, [0.1 + 10j * np.pi, 0.4 + 80j * np.pi])


@pytest.mark.parametrize("R,G", [(0, 0), (10, 0), (0, 0.01), (10, 0.01)])
def test_passive_line_sign_convention(R, G):
    line = DistributedCircuit(Frequency(1, 10, 10, unit="GHz"), R=R, G=G)
    gamma = np.asarray(line.gamma)
    # attenuation = +Re >= 0 ; forward propagation = +Im > 0
    assert np.all(gamma.real >= -1e-12)
    assert np.all(gamma.imag > 0)


def test_square_equals_impedance_times_admittance():
    freq = Frequency(1, 5, 5, unit="GHz")
    R, L, G, C = 7.0, 3e-7, 0.003, 8e-11
    line = DistributedCircuit(freq, R=R, L=L, G=G, C=C)
    w = 2 * np.pi * np.array([1e9, 2e9, 3e9, 4e9, 5e9])
    # gamma^2 = (R + jwL)(G + jwC)
    check(np.asarray(line.gamma) ** 2, (R + 1j * w * L) * (G + 1j * w * C))


def test_port_and_override_impedance_do_not_change_gamma():
    line = DistributedCircuit(single_freq(1e9), z0_port=50, z0_override=75,
                              L=2.5e-7, C=1e-10)
    # gamma = sqrt(ZY) has no z0 term: j * 2pi*1e9*5e-9 = j*10pi
    check(line.gamma, [10j * np.pi])

# LOOKS WRONG: the class notes say -Im(gamma) is forward propagation, but the gamma property says +Im(gamma); I expect +Im, since the principal root of (R+jwL)(G+jwC) has Im >= 0 for a passive line.
# LOOKS WRONG: the class table names a method Z0 for characteristic impedance, but the outline provides the property z0_characteristic, so the table appears outdated.
