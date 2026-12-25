import numpy as np
import pytest
from numpy.testing import assert_allclose

from skrf.network import a2s


S_DEFS = ["power", "pseudo", "traveling"]


def net(A, B, C, D):
    """Single-frequency ABCD matrix with shape (1, 2, 2)."""
    return np.array([[[A, B], [C, D]]], dtype=complex)


def check(actual, expected):
    expected = np.array(expected, dtype=complex)
    assert actual.shape == expected.shape
    assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_series_impedance_default_z0_is_50():
    # Series Z=100, Z0=50
    # S11 = S22 = Z/(Z+2*Z0) = 100/200 = 0.5
    # S21 = S12 = 2*Z0/(Z+2*Z0) = 100/200 = 0.5
    check(a2s(net(1, 100, 0, 1)), [[[0.5, 0.5], [0.5, 0.5]]])


@pytest.mark.parametrize("s_def", S_DEFS)
def test_shunt_admittance(s_def):
    # Shunt Y=0.02, Z0=50, Y*Z0 = 1
    # S11 = S22 = -Y*Z0/(2+Y*Z0) = -1/3
    # S21 = S12 = 2/(2+Y*Z0) = 2/3
    s = a2s(net(1, 0, 0.02, 1), z0=50, s_def=s_def)
    check(s, [[[-1 / 3, 2 / 3], [2 / 3, -1 / 3]]])


@pytest.mark.parametrize("s_def", S_DEFS)
def test_ideal_transformer(s_def):
    # A=n=2, D=1/n=0.5, den = 2+0.5 = 2.5
    # S11 = (2-0.5)/2.5 = 0.6, S22 = (-2+0.5)/2.5 = -0.6
    # S21 = S12 = 2/2.5 = 0.8
    s = a2s(net(2, 0, 0, 0.5), z0=50, s_def=s_def)
    check(s, [[[0.6, 0.8], [0.8, -0.6]]])


def test_quarter_wave_line():
    # Zc=100: A=D=0, B=100j, C=0.01j, Z0=50
    # den = B/Z0 + C*Z0 = 2j+0.5j = 2.5j
    # S11 = S22 = (2j-0.5j)/2.5j = 0.6
    # S21 = S12 = 2/2.5j = -0.8j
    s = a2s(net(0, 100j, 0.01j, 0), z0=50)
    check(s, [[[0.6, -0.8j], [-0.8j, 0.6]]])


@pytest.mark.parametrize("s_def", S_DEFS)
def test_nonreciprocal_network(s_def):
    # A=1, B=50, C=0.02, D=3, Z0=50
    # den = A+B/Z0+C*Z0+D = 1+1+1+3 = 6, AD-BC = 3-1 = 2
    # S11 = (1+1-1-3)/6 = -1/3
    # S12 = 2*(AD-BC)/6 = 2/3
    # S21 = 2/6 = 1/3
    # S22 = (-1+1-1+3)/6 = 1/3
    s = a2s(net(1, 50, 0.02, 3), z0=50, s_def=s_def)
    check(s, [[[-1 / 3, 2 / 3], [1 / 3, 1 / 3]]])


def test_multiple_frequencies_are_converted_independently():
    a = np.concatenate([
        net(1, 100, 0, 1),
        net(1, 0, 0.02, 1),
        net(2, 0, 0, 0.5),
    ])
    expected = [
        [[0.5, 0.5], [0.5, 0.5]],              # 100/200
        [[-1 / 3, 2 / 3], [2 / 3, -1 / 3]],    # -1/(2+1), 2/(2+1)
        [[0.6, 0.8], [0.8, -0.6]],             # 1.5/2.5, 2/2.5
    ]
    check(a2s(a, z0=50), expected)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_unequal_real_port_impedances_thru(s_def):
    # Thru, Z01=50, Z02=100
    # S11 = (100-50)/150 = 1/3, S22 = -1/3
    # S21 = S12 = 2*sqrt(50*100)/150 = 2*sqrt(2)/3
    s = a2s(net(1, 0, 0, 1), z0=np.array([[50, 100]]), s_def=s_def)
    t = 2 * np.sqrt(2) / 3
    check(s, [[[1 / 3, t], [t, -1 / 3]]])


@pytest.mark.parametrize("s_def", S_DEFS)
def test_unequal_real_port_impedances_series(s_def):
    # Series B=50, Z01=25, Z02=75, den = Z02+B+Z01 = 150
    # S11 = (75+50-25)/150 = 2/3
    # S22 = (25+50-75)/150 = 0
    # S21 = S12 = 2*sqrt(25*75)/150 = sqrt(3)/3
    s = a2s(net(1, 50, 0, 1), z0=np.array([[25, 75]]), s_def=s_def)
    t = np.sqrt(3) / 3
    check(s, [[[2 / 3, t], [t, 0]]])


def test_frequency_dependent_real_z0():
    a = np.concatenate([net(1, 100, 0, 1)] * 3)
    z0 = np.array([[50, 50], [100, 100], [25, 25]])
    # S11 = B/(B+2*Z0), S21 = 2*Z0/(B+2*Z0)
    expected = [
        [[1 / 2, 1 / 2], [1 / 2, 1 / 2]],      # 100/200, 100/200
        [[1 / 3, 2 / 3], [2 / 3, 1 / 3]],      # 100/300, 200/300
        [[2 / 3, 1 / 3], [1 / 3, 2 / 3]],      # 100/150, 50/150
    ]
    check(a2s(a, z0=z0), expected)


def test_power_waves_complex_z0_series():
    # Z0=50+50j, B=100, den = B+2*Z0 = 200+100j
    # S11 = S22 = (B+Z0-conj(Z0))/den = (100+100j)/(200+100j) = 0.6+0.2j
    # S21 = S12 = 2*Re(Z0)/den = 100/(200+100j) = 0.4-0.2j
    s = a2s(net(1, 100, 0, 1), z0=50 + 50j, s_def="power")
    check(s, [[[0.6 + 0.2j, 0.4 - 0.2j], [0.4 - 0.2j, 0.6 + 0.2j]]])


@pytest.mark.parametrize("s_def", ["pseudo", "traveling"])
def test_pseudo_and_traveling_complex_z0_series(s_def):
    # Z0=50+50j at both ports, B=100
    # S11 = S22 = B/(B+2*Z0) = 100/(200+100j) = 0.4-0.2j
    # S21 = S12 = 2*Z0/(B+2*Z0) = (100+100j)/(200+100j) = 0.6+0.2j
    s = a2s(net(1, 100, 0, 1), z0=50 + 50j, s_def=s_def)
    check(s, [[[0.4 - 0.2j, 0.6 + 0.2j], [0.6 + 0.2j, 0.4 - 0.2j]]])


def test_power_waves_complex_z0_thru():
    # S11 = S22 = (Z0-conj(Z0))/(2*Z0) = 100j/(100+100j) = 0.5+0.5j
    # S21 = S12 = 2*Re(Z0)/(2*Z0) = 100/(100+100j) = 0.5-0.5j
    s = a2s(net(1, 0, 0, 1), z0=50 + 50j, s_def="power")
    check(s, [[[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]]])


def test_power_waves_unequal_complex_z0():
    # Z01=50+50j, Z02=100-50j, B=50, den = Z01+Z02+B = 200
    # S11 = (Z02+B-conj(Z01))/den = (100-50j+50-50+50j)/200 = 0.5
    # S22 = (Z01+B-conj(Z02))/den = (50+50j+50-100-50j)/200 = 0
    # S21 = S12 = 2*sqrt(50*100)/200 = sqrt(2)/2
    z0 = np.array([[50 + 50j, 100 - 50j]])
    s = a2s(net(1, 50, 0, 1), z0=z0, s_def="power")
    t = np.sqrt(2) / 2
    check(s, [[[0.5, t], [t, 0]]])


def test_pseudo_waves_unequal_complex_z0():
    # Z01=50+50j, Z02=100-50j, B=50, den = Z01+Z02+B = 200
    # S11 = (Z02+B-Z01)/den = (100-100j)/200 = 0.5-0.5j
    # S22 = (Z01+B-Z02)/den = 100j/200 = 0.5j
    # N_i = sqrt(Re Z0i)/|Z0i|, N2/N1 = sqrt(2)*sqrt(2)/sqrt(5) = 2/sqrt(5)
    # S21 = (N2/N1)*2*Z02/den = (2/sqrt(5))*(1-0.5j) = (2-1j)/sqrt(5)
    # S12 = (N1/N2)*2*Z01/den = (sqrt(5)/2)*(0.5+0.5j) = sqrt(5)*(1+1j)/4
    z0 = np.array([[50 + 50j, 100 - 50j]])
    s = a2s(net(1, 50, 0, 1), z0=z0, s_def="pseudo")
    s21 = (2 - 1j) / np.sqrt(5)
    s12 = np.sqrt(5) * (1 + 1j) / 4
    check(s, [[[0.5 - 0.5j, s12], [s21, 0.5j]]])


def test_traveling_waves_unequal_complex_z0_reflections():
    # Z01=50+50j, Z02=100-50j, B=50, den = 200
    # S11 = (Z02+B-Z01)/den = (100-100j)/200 = 0.5-0.5j
    # S22 = (Z01+B-Z02)/den = 100j/200 = 0.5j
    z0 = np.array([[50 + 50j, 100 - 50j]])
    s = a2s(net(1, 50, 0, 1), z0=z0, s_def="traveling")
    assert s.shape == (1, 2, 2)
    assert_allclose(s[0, 0, 0], 0.5 - 0.5j, atol=1e-10)
    assert_allclose(s[0, 1, 1], 0.5j, atol=1e-10)

# NOT SETTLED: the default `s_def` is shown only as `S_DEF_DEFAULT`; which of 'power', 'pseudo' or 'traveling' applies when it is omitted with complex `z0`?
# NOT SETTLED: the accepted shapes of array `z0` are not stated; with two frequencies, does a length-2 1-D array give one impedance per port or one per frequency?
