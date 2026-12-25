import warnings

import numpy as np
import pytest
import skrf as rf
from skrf.media import DefinedGammaZ0
from skrf.network import Network
from skrf.tlineFunctions import extract_line_parameters


def _freq(n):
    return rf.Frequency(1, 10, n, "GHz")


def _abcd_line(gl, zc):
    gl = np.asarray(gl, dtype=complex)
    return np.cosh(gl), zc * np.sinh(gl), np.sinh(gl) / zc, np.cosh(gl)


def _net_from_abcd(freq, A, B, C, D, z01=50.0, z02=50.0):
    # Standard ABCD -> S conversion for real, possibly unequal, port impedances
    den = A * z02 + B + C * z01 * z02 + D * z01
    s = np.zeros((len(A), 2, 2), dtype=complex)
    s[:, 0, 0] = (A * z02 + B - C * z01 * z02 - D * z01) / den
    s[:, 0, 1] = 2 * (A * D - B * C) * np.sqrt(z01 * z02) / den
    s[:, 1, 0] = 2 * np.sqrt(z01 * z02) / den
    s[:, 1, 1] = (-A * z02 + B - C * z01 * z02 + D * z01) / den
    z0 = np.tile([z01, z02], (len(A), 1))
    return Network(frequency=freq, s=s, z0=z0)


def _line(freq, gl, zc, z01=50.0, z02=50.0):
    return _net_from_abcd(freq, *_abcd_line(gl, zc), z01=z01, z02=z02)


@pytest.mark.parametrize("zc", [25.0, 50.0, 90.0, 35 - 4j, 70 + 10j])
def test_recovers_gamma_and_z0(zc):
    freq = _freq(19)
    # alpha = 3 Np/m, beta = 2*pi*f/2e8; at 1 GHz beta*l = 0.314 rad (< pi)
    gamma = 3 + 1j * 2 * np.pi * freq.f / 2e8
    g, z = extract_line_parameters(_line(freq, gamma * 0.01, zc), length=0.01)
    assert g.shape == (19,)
    assert z.shape == (19,)
    np.testing.assert_allclose(g, gamma, rtol=1e-8)  # input gamma
    np.testing.assert_allclose(z, zc, rtol=1e-8)  # input Zc


def test_without_length_returns_gamma_times_length():
    freq = _freq(10)
    gl = 0.2 + 1j * np.linspace(0.3, 2.9, 10)
    g, z = extract_line_parameters(_line(freq, gl, 40.0))
    np.testing.assert_allclose(g, gl, rtol=1e-8)  # gamma*l itself
    np.testing.assert_allclose(z, 40.0, rtol=1e-8)


def test_length_divides_gamma_l():
    freq = _freq(10)
    gl = 0.2 + 1j * np.linspace(0.3, 2.9, 10)
    g, _ = extract_line_parameters(_line(freq, gl, 40.0), length=0.25)
    np.testing.assert_allclose(g, gl / 0.25, rtol=1e-8)  # gamma = gl / 0.25 m


def test_electrically_long_line_is_unwrapped():
    freq = rf.Frequency(0.1, 10, 100, "GHz")
    # beta = 2*pi*f/2e8, l = 0.5 m: beta*l = pi/2 at 0.1 GHz, step pi/2,
    # 50*pi at 10 GHz
    gamma = 1 + 1j * 2 * np.pi * freq.f / 2e8
    g, z = extract_line_parameters(_line(freq, gamma * 0.5, 65.0), length=0.5)
    np.testing.assert_allclose(g, gamma, rtol=1e-8)
    np.testing.assert_allclose(z, 65.0, rtol=1e-7)


def test_unequal_real_port_impedances():
    freq = _freq(10)
    gl = 0.1 + 1j * np.linspace(0.4, 2.8, 10)
    ntwk = _line(freq, gl, 60.0, z01=30.0, z02=110.0)
    g, z = extract_line_parameters(ntwk)
    np.testing.assert_allclose(g, gl, rtol=1e-8)
    np.testing.assert_allclose(z, 60.0, rtol=1e-8)  # independent of the ports


@pytest.mark.parametrize(
    "s_def, z01, z02",
    [("power", 40 + 15j, 75 - 20j), ("traveling", 45 + 8j, 45 + 8j)],
)
def test_complex_port_impedances(s_def, z01, z02):
    freq = _freq(10)
    gl = 0.15 + 1j * np.linspace(0.4, 2.8, 10)
    zc = 55 - 6j
    zp = np.array([z01, z02])
    z = np.empty((10, 2, 2), dtype=complex)
    z[:, 0, 0] = z[:, 1, 1] = zc / np.tanh(gl)  # A/C
    z[:, 0, 1] = z[:, 1, 0] = zc / np.sinh(gl)  # 1/C
    if s_def == "power":
        # S = F (Z - G*) (Z + G)^-1 F^-1, F = diag(1/(2 sqrt(Re z0)))
        F = np.diag(1 / (2 * np.sqrt(zp.real)))
        ref = np.diag(zp.conj())
    else:
        # equal ports: S = (Z - G) (Z + G)^-1
        F = np.eye(2)
        ref = np.diag(zp)
    s = F @ (z - ref) @ np.linalg.inv(z + np.diag(zp)) @ np.linalg.inv(F)
    ntwk = Network(frequency=freq, s=s, z0=np.tile(zp, (10, 1)), s_def=s_def)
    g, z_est = extract_line_parameters(ntwk)
    np.testing.assert_allclose(g, gl, rtol=1e-8)
    np.testing.assert_allclose(z_est, zc, rtol=1e-8)


def test_documented_media_example():
    freq = _freq(10)
    gamma = 20 + 1j * 2 * np.pi * freq.f / 1.5e8
    media = DefinedGammaZ0(freq, z0=35 - 4j, gamma=gamma, z0_port=50)
    g, z = extract_line_parameters(media.line(10, "mm"), length=10e-3)
    np.testing.assert_allclose(g, gamma, rtol=1e-8)
    np.testing.assert_allclose(z, 35 - 4j, rtol=1e-8)


def test_active_line_z0_choice_takes_priority():
    freq = _freq(10)
    gl = -0.1 + 1j * np.linspace(0.4, 2.8, 10)  # gain: Re(gl) = -0.1
    g, z = extract_line_parameters(_line(freq, gl, 50.0))
    np.testing.assert_allclose(z, 50.0, rtol=1e-8)  # root with Re >= 0
    np.testing.assert_allclose(g, gl, rtol=1e-8)  # Re(gamma) stays negative


def test_half_wave_gives_nan_z0_and_finite_gamma():
    freq = _freq(5)
    # theta = [0.3, 0.65, 1.0, 1.35, 1.7]*pi; sinh(j*pi) = 0 at index 2
    gl = 1j * np.pi * np.array([0.3, 0.65, 1.0, 1.35, 1.7])
    g, z = extract_line_parameters(_line(freq, gl, 75.0))
    assert np.isnan(z[2])
    np.testing.assert_allclose(z[[0, 1, 3, 4]], 75.0, rtol=1e-8)
    np.testing.assert_allclose(g, gl, rtol=1e-8, atol=1e-7)  # gl[2] = j*pi


def test_very_short_line_gives_nan_z0():
    freq = _freq(5)
    gl = 1j * 1e-8 * np.arange(1, 6)  # |gl| <= 5e-8 < 1e-6
    g, z = extract_line_parameters(_line(freq, gl, 50.0))
    assert np.all(np.isnan(z))
    assert np.all(np.abs(g) < 1e-6)  # cosh(gl) = 1, sinh taken as 0


def test_symmetric_line_does_not_warn():
    freq = _freq(10)
    ntwk = _line(freq, 0.2 + 1j * np.linspace(0.3, 2.9, 10), 40.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        extract_line_parameters(ntwk)


def test_asymmetric_network_warns():
    freq = _freq(5)
    Z = np.full(5, 20 + 10j)  # series impedance
    Y = np.full(5, 0.01 + 0.005j)  # then shunt admittance
    one = np.ones(5, dtype=complex)
    # A = 1 + Z*Y, B = Z, C = Y, D = 1, so A - D = Z*Y != 0
    ntwk = _net_from_abcd(freq, one + Z * Y, Z, Y, one)
    with pytest.warns(UserWarning):
        g, z = extract_line_parameters(ntwk)
    assert g.shape == (5,)
    assert z.shape == (5,)


@pytest.mark.parametrize("nports", [1, 3])
def test_non_two_port_raises(nports):
    freq = _freq(5)
    s = np.zeros((5, nports, nports), dtype=complex)
    with pytest.raises(ValueError):
        extract_line_parameters(Network(frequency=freq, s=s, z0=50))


@pytest.mark.parametrize("length", [0.0, -0.01])
def test_non_positive_length_raises(length):
    freq = _freq(5)
    ntwk = _line(freq, 0.1 + 1j * np.linspace(0.3, 2.0, 5), 50.0)
    with pytest.raises(ValueError):
        extract_line_parameters(ntwk, length=length)


# LOOKS WRONG: the symmetry test is |A - D| > 1e-6 |A + D|, I would expect a scale that cannot vanish, because A + D = 0 for a symmetric lossless quarter-wave line, so rounding noise in A - D could trigger the warning.

# NOT SETTLED: for an asymmetric network cosh^2 - sinh^2 = 1 no longer holds between (A+D)/2 and B/Z0; should gamma l come from arccosh((A+D)/2) or from ln((A+D)/2 + B/Z0)?
