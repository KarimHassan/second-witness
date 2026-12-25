import numpy as np
import pytest

from skrf.network import g2s

S_DEFS = ["power", "pseudo", "traveling"]


def _g_symmetric():
    # Target Z = [[100, 50], [50, 100]]
    # From I1 = g11*V1 + g12*I2 and V2 = g21*V1 + g22*I2:
    # g11 = 1/z11 = 1/100 = 0.01
    # g12 = -z12/z11 = -50/100 = -0.5
    # g21 = z21/z11 = 50/100 = 0.5
    # g22 = det(Z)/z11 = (10000 - 2500)/100 = 75
    return np.array([[[0.01, -0.5], [0.5, 75]]], dtype=complex)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_matched_uncoupled_ports_give_zero_s(s_def):
    # z11 = 1/0.02 = 50, z22 = g22 = 50, so both ports are matched
    g = np.array([[[0.02, 0], [0, 50]]], dtype=complex)
    s = g2s(g, z0=50, s_def=s_def)
    # (50 - 50)/(50 + 50) = 0
    np.testing.assert_allclose(s, np.zeros((1, 2, 2)), atol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_symmetric_network_real_z0(s_def):
    s = g2s(_g_symmetric(), z0=50, s_def=s_def)
    # Z - 50I = [[50, 50], [50, 50]]
    # (Z + 50I)^-1 = [[150, -50], [-50, 150]]/20000
    # product: each element = (50*150 - 50*50)/20000 = 0.25
    expected = np.array([[[0.25, 0.25], [0.25, 0.25]]])
    np.testing.assert_allclose(s, expected, atol=1e-12)


def test_default_arguments_use_50_ohm():
    s = g2s(_g_symmetric())
    # same arithmetic as for z0 = 50: (50*150 - 50*50)/20000 = 0.25
    expected = np.full((1, 2, 2), 0.25)
    np.testing.assert_allclose(s, expected, atol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_non_reciprocal_network(s_def):
    # Z = [[100, 20], [60, 80]]
    # g11 = 1/100, g12 = -20/100, g21 = 60/100, g22 = (8000 - 1200)/100 = 68
    g = np.array([[[0.01, -0.2], [0.6, 68]]], dtype=complex)
    s = g2s(g, z0=50, s_def=s_def)
    # Z - 50I = [[50, 20], [60, 30]]
    # Z + 50I = [[150, 20], [60, 130]], det = 19500 - 1200 = 18300
    # inverse = [[130, -20], [-60, 150]]/18300
    # S11 = 50*130 - 20*60 = 5300; S12 = -50*20 + 20*150 = 2000
    # S21 = 60*130 - 30*60 = 6000; S22 = -60*20 + 30*150 = 3300
    expected = np.array([[[5300, 2000], [6000, 3300]]]) / 18300
    np.testing.assert_allclose(s, expected, atol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_unequal_real_port_impedances(s_def):
    s = g2s(_g_symmetric(), z0=np.array([50, 75]), s_def=s_def)
    # Zr = diag(50, 75)
    # Z - Zr = [[50, 50], [50, 25]]
    # (Z + Zr)^-1 = [[175, -50], [-50, 150]]/23750
    # M = (Z - Zr)(Z + Zr)^-1 = [[6250, 5000], [7500, 1250]]/23750
    # S_ij = M_ij*sqrt(z0_j/z0_i)
    expected = np.array([[
        [6250 / 23750, 5000 / 23750 * np.sqrt(75 / 50)],
        [7500 / 23750 * np.sqrt(50 / 75), 1250 / 23750],
    ]])
    np.testing.assert_allclose(s, expected, atol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_reactive_load_with_multiple_frequencies(s_def):
    # frequency 0: z11 = 1/(-0.02j) = 50j, z22 = 50
    # frequency 1: z11 = 1/0.01 = 100, z22 = 150
    g = np.array([
        [[-0.02j, 0], [0, 50]],
        [[0.01, 0], [0, 150]],
    ], dtype=complex)
    s = g2s(g, z0=50, s_def=s_def)
    expected = np.array([
        # (50j - 50)/(50j + 50) = 1j; (50 - 50)/100 = 0
        [[1j, 0], [0, 0]],
        # (100 - 50)/150 = 1/3; (150 - 50)/200 = 0.5
        [[1 / 3, 0], [0, 0.5]],
    ])
    np.testing.assert_allclose(s, expected, atol=1e-12)


def test_power_waves_complex_z0():
    # Z = diag(100, 100)
    g = np.array([[[0.01, 0], [0, 100]]], dtype=complex)
    s = g2s(g, z0=50 + 50j, s_def="power")
    # (Z - conj(z0))/(Z + z0) = (50 + 50j)/(150 + 50j) = 0.4 + 0.2j
    expected = np.array([[[0.4 + 0.2j, 0], [0, 0.4 + 0.2j]]])
    np.testing.assert_allclose(s, expected, atol=1e-12)


def test_pseudo_waves_complex_z0():
    # Z = diag(100, 100)
    g = np.array([[[0.01, 0], [0, 100]]], dtype=complex)
    s = g2s(g, z0=50 + 50j, s_def="pseudo")
    # (Z - z0)/(Z + z0) = (50 - 50j)/(150 + 50j) = 0.2 - 0.4j
    expected = np.array([[[0.2 - 0.4j, 0], [0, 0.2 - 0.4j]]])
    np.testing.assert_allclose(s, expected, atol=1e-12)


def test_power_waves_coupled_unequal_complex_z0():
    z0 = np.array([50 + 50j, 75 - 25j])
    s = g2s(_g_symmetric(), z0=z0, s_def="power")
    z = np.array([[100, 50], [50, 100]], dtype=complex)
    # Kurokawa: S = F (Z - conj(Zr)) (Z + Zr)^-1 F^-1
    # F = diag(1/(2*sqrt(Re z0)))
    f = np.diag(1 / (2 * np.sqrt(z0.real)))
    expected = f @ (z - np.diag(z0.conj())) @ np.linalg.inv(z + np.diag(z0)) @ np.linalg.inv(f)
    np.testing.assert_allclose(s, expected[None], atol=1e-12)


def test_pseudo_waves_coupled_unequal_complex_z0():
    z0 = np.array([50 + 50j, 75 - 25j])
    s = g2s(_g_symmetric(), z0=z0, s_def="pseudo")
    z = np.array([[100, 50], [50, 100]], dtype=complex)
    # Marks-Williams: S = U (Z - Zr) (Z + Zr)^-1 U^-1
    # U = diag(sqrt(Re z0)/|z0|)
    u = np.diag(np.sqrt(z0.real) / np.abs(z0))
    expected = u @ (z - np.diag(z0)) @ np.linalg.inv(z + np.diag(z0)) @ np.linalg.inv(u)
    np.testing.assert_allclose(s, expected[None], atol=1e-12)


# NOT SETTLED: 'traveling' is described only as "the initial implementation", so its complex-z0 values are untested; what formulas for the incident and reflected waves does it use?
# NOT SETTLED: the value of S_DEF_DEFAULT is not stated, so the default with complex z0 is untested; which definition applies when s_def is omitted?
