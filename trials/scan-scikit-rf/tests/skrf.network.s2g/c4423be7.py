import numpy as np
import pytest

from skrf.network import s2g


# Inverse hybrid (g) parameters, with both port currents flowing into the network:
#   [I1, V2]^T = [[g11, g12], [g21, g22]] [V1, I2]^T
# In terms of the impedance matrix Z:
#   g11 = 1/Z11, g12 = -Z12/Z11, g21 = Z21/Z11, g22 = det(Z)/Z11


def _z_to_s(z, z0, s_def):
    """Build S from Z using the named wave definition, for one frequency."""
    z = np.asarray(z, dtype=complex)
    z0 = np.asarray(z0, dtype=complex)
    ref = np.diag(z0)
    if s_def == "power":
        # Kurokawa: S = F (Z - Z0*) (Z + Z0)^-1 F^-1, F = 1/(2 sqrt(Re Z0))
        f = np.diag(1 / (2 * np.sqrt(z0.real)))
        core = (z - ref.conj()) @ np.linalg.inv(z + ref)
    else:
        if s_def == "pseudo":
            # Marks and Williams: wave normalization sqrt(Re Z0) / |Z0|
            f = np.diag(np.sqrt(z0.real) / np.abs(z0))
        else:
            # traveling waves: wave normalization 1 / sqrt(Z0)
            f = np.diag(1 / np.sqrt(z0))
        core = (z - ref) @ np.linalg.inv(z + ref)
    return f @ core @ np.linalg.inv(f)


def test_reciprocal_network_default_z0():
    # Z = [[100, 50], [50, 150]], z0 = 50
    # (Z + 50I) = [[150, 50], [50, 200]], det = 30000 - 2500 = 27500
    # S = (Z - 50I)(Z + 50I)^-1 = [[7500, 5000], [5000, 12500]] / 27500
    s = np.array([[[3 / 11, 2 / 11], [2 / 11, 5 / 11]]], dtype=complex)
    expected = np.array([[
        [0.01, -0.5],  # 1/100, -50/100
        [0.5, 125.0],  # 50/100, (100*150 - 50*50)/100
    ]])
    np.testing.assert_allclose(s2g(s), expected, rtol=1e-9, atol=1e-12)


def test_non_reciprocal_network():
    # Z = [[100, 10], [200, 50]], z0 = 50
    # (Z + 50I) = [[150, 10], [200, 100]], det = 15000 - 2000 = 13000
    # S = (Z - 50I)(Z + 50I)^-1 = [[3000, 1000], [20000, -2000]] / 13000
    s = np.array([[[3 / 13, 1 / 13], [20 / 13, -2 / 13]]], dtype=complex)
    expected = np.array([[
        [0.01, -0.1],  # 1/100, -10/100
        [2.0, 30.0],   # 200/100, (100*50 - 10*200)/100
    ]])
    np.testing.assert_allclose(s2g(s, 50), expected, rtol=1e-9, atol=1e-12)


def test_complex_impedance_matrix_real_z0():
    z = [[100 + 100j, 50], [50, 150]]
    s = np.array([_z_to_s(z, [50, 50], "traveling")])
    expected = np.array([[
        # 1/(100+100j) = 0.005-0.005j ; -50*(0.005-0.005j)
        [0.005 - 0.005j, -0.25 + 0.25j],
        # 50*(0.005-0.005j) ; 150 - 2500*(0.005-0.005j)
        [0.25 - 0.25j, 137.5 + 12.5j],
    ]])
    np.testing.assert_allclose(s2g(s, 50), expected, rtol=1e-9)


def test_multiple_frequencies():
    s = np.array([
        _z_to_s([[100, 50], [50, 150]], [50, 50], "traveling"),
        _z_to_s([[200, 20], [40, 80]], [50, 50], "traveling"),
    ])
    expected = np.array([
        # 1/100, -50/100 ; 50/100, (15000-2500)/100
        [[0.01, -0.5], [0.5, 125.0]],
        # 1/200, -20/200 ; 40/200, (16000-800)/200
        [[0.005, -0.1], [0.2, 76.0]],
    ])
    result = s2g(s, 50)
    assert result.shape == (2, 2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-12)


def test_unequal_real_port_impedances():
    z0 = np.array([[25.0, 100.0]])
    s = np.array([_z_to_s([[100, 50], [50, 150]], z0[0], "traveling")])
    expected = np.array([[
        [0.01, -0.5],  # 1/100, -50/100
        [0.5, 125.0],  # 50/100, (15000-2500)/100
    ]])
    np.testing.assert_allclose(s2g(s, z0), expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("s_def", ["power", "pseudo", "traveling"])
@pytest.mark.parametrize(
    "ports",
    [[50 + 20j, 50 + 20j], [30 + 40j, 75 - 25j]],
)
def test_complex_z0_each_definition(s_def, ports):
    z0 = np.array([ports])
    s = np.array([_z_to_s([[100, 10], [200, 50]], z0[0], s_def)])
    expected = np.array([[
        [0.01, -0.1],  # 1/100, -10/100
        [2.0, 30.0],   # 200/100, (5000-2000)/100
    ]])
    result = s2g(s, z0, s_def=s_def)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-12)


def test_series_impedance():
    # 50 ohm in series, z0 = 50: S11 = 50/(50+100) = 1/3, S21 = 100/150 = 2/3
    s = np.array([[[1 / 3, 2 / 3], [2 / 3, 1 / 3]]], dtype=complex)
    expected = np.array([[
        [0.0, -1.0],  # open output gives I1 = 0 ; shorted input gives I1 = -I2
        [1.0, 50.0],  # open output gives V2 = V1 ; series impedance = 50
    ]])
    np.testing.assert_allclose(s2g(s, 50), expected, rtol=1e-3, atol=1e-3)


def test_shunt_admittance():
    # 50 ohm to ground, z0 = 50: S11 = (25-50)/(25+50) = -1/3, S21 = 1 + S11 = 2/3
    s = np.array([[[-1 / 3, 2 / 3], [2 / 3, -1 / 3]]], dtype=complex)
    expected = np.array([[
        [0.02, -1.0],  # 1/50 ; shorted input gives I1 = -I2
        [1.0, 0.0],    # V2 = V1 ; shorted input forces V2 = 0
    ]])
    np.testing.assert_allclose(s2g(s, 50), expected, rtol=1e-3, atol=1e-3)
