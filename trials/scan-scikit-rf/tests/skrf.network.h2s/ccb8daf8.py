import numpy as np
import pytest

from skrf.network import h2s

S_DEFS = ["power", "pseudo", "traveling"]

# Hybrid parameters are defined by [V1, I2] = H [I1, V2].
# Solving for [V1, V2] gives the impedance matrix:
#   z11 = det(h)/h22, z12 = h12/h22, z21 = -h21/h22, z22 = 1/h22


def s_from_z(z, z0, s_def):
    """Textbook S from Z for one frequency and port impedances z0 (length 2)."""
    z0 = np.asarray(z0, dtype=complex)
    G = np.diag(z0)
    if s_def == "power":
        # Kurokawa: S = F (Z - G*) (Z + G)^-1 F^-1, F = diag(1/(2 sqrt(Re z0)))
        F = np.diag(1 / (2 * np.sqrt(z0.real)))
        return F @ (z - G.conj()) @ np.linalg.inv(z + G) @ np.linalg.inv(F)
    if s_def == "pseudo":
        # Marks & Williams: S = U (Z - G) (Z + G)^-1 U^-1, U = diag(sqrt(Re z0)/|z0|)
        U = np.diag(np.sqrt(z0.real) / np.abs(z0))
    else:
        # Traveling waves: S = U (Z - G) (Z + G)^-1 U^-1, U = diag(1/sqrt(z0))
        U = np.diag(1 / np.sqrt(z0))
    return U @ (z - G) @ np.linalg.inv(z + G) @ np.linalg.inv(U)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_active_two_port_real_z0(s_def):
    h = np.array([[[100, 2], [3, 0.04]]], dtype=complex)
    # det(h) = 100*0.04 - 2*3 = -2
    # Z = [[-2/0.04, 2/0.04], [-3/0.04, 1/0.04]] = [[-50, 50], [-75, 25]]
    # Z - 50I = [[-100, 50], [-75, -25]]
    # Z + 50I = [[0, 50], [-75, 75]], inverse = [[75, -50], [75, 0]]/3750
    # S = [[-3750, 5000], [-7500, 3750]]/3750
    expected = np.array([[[-1, 4 / 3], [-2, 1]]])
    np.testing.assert_allclose(h2s(h, 50, s_def=s_def), expected, atol=1e-12)


def test_t_network_default_arguments():
    # Z = [[75, 25], [25, 75]], det(Z) = 5000
    # h = [[5000/75, 25/75], [-25/75, 1/75]]
    h = np.array([[[200 / 3, 1 / 3], [-1 / 3, 1 / 75]]], dtype=complex)
    # Even mode: z = 100, gamma = (100-50)/(100+50) = 1/3
    # Odd mode:  z = 50,  gamma = 0
    # S11 = S22 = (1/3 + 0)/2 = 1/6, S12 = S21 = (1/3 - 0)/2 = 1/6
    expected = np.full((1, 2, 2), 1 / 6)
    np.testing.assert_allclose(h2s(h), expected, atol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_uncoupled_ports_unequal_real_z0(s_def):
    # h12 = h21 = 0: port 1 is h11 = 150 ohm, port 2 is 1/h22 = 50 ohm
    h = np.array([[[150, 0], [0, 0.02]]], dtype=complex)
    # S11 = (150-50)/(150+50) = 0.5
    # S22 = (50-100)/(50+100) = -1/3
    expected = np.array([[[0.5, 0], [0, -1 / 3]]])
    result = h2s(h, np.array([50, 100]), s_def=s_def)
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize(
    "s_def, s11, s22",
    [
        # (Z - z0*)/(Z + z0)
        # S11 = (50-50+50j)/(100+50j) = 0.2+0.4j
        # S22 = (100-50+50j)/(150+50j) = 0.4+0.2j
        ("power", 0.2 + 0.4j, 0.4 + 0.2j),
        # (Z - z0)/(Z + z0)
        # S11 = (-50j)/(100+50j) = -0.2-0.4j
        # S22 = (50-50j)/(150+50j) = 0.2-0.4j
        ("pseudo", -0.2 - 0.4j, 0.2 - 0.4j),
        ("traveling", -0.2 - 0.4j, 0.2 - 0.4j),
    ],
)
def test_uncoupled_ports_complex_z0(s_def, s11, s22):
    # port 1 is h11 = 50 ohm, port 2 is 1/h22 = 100 ohm
    h = np.array([[[50, 0], [0, 0.01]]], dtype=complex)
    expected = np.array([[[s11, 0], [0, s22]]])
    result = h2s(h, 50 + 50j, s_def=s_def)
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_coupled_multifrequency_unequal_complex_z0(s_def):
    h = np.array(
        [
            [[40 + 10j, 0.2 + 0.1j], [3 - 1j, 0.02 + 0.005j]],
            [[60 - 20j, 0.05j], [-2 + 2j, 0.01 - 0.002j]],
        ]
    )
    z0 = np.array([[50 + 20j, 75 - 10j], [30 - 5j, 90 + 40j]])
    expected = []
    for m, ref in zip(h, z0):
        # z11 = det(h)/h22, z12 = h12/h22, z21 = -h21/h22, z22 = 1/h22
        det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
        z = np.array([[det, m[0, 1]], [-m[1, 0], 1]]) / m[1, 1]
        # S from the wave definition selected by s_def (see s_from_z)
        expected.append(s_from_z(z, ref, s_def))
    result = h2s(h, z0, s_def=s_def)
    assert result.shape == (2, 2, 2)
    np.testing.assert_allclose(result, np.array(expected), rtol=1e-10, atol=1e-12)


# NOT SETTLED: The documentation does not give the value of S_DEF_DEFAULT, so which wave definition applies when z0 is complex and s_def is omitted?
