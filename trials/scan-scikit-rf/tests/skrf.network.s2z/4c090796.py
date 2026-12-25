import numpy as np
import pytest

from skrf.network import s2z


def one_port(value):
    return np.array([[[value]]], dtype=complex)


def check(actual, expected):
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
@pytest.mark.parametrize(
    "s, expected",
    [
        (0, 50),  # 50*(1+0)/(1-0) = 50
        (0.5, 150),  # 50*1.5/0.5 = 150
        (-0.5, 50 / 3),  # 50*0.5/1.5 = 50/3
        (0.5j, 30 + 40j),  # 50*(1+0.5j)/(1-0.5j) = 50*(0.75+1j)/1.25 = 30+40j
    ],
)
def test_one_port_real_reference(s_def, s, expected):
    check(s2z(one_port(s), z0=50, s_def=s_def), one_port(expected))


def test_default_z0_is_50():
    # 50*(1+0.5)/(1-0.5) = 150
    check(s2z(one_port(0.5)), one_port(150))


@pytest.mark.parametrize(
    "s, expected",
    [
        (0, 50 - 25j),  # (0*z0 + conj(z0))/1 = 50-25j
        (0.5, 150 - 25j),  # (25+12.5j + 50-25j)/0.5 = 150-25j
    ],
)
def test_power_one_port_complex_reference(s, expected):
    check(s2z(one_port(s), z0=50 + 25j, s_def="power"), one_port(expected))


def test_default_definition_is_power():
    # power: conj(z0) = 50-25j at S=0
    check(s2z(one_port(0), z0=50 + 25j), one_port(50 - 25j))


def test_power_negative_real_reference():
    # (0.5*(-50+10j) + (-50-10j))/0.5 = (-75-5j)/0.5 = -150-10j
    check(s2z(one_port(0.5), z0=-50 + 10j, s_def="power"), one_port(-150 - 10j))


@pytest.mark.parametrize(
    "s, expected",
    [
        (0, 50 + 25j),  # (1+0)/(1-0)*z0 = 50+25j
        (0.5, 150 + 75j),  # 1.5/0.5*(50+25j) = 150+75j
    ],
)
def test_pseudo_one_port_complex_reference(s, expected):
    check(s2z(one_port(s), z0=50 + 25j, s_def="pseudo"), one_port(expected))


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_two_port_unequal_real_references(s_def):
    s = np.array([[[0, 0.5], [0.5, 0]]], dtype=complex)
    z0 = np.array([[25, 100]], dtype=complex)
    # N = (1-S)^-1 (1+S) = [[5/3, 4/3], [4/3, 5/3]]
    # Z_ij = sqrt(R_i)*N_ij*sqrt(R_j), with sqrt(R) = [5, 10]
    # (both the power and pseudo equations reduce to this here)
    expected = [[[125 / 3, 200 / 3], [200 / 3, 500 / 3]]]
    check(s2z(s, z0=z0, s_def=s_def), expected)


def test_power_two_port_complex_references():
    s = np.array([[[0, 0.5], [0, 0]]], dtype=complex)
    z0 = np.array([[25 + 10j, 100 - 50j]])
    # (1-S)^-1 (SG+G*) = [[conj(z1), 0.5*(z2+conj(z2))], [0, conj(z2)]]
    # F^-1 M F scales M_12 by sqrt(25/100) = 0.5, so Z_12 = 100*0.5 = 50
    expected = [[[25 - 10j, 50], [0, 100 + 50j]]]
    check(s2z(s, z0=z0, s_def="power"), expected)


def test_pseudo_two_port_complex_references():
    s = np.array([[[0, 0.5], [0, 0]]], dtype=complex)
    z0 = np.array([[25 + 10j, 100 - 50j]])
    u1 = 5 / np.sqrt(725)  # sqrt(25)/|25+10j|
    u2 = 10 / np.sqrt(12500)  # sqrt(100)/|100-50j|
    # T = U^-1 S U has only T_12 = 0.5*u2/u1
    # (1-T)^-1 (1+T) G = [[z1, 2*T_12*z2], [0, z2]]
    z12 = u2 / u1 * (100 - 50j)
    expected = [[[25 + 10j, z12], [0, 100 - 50j]]]
    check(s2z(s, z0=z0, s_def="pseudo"), expected)


def test_per_port_reference_vector():
    s = np.zeros((1, 2, 2), dtype=complex)
    # matched ports: Z = diag(z0) = diag(25, 100)
    check(s2z(s, z0=np.array([25, 100])), [[[25, 0], [0, 100]]])


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_frequency_dependent_reference(s_def):
    s = np.array([[[0]], [[0.5]], [[-0.5]]], dtype=complex)
    z0 = np.array([[50], [75], [30]], dtype=complex)
    # 50*1/1 = 50; 75*1.5/0.5 = 225; 30*0.5/1.5 = 10
    check(s2z(s, z0=z0, s_def=s_def), [[[50]], [[225]], [[10]]])


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_full_matrix_matches_documented_equation(s_def):
    s = np.array(
        [[[0.1 + 0.2j, 0.3 - 0.1j, 0.05],
          [0.4j, -0.2, 0.1 + 0.1j],
          [0.2, 0.15 - 0.2j, 0.25j]]]
    )
    z = np.array([50 + 20j, 10 - 30j, 120 + 5j])
    eye = np.eye(3)
    G = np.diag(z)
    if s_def == "power":
        # Z = F^-1 (1-S)^-1 (S G + G*) F, F = diag(1/(2 sqrt|Re z0|))
        F = np.diag(1 / (2 * np.sqrt(np.abs(z.real))))
        expected = np.linalg.inv(F) @ np.linalg.inv(eye - s[0]) @ (s[0] @ G + G.conj()) @ F
    else:
        # Z = (1-U^-1 S U)^-1 (1+U^-1 S U) G, U = diag(sqrt(Re z0)/|z0|)
        U = np.diag(np.sqrt(z.real) / np.abs(z))
        T = np.linalg.inv(U) @ s[0] @ U
        expected = np.linalg.inv(eye - T) @ (eye + T) @ G
    check(s2z(s, z0=z[None, :], s_def=s_def), expected[None, :, :])


# LOOKS WRONG: F is written as diag([1/2\sqrt{|Re(Z_0)|}]), which can be read as sqrt(|Re Z0|)/2; I would expect 1/(2 sqrt{|Re(Z_0)|}), Kurokawa's power-wave normalisation.

# NOT SETTLED: 'traveling' is only described as "the initial implementation"; what equation should it follow, particularly for complex z0?
# NOT SETTLED: a 1-D z0 whose length equals both the number of frequencies and the number of ports could mean either; is it per port or per frequency?
