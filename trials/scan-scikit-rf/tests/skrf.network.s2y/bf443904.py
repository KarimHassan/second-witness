import numpy as np
import pytest

from skrf.network import s2y

DEFS = ["power", "pseudo", "traveling"]


def check(actual, expected):
    expected = np.asarray(expected, dtype=complex)
    assert np.shape(actual) == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("s_def", DEFS)
@pytest.mark.parametrize(
    "gamma, y",
    [
        # Z = 50*(1+0)/(1-0) = 50, Y = 1/50 = 0.02
        (0, 0.02),
        # Z = 50*1.5/0.5 = 150, Y = 1/150
        (0.5, 1 / 150),
        # Z = 50*(2/3)/(4/3) = 25, Y = 1/25 = 0.04
        (-1 / 3, 0.04),
        # Z = 50*(1+0.5j)/(1-0.5j) = 30+40j, Y = (30-40j)/2500 = 0.012-0.016j
        (0.5j, 0.012 - 0.016j),
    ],
)
def test_one_port_real_reference(s_def, gamma, y):
    s = np.array([[[gamma]]], dtype=complex)
    check(s2y(s, z0=50, s_def=s_def), [[[y]]])


def test_default_reference_impedance_is_50_ohm():
    s = np.zeros((1, 2, 2), dtype=complex)
    # matched ports: Y = I/50 = 0.02*I
    check(s2y(s), [[[0.02, 0], [0, 0.02]]])


@pytest.mark.parametrize("s_def", DEFS)
def test_series_resistor_two_port(s_def):
    # series R=50, z0=50: S11 = 50/(50+100) = 1/3, S21 = 100/150 = 2/3
    s = np.array([[[1 / 3, 2 / 3], [2 / 3, 1 / 3]]], dtype=complex)
    # Y = (1/50)*[[1,-1],[-1,1]]
    check(s2y(s, z0=50, s_def=s_def), [[[0.02, -0.02], [-0.02, 0.02]]])


@pytest.mark.parametrize("s_def", DEFS)
def test_resistive_t_network(s_def):
    # Z = [[100,50],[50,100]]: (Z-50I)(Z+50I)^-1 = 5000/20000 = 0.25 in every entry
    s = np.full((1, 2, 2), 0.25, dtype=complex)
    # Y = Z^-1 = [[100,-50],[-50,100]]/(10000-2500)
    expected = [[[100 / 7500, -50 / 7500], [-50 / 7500, 100 / 7500]]]
    check(s2y(s, z0=50, s_def=s_def), expected)


@pytest.mark.parametrize("s_def", DEFS)
def test_non_reciprocal_two_port(s_def):
    s = np.array([[[0, 0], [0.5, 0]]], dtype=complex)
    # S^2 = 0, so Y = (I-S)(I+S)^-1/50 = (I-S)^2/50 = (I-2S)/50
    # = [[0.02, 0], [-0.02, 0.02]]
    check(s2y(s, z0=50, s_def=s_def), [[[0.02, 0], [-0.02, 0.02]]])


@pytest.mark.parametrize("s_def", DEFS)
def test_unequal_real_port_impedances(s_def):
    # series R=25, z1=50, z2=75, R+z1+z2 = 150
    # S11 = (25+75-50)/150 = 1/3, S22 = (25+50-75)/150 = 0
    # S21 = S12 = 2*sqrt(50*75)/150
    t = 2 * np.sqrt(50 * 75) / 150
    s = np.array([[[1 / 3, t], [t, 0]]], dtype=complex)
    z0 = np.array([[50, 75]], dtype=complex)
    # Y = (1/25)*[[1,-1],[-1,1]]
    check(s2y(s, z0=z0, s_def=s_def), [[[0.04, -0.04], [-0.04, 0.04]]])


@pytest.mark.parametrize(
    "s_def, gamma, y",
    [
        # power, S=0: Z = conj(z0) = 50-25j, Y = (50+25j)/3125
        ("power", 0, (50 + 25j) / 3125),
        # power, Z = (S*z0 + conj(z0))/(1-S)
        # = (25+12.5j + 50-25j)/0.5 = 150-25j, Y = (150+25j)/23125
        ("power", 0.5, (150 + 25j) / 23125),
        # pseudo, S=0: Z = z0 = 50+25j, Y = (50-25j)/3125
        ("pseudo", 0, (50 - 25j) / 3125),
        # pseudo, Z = z0*(1+S)/(1-S) = 3*(50+25j) = 150+75j, Y = (150-75j)/28125
        ("pseudo", 0.5, (150 - 75j) / 28125),
    ],
)
def test_one_port_complex_reference(s_def, gamma, y):
    s = np.array([[[gamma]]], dtype=complex)
    check(s2y(s, z0=50 + 25j, s_def=s_def), [[[y]]])


def test_default_s_def_is_power():
    s = np.zeros((1, 1, 1), dtype=complex)
    # power waves, S=0: Z = conj(50+25j), Y = (50+25j)/3125
    check(s2y(s, z0=50 + 25j), [[[(50 + 25j) / 3125]]])


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_unequal_complex_port_impedances_multi_frequency(s_def):
    z = np.array(
        [
            [[60 + 10j, 20], [5 - 15j, 80 - 5j]],
            [[30 - 20j, 10j], [25, 45 + 35j]],
            [[100, 40], [40, 70]],
        ],
        dtype=complex,
    )
    z0 = np.array(
        [[50 + 25j, 75 - 10j], [20 - 5j, 90 + 40j], [35 + 15j, 60 - 30j]]
    )
    s = np.empty_like(z)
    y = np.empty_like(z)
    for k in range(3):
        G = np.diag(z0[k])
        if s_def == "power":
            # Kurokawa: S = F (Z - G*) (Z + G)^-1 F^-1,
            # F = diag(1/(2*sqrt(|Re z0|)))
            F = np.diag(1 / (2 * np.sqrt(np.abs(z0[k].real))))
            M = (z[k] - G.conj()) @ np.linalg.inv(z[k] + G)
        else:
            # Marks & Williams: S = U (Z - G) (Z + G)^-1 U^-1,
            # U = diag(sqrt(Re z0)/(2*|z0|))
            F = np.diag(np.sqrt(z0[k].real) / (2 * np.abs(z0[k])))
            M = (z[k] - G) @ np.linalg.inv(z[k] + G)
        s[k] = F @ M @ np.linalg.inv(F)
        # Y = [[z22,-z12],[-z21,z11]] / (z11*z22 - z12*z21)
        (a, b), (c, d) = z[k]
        y[k] = np.array([[d, -b], [-c, a]]) / (a * d - b * c)
    check(s2y(s, z0=z0, s_def=s_def), y)


# LOOKS WRONG: "Equations are the inverse of s2z", I would expect "the result is the matrix inverse of the s2z result (Y = Z^-1)", because the inverse conversion of s2z is z2s, which does not yield admittances.
# NOT SETTLED: "traveling" is described only as "the initial implementation"; what formula, including which square root of a complex z0, does it use for complex port impedances?
# NOT SETTLED: when the number of frequencies equals the number of ports, is a 1-D z0 read as one impedance per port or one per frequency?
