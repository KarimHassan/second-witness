import numpy as np
import pytest

from skrf.network import z2s


def stack(matrix, nfreq=3):
    """Repeat one impedance matrix over frequency: shape (nfreq, n, n)."""
    m = np.array(matrix, dtype=complex)
    return np.tile(m, (nfreq, 1, 1))


def check(actual, expected_matrix, nfreq=3):
    expected = stack(expected_matrix, nfreq)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
@pytest.mark.parametrize(
    "z, expected",
    [
        # (50 - 50) / (50 + 50) = 0
        (50, 0),
        # (100 - 50) / (100 + 50) = 1/3
        (100, 1 / 3),
        # (25 - 50) / (25 + 50) = -1/3
        (25, -1 / 3),
        # (-25+25j)/(75+25j) = (-25+25j)(75-25j)/6250 = -0.2+0.4j
        (25 + 25j, -0.2 + 0.4j),
    ],
)
def test_one_port_real_reference(s_def, z, expected):
    s = z2s(stack([[z]]), z0=50, s_def=s_def)
    check(s, [[expected]])


def test_default_reference_is_50_ohm():
    # (150 - 50) / (150 + 50) = 0.5
    check(z2s(stack([[150]])), [[0.5]])


def test_one_port_power_complex_reference():
    # (100 - (50-50j)) / (100 + 50+50j) = (50+50j)/(150+50j) = 0.4+0.2j
    s = z2s(stack([[100]]), z0=50 + 50j, s_def="power")
    check(s, [[0.4 + 0.2j]])


def test_one_port_pseudo_complex_reference():
    # (100 - (50+50j)) / (100 + 50+50j) = (50-50j)/(150+50j) = 0.2-0.4j
    s = z2s(stack([[100]]), z0=50 + 50j, s_def="pseudo")
    check(s, [[0.2 - 0.4j]])


def test_power_conjugate_match_has_no_reflection():
    # z = z0* = 30-40j, so z - z0* = 0
    s = z2s(stack([[30 - 40j]]), z0=30 + 40j, s_def="power")
    check(s, [[0]])


def test_pseudo_equal_impedance_has_no_reflection():
    # z = z0 = 30+40j, so z - z0 = 0
    s = z2s(stack([[30 + 40j]]), z0=30 + 40j, s_def="pseudo")
    check(s, [[0]])


def test_default_definition_is_power():
    # power: (100 - (50-50j)) / (150+50j) = 0.4+0.2j
    s = z2s(stack([[100]]), z0=50 + 50j)
    check(s, [[0.4 + 0.2j]])


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_two_port_equal_real_reference(s_def):
    # Z-G = [[25,25],[25,25]], (Z+G)^-1 = [[125,-25],[-25,125]]/15000
    # product: every entry = (25*125 - 25*25)/15000 = 1/6
    s = z2s(stack([[75, 25], [25, 75]]), z0=50, s_def=s_def)
    check(s, [[1 / 6, 1 / 6], [1 / 6, 1 / 6]])


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_two_port_unequal_real_reference(s_def):
    # Z-G = [[50,50],[50,0]], (Z+G)^-1 = [[200,-50],[-50,150]]/27500
    # M = [[7500,5000],[10000,-2500]]/27500
    # S_ij = M_ij*sqrt(R_j/R_i): S01 = (2/11)*sqrt(2), S10 = (4/11)/sqrt(2)
    s = z2s(stack([[100, 50], [50, 100]]), z0=[50, 100], s_def=s_def)
    off = 2 * np.sqrt(2) / 11
    check(s, [[3 / 11, off], [off, -1 / 11]])


def test_two_port_power_complex_reference():
    # Z-G* = [[50+50j,50],[50,-100j]]
    # (Z+G)^-1 = [[200-100j,-50],[-50,150+50j]]/(32500-5000j)
    # M = [[12500+5000j,5000],[10000,2500-15000j]]/(2500*(13-2j))
    # S01 = M01*sqrt(2), S10 = M10/sqrt(2)
    s = z2s(stack([[100, 50], [50, 100]]),
            z0=[50 + 50j, 100 - 100j], s_def="power")
    d = 13 - 2j
    off = 2 * np.sqrt(2) / d
    check(s, [[(5 + 2j) / d, off], [off, (1 - 6j) / d]])


def test_two_port_pseudo_complex_reference():
    # Z-G = [[50-50j,50],[50,100j]], same (Z+G)^-1 as the power case
    # M = [[2500-15000j,5000+5000j],[10000-10000j,-7500+15000j]]/(2500*(13-2j))
    # U = [0.1, 1/(10*sqrt(2))], so S01 = M01*sqrt(2), S10 = M10/sqrt(2)
    s = z2s(stack([[100, 50], [50, 100]]),
            z0=[50 + 50j, 100 - 100j], s_def="pseudo")
    d = 13 - 2j
    check(s, [[(1 - 6j) / d, 2 * np.sqrt(2) * (1 + 1j) / d],
              [2 * np.sqrt(2) * (1 - 1j) / d, (-3 + 6j) / d]])


def test_power_uses_absolute_real_part_of_reference():
    # z0 = [50,-100]: Z-G* = [[50,50],[50,200]]
    # (Z+G)^-1 = [[150,50],[50,0]]^-1 = [[0,0.02],[0.02,-0.06]]
    # M = [[1,-2],[4,-11]]
    # F0/F1 = sqrt(|-100|/50) = sqrt(2): S01 = -2*sqrt(2), S10 = 4/sqrt(2)
    s = z2s(stack([[100, 50], [50, 100]]), z0=[50, -100], s_def="power")
    check(s, [[1, -2 * np.sqrt(2)], [2 * np.sqrt(2), -11]])


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_frequency_dependent_reference(s_def):
    z = stack([[100]])
    z0 = np.array([[50], [100], [300]], dtype=complex)
    # (100-50)/150 = 1/3; (100-100)/200 = 0; (100-300)/400 = -0.5
    expected = np.array([1 / 3, 0, -0.5], dtype=complex).reshape(3, 1, 1)
    s = z2s(z, z0=z0, s_def=s_def)
    assert s.shape == expected.shape
    np.testing.assert_allclose(s, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_frequency_dependent_impedance(s_def):
    z = np.array([50, 150, 25 + 25j], dtype=complex).reshape(3, 1, 1)
    # 0/100 = 0; 100/200 = 0.5; (-25+25j)/(75+25j) = -0.2+0.4j
    expected = np.array([0, 0.5, -0.2 + 0.4j]).reshape(3, 1, 1)
    s = z2s(z, z0=50, s_def=s_def)
    assert s.shape == expected.shape
    np.testing.assert_allclose(s, expected, rtol=1e-10, atol=1e-12)


# LOOKS WRONG: F is written as diag([1/2\sqrt{|Re(Z_0)|}]), I would expect diag([1/(2\sqrt{|Re(Z_0)|})]) as in Kurokawa, because the text as written can be read as sqrt(|Re(Z_0)|)/2, which changes the off-diagonal terms for unequal port impedances.

# NOT SETTLED: 'traveling' is described only as the initial implementation; what formula does it use, particularly for complex z0?
# NOT SETTLED: when the number of frequencies equals the number of ports, is a one-dimensional z0 read as per port or per frequency?
