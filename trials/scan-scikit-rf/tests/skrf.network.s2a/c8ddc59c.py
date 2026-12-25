import numpy as np
import pytest

from skrf.network import s2a

S_DEFS = ["power", "pseudo", "traveling"]


def series_s(Z, z1, z2, s_def):
    """S-matrices of a series impedance Z (V1 - V2 = Z*I1, I2 = -I1)."""
    Z = np.asarray(Z, dtype=complex)
    z1 = z1 * np.ones_like(Z)
    z2 = z2 * np.ones_like(Z)
    total = Z + z1 + z2
    s = np.zeros((len(Z), 2, 2), dtype=complex)
    if s_def == "power":
        # Kurokawa: S11 = (Zin - conj(z1)) / (Zin + z1), with Zin = Z + z2
        s[:, 0, 0] = (Z + z2 - z1.conj()) / total
        s[:, 1, 1] = (Z + z1 - z2.conj()) / total
        # S21 = S12 = 2*sqrt(Re z1 * Re z2) / total
        s[:, 1, 0] = s[:, 0, 1] = 2 * np.sqrt(z1.real * z2.real) / total
    else:
        # S11 = (Zin - z1) / (Zin + z1)
        s[:, 0, 0] = (Z + z2 - z1) / total
        s[:, 1, 1] = (Z + z1 - z2) / total
        if s_def == "traveling":
            # a, b = (V +/- z0*I) / (2*sqrt(z0))
            s[:, 1, 0] = s[:, 0, 1] = 2 * np.sqrt(z1) * np.sqrt(z2) / total
        else:
            # pseudo: a, b = k*(V +/- z0*I)/2, with k = sqrt(Re z0)/|z0|
            k1 = np.sqrt(z1.real) / np.abs(z1)
            k2 = np.sqrt(z2.real) / np.abs(z2)
            s[:, 1, 0] = 2 * z2 * k2 / (k1 * total)
            s[:, 0, 1] = 2 * z1 * k1 / (k2 * total)
    return s


def series_abcd(Z):
    # A = 1, B = Z, C = 0, D = 1
    return np.array([[[1, z], [0, 1]] for z in Z], dtype=complex)


def test_thru_is_identity():
    s = np.array([[[0, 1], [1, 0]]], dtype=complex)
    # A = (1*1 + 1)/2 = 1, B = 50*(1 - 1)/2 = 0
    # C = (1 - 1)/(2*50) = 0, D = (1 + 1)/2 = 1
    np.testing.assert_allclose(s2a(s, 50), np.eye(2)[None], atol=1e-12)


def test_general_nonreciprocal_network():
    s = np.array([[[0.5, 0.1], [2.0, 0.2]]], dtype=complex)
    # A = (1.5*0.8 + 0.1*2)/(2*2) = 1.4/4 = 0.35
    # B = 50*(1.5*1.2 - 0.2)/4 = 50*1.6/4 = 20
    # C = (0.5*0.8 - 0.2)/(4*50) = 0.2/200 = 0.001
    # D = (0.5*1.2 + 0.2)/4 = 0.8/4 = 0.2
    expected = np.array([[[0.35, 20], [0.001, 0.2]]])
    np.testing.assert_allclose(s2a(s, 50), expected, atol=1e-12)


def test_default_z0_is_50():
    s = np.array([[[0.5, 0.1], [2.0, 0.2]]], dtype=complex)
    # same arithmetic as the z0 = 50 case above
    expected = np.array([[[0.35, 20], [0.001, 0.2]]])
    np.testing.assert_allclose(s2a(s), expected, atol=1e-12)


def test_scalar_z0_other_than_50():
    s = np.array([[[0.5, 0.1], [2.0, 0.2]]], dtype=complex)
    # A = 0.35, B = 75*1.6/4 = 30, C = 0.2/(4*75) = 1/1500, D = 0.2
    expected = np.array([[[0.35, 30], [1 / 1500, 0.2]]])
    np.testing.assert_allclose(s2a(s, 75), expected, atol=1e-12)


def test_shunt_admittance_multiple_frequencies():
    Y = np.array([0.02, 0.01j, 0.005 - 0.03j])
    y = Y * 50
    s = np.zeros((3, 2, 2), dtype=complex)
    # S11 = S22 = -y/(2 + y), S21 = S12 = 2/(2 + y)
    s[:, 0, 0] = s[:, 1, 1] = -y / (2 + y)
    s[:, 0, 1] = s[:, 1, 0] = 2 / (2 + y)
    # A = 1, B = 0, C = Y, D = 1
    expected = np.array([[[1, 0], [v, 1]] for v in Y])
    result = s2a(s, 50)
    assert result.shape == (3, 2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_matched_line():
    theta = np.array([0.3, 1.2, 2.5])
    s = np.zeros((3, 2, 2), dtype=complex)
    s[:, 0, 1] = s[:, 1, 0] = np.exp(-1j * theta)
    # A = D = cos(theta), B = j*50*sin(theta), C = j*sin(theta)/50
    expected = np.array(
        [[[np.cos(t), 50j * np.sin(t)], [1j * np.sin(t) / 50, np.cos(t)]]
         for t in theta]
    )
    np.testing.assert_allclose(s2a(s, 50), expected, atol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_series_element_unequal_real_z0(s_def):
    Z = np.array([10, 25 + 40j, -60j])
    z0 = np.array([[50, 75], [20, 100], [90, 30]], dtype=float)
    # with real z0 all three definitions give the same S
    s = series_s(Z, z0[:, 0], z0[:, 1], "traveling")
    np.testing.assert_allclose(
        s2a(s, z0, s_def=s_def), series_abcd(Z), atol=1e-10
    )


@pytest.mark.parametrize("s_def", S_DEFS)
def test_series_element_complex_z0(s_def):
    Z = np.array([10, 25 + 40j, -60j])
    z0 = np.array(
        [[50 + 10j, 75 - 20j], [20 - 15j, 100 + 30j], [90 + 45j, 30 + 5j]]
    )
    s = series_s(Z, z0[:, 0], z0[:, 1], s_def)
    # ABCD of a series element is [[1, Z], [0, 1]] whatever the reference
    np.testing.assert_allclose(
        s2a(s, z0, s_def=s_def), series_abcd(Z), atol=1e-10
    )


@pytest.mark.parametrize("s_def", S_DEFS)
def test_series_element_scalar_complex_z0(s_def):
    Z = np.array([15 - 5j, 80 + 20j])
    z0 = 40 + 25j
    s = series_s(Z, z0, z0, s_def)
    # ABCD = [[1, Z], [0, 1]]
    np.testing.assert_allclose(
        s2a(s, z0, s_def=s_def), series_abcd(Z), atol=1e-10
    )


# LOOKS WRONG: `s` is documented as "impedance parameter matrix", expected "scattering parameter matrix", since the function converts S-parameters.
# LOOKS WRONG: the return is documented as "scattering transfer parameters (aka wave cascading matrix)", expected ABCD (chain) parameters, since the summary says ABCD and T-parameters are a different matrix.

# NOT SETTLED: the value of S_DEF_DEFAULT is not given, so which of 'power', 'pseudo' or 'traveling' applies to complex z0 when s_def is omitted?
