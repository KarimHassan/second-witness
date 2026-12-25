import numpy as np
import pytest

from skrf.network import s2s_active, s2z_active


def diagonal_s():
    # With no coupling between ports, the active S-parameter of port m is S_mm.
    s = np.zeros((3, 2, 2), dtype=complex)
    s[0] = np.diag([0.5, -0.5])
    s[1] = np.diag([0.5j, 0])
    s[2] = np.diag([0.2, -0.2])
    return s


@pytest.mark.parametrize(
    "gamma, expected",
    [
        (0, 50),               # 50 * (1 + 0) / (1 - 0) = 50
        (0.5, 150),            # 50 * 1.5 / 0.5 = 150
        (-0.5, 50 / 3),        # 50 * 0.5 / 1.5 = 50/3
        (0.5j, 30 + 40j),      # 50 * (1+0.5j)/(1-0.5j) = 50 * (0.6+0.8j)
        (1j, 50j),             # 50 * (1+1j)/(1-1j) = 50 * 1j
    ],
)
def test_one_port_matches_formula(gamma, expected):
    s = np.array([[[gamma]]], dtype=complex)
    a = np.array([1], dtype=complex)
    z = s2z_active(s, 50, a)
    np.testing.assert_allclose(z, np.array([[expected]]), rtol=1e-12, atol=1e-12)


def test_output_shape_is_nfreqs_by_nports():
    z = s2z_active(diagonal_s(), 50, np.array([1, 1], dtype=complex))
    assert z.shape == (3, 2)


def test_diagonal_network_scalar_z0():
    a = np.array([1, 2j], dtype=complex)
    z = s2z_active(diagonal_s(), 50, a)
    expected = np.array([
        [150, 50 / 3],     # 50*1.5/0.5,           50*0.5/1.5
        [30 + 40j, 50],    # 50*(0.6+0.8j),        50*1/1
        [75, 100 / 3],     # 50*1.2/0.8,           50*0.8/1.2
    ])
    np.testing.assert_allclose(z, expected, rtol=1e-12)


def test_diagonal_network_per_port_z0():
    a = np.array([0.5 - 1j, 3], dtype=complex)
    z = s2z_active(diagonal_s(), np.array([50, 75]), a)
    expected = np.array([
        [150, 25],         # 50*1.5/0.5,           75*0.5/1.5
        [30 + 40j, 75],    # 50*(0.6+0.8j),        75*1/1
        [75, 50],          # 50*1.2/0.8,           75*0.8/1.2
    ])
    np.testing.assert_allclose(z, expected, rtol=1e-12)


def test_complex_z0_follows_documented_formula():
    s = np.array([[[0.5]]], dtype=complex)
    z = s2z_active(s, 50 + 10j, np.array([1], dtype=complex))
    # (50+10j) * 1.5 / 0.5 = 150 + 30j
    np.testing.assert_allclose(z, np.array([[150 + 30j]]), rtol=1e-12)


def test_coupled_network_is_consistent_with_active_s():
    s = np.array([
        [[0.1 + 0.2j, 0.3], [0.2j, -0.1]],
        [[0.2, 0.1 - 0.1j], [0.05, 0.3j]],
        [[-0.3j, 0.2], [0.1, 0.25]],
    ])
    z0 = np.array([50, 75])
    a = np.array([1, 0.5j])
    s_act = s2s_active(s, a)
    # documented relation: z_m = z0_m * (1 + s_act_m) / (1 - s_act_m)
    expected = z0 * (1 + s_act) / (1 - s_act)
    np.testing.assert_allclose(s2z_active(s, z0, a), expected, rtol=1e-12)


# LOOKS WRONG: z_m = z0_m(1+s_m)/(1-s_m) is stated for complex z0, but under the power-wave definition I would expect (conj(z0_m)+z0_m*s_m)/(1-s_m); the two agree only for real z0, and the wave definition is not named.
# NOT SETTLED: the documentation does not give the formula for active(s)_m; how is it calculated from s and a (for example sum_k s_mk*a_k/a_m)?
