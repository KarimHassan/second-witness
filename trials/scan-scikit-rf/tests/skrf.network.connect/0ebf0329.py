import itertools

import numpy as np
import pytest

from skrf.network import Network, connect

F = np.array([1e9, 2e9, 3e9])


def make(s, z0=50.0, f=F):
    """Network with the same S-matrix at every frequency (or a 3-D s as given)."""
    s = np.asarray(s, dtype=complex)
    if s.ndim == 2:
        s = np.tile(s, (len(f), 1, 1))
    z = np.empty(s.shape[:2], dtype=complex)
    z[:] = z0
    return Network(f=f, s=s, z0=z, f_unit="Hz")


def random_s(n, seed, nf=len(F)):
    """Non-reciprocal passive S-matrices (largest singular value 0.8)."""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((nf, n, n)) + 1j * rng.standard_normal((nf, n, n))
    return 0.8 * s / np.linalg.norm(s, ord=2, axis=(1, 2))[:, None, None]


def solve_connection(sa, za, k, sb, zb, l, num=1):
    """
    Independent solution of the wave equations, for real positive z0.

    b = S a for the two networks together. At each joint, the waves leaving the
    two connected ports (b_i) scatter off an impedance step and return as a_i:
    a_i = M b_i, with M = [[G, t], [t, -G]],
    G = (z2 - z1)/(z2 + z1), t = 2 sqrt(z1 z2)/(z1 + z2).
    Eliminating the internal waves: S = See + Sei (I - M Sii)^-1 M Sie.
    External ports are listed as remaining A ports, then remaining B ports.
    """
    nf, na, nb = sa.shape[0], sa.shape[1], sb.shape[1]
    s = np.zeros((nf, na + nb, na + nb), dtype=complex)
    s[:, :na, :na] = sa
    s[:, na:, na:] = sb
    z = np.concatenate([np.broadcast_to(za, (na,)), np.broadcast_to(zb, (nb,))]).astype(float)
    internal = []
    for i in range(num):
        internal += [k + i, na + l + i]
    external = [p for p in range(na + nb) if p not in internal]
    m = np.zeros((2 * num, 2 * num))
    for i in range(num):
        z1, z2 = z[k + i], z[na + l + i]
        g = (z2 - z1) / (z2 + z1)
        t = 2 * np.sqrt(z1 * z2) / (z1 + z2)
        m[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[g, t], [t, -g]]
    see = s[:, external][:, :, external]
    sei = s[:, external][:, :, internal]
    sie = s[:, internal][:, :, external]
    sii = s[:, internal][:, :, internal]
    out = see + sei @ np.linalg.solve(np.eye(2 * num) - m @ sii, m @ sie)
    return out, z[external]


def assert_equal_up_to_port_order(result, s_exp, z_exp):
    """The documentation does not give the port order, so accept any consistent one."""
    n = len(z_exp)
    assert result.nports == n
    for perm in itertools.permutations(range(n)):
        p = list(perm)
        s_p = s_exp[:, p][:, :, p]
        if np.allclose(result.s, s_p, atol=1e-9) and np.allclose(result.z0, z_exp[p], atol=1e-9):
            return
    pytest.fail("result does not match the expected network under any port order")


def test_cascade_of_matched_attenuators():
    a = make([[0, 0.5], [0.5, 0]])
    b = make([[0, 0.4], [0.4, 0]])
    c = connect(a, 1, b, 0)
    # S21 = S12 = 0.5 * 0.4 = 0.2; no reflections
    expected = np.tile([[0, 0.2], [0.2, 0]], (3, 1, 1))
    assert c.nports == 2
    np.testing.assert_allclose(c.s, expected, atol=1e-12)
    np.testing.assert_allclose(c.f, F)
    np.testing.assert_allclose(c.z0, 50)


def test_cascade_with_multiple_reflections():
    a = make([[0.1, 0.5], [0.5, 0.2]])
    b = make([[0.3, 0.4], [0.4, 0.1]])
    c = connect(a, 1, b, 0)
    d = 1 - 0.2 * 0.3  # loop between A22 and B11 = 0.94
    s11 = 0.1 + 0.5 * 0.3 * 0.5 / d  # A11 + A12 B11 A21 / d
    s12 = 0.5 * 0.4 / d  # A12 B12 / d
    s21 = 0.4 * 0.5 / d  # B21 A21 / d
    s22 = 0.1 + 0.4 * 0.2 * 0.4 / d  # B22 + B21 A22 B12 / d
    np.testing.assert_allclose(c.s, np.tile([[s11, s12], [s21, s22]], (3, 1, 1)), atol=1e-12)


def test_nonreciprocal_cascade_keeps_direction():
    a = make([[0, 0.1], [0.9, 0]])
    b = make([[0, 0.2], [0.7, 0]])
    c = connect(a, 1, b, 0)
    # S21 = 0.9 * 0.7 = 0.63; S12 = 0.1 * 0.2 = 0.02
    np.testing.assert_allclose(c.s, np.tile([[0, 0.02], [0.63, 0]], (3, 1, 1)), atol=1e-12)


def test_frequency_dependent_delay_lines_add_phase():
    phase_a = np.array([0.1, 0.2, 0.3])
    phase_b = np.array([0.5, 1.0, 1.5])

    def line(phase):
        s = np.zeros((3, 2, 2), dtype=complex)
        s[:, 0, 1] = s[:, 1, 0] = np.exp(-1j * phase)
        return make(s)

    c = connect(line(phase_a), 1, line(phase_b), 0)
    # S21 = exp(-j pa) exp(-j pb) = exp(-j (pa + pb))
    expected = np.exp(-1j * np.array([0.6, 1.2, 1.8]))
    np.testing.assert_allclose(c.s[:, 1, 0], expected, atol=1e-12)
    np.testing.assert_allclose(c.s[:, 0, 1], expected, atol=1e-12)
    np.testing.assert_allclose(c.s[:, 0, 0], 0, atol=1e-12)
    np.testing.assert_allclose(c.s[:, 1, 1], 0, atol=1e-12)


def test_impedance_step_between_two_thrus():
    a = make([[0, 1], [1, 0]], z0=50)
    b = make([[0, 1], [1, 0]], z0=75)
    c = connect(a, 1, b, 0)
    g = (75 - 50) / (75 + 50)  # 0.2
    t = 2 * np.sqrt(50 * 75) / (50 + 75)  # 0.9797958971
    np.testing.assert_allclose(c.s, np.tile([[g, t], [t, -g]], (3, 1, 1)), atol=1e-12)
    np.testing.assert_allclose(c.z0, np.tile([50, 75], (3, 1)))


def test_matched_load_of_other_impedance_is_seen_through_thru():
    thru = make([[0, 1], [1, 0]], z0=50)
    load = make([[0]], z0=75)  # a 75 ohm resistor
    c = connect(thru, 1, load, 0)
    # (75 - 50) / (75 + 50) = 0.2
    assert c.nports == 1
    np.testing.assert_allclose(c.s, 0.2, atol=1e-12)
    np.testing.assert_allclose(c.z0, 50)


def test_short_through_attenuator():
    att = make([[0, 0.5], [0.5, 0]])
    short = make([[-1]])
    c = connect(att, 1, short, 0)
    # 0.5 * (-1) * 0.5 = -0.25
    np.testing.assert_allclose(c.s, -0.25, atol=1e-12)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_terminating_one_port_of_three_port(k):
    sa, sb = random_s(3, 1), random_s(1, 2)
    za, zb = [30.0, 50.0, 70.0], [90.0]
    c = connect(make(sa, za), k, make(sb, zb), 0)
    s_exp, z_exp = solve_connection(sa, za, k, sb, zb, 0)
    assert_equal_up_to_port_order(c, s_exp, z_exp)


@pytest.mark.parametrize("k,l", [(0, 0), (1, 1), (2, 0), (1, 0)])
def test_three_port_to_two_port_with_mismatch(k, l):
    sa, sb = random_s(3, 3), random_s(2, 4)
    za, zb = [30.0, 50.0, 70.0], [90.0, 110.0]
    c = connect(make(sa, za), k, make(sb, zb), l)
    s_exp, z_exp = solve_connection(sa, za, k, sb, zb, l)
    assert_equal_up_to_port_order(c, s_exp, z_exp)


@pytest.mark.parametrize("k,l", [(0, 0), (2, 1), (1, 2)])
def test_two_consecutive_ports(k, l):
    sa, sb = random_s(4, 5), random_s(4, 6)
    za, zb = [20.0, 30.0, 40.0, 50.0], [60.0, 70.0, 80.0, 90.0]
    c = connect(make(sa, za), k, make(sb, zb), l, num=2)
    s_exp, z_exp = solve_connection(sa, za, k, sb, zb, l, num=2)
    # 4 + 4 - 2*2 = 4 ports
    assert_equal_up_to_port_order(c, s_exp, z_exp)


def test_port_names_give_same_result_as_indices():
    a = make(random_s(2, 7))
    b = make(random_s(2, 8))
    by_index = connect(a, 1, b, 0)
    a.port_names = ["in", "out"]
    b.port_names = ["left", "right"]
    by_name = connect(a, "out", b, "left")
    np.testing.assert_allclose(by_name.s, by_index.s, atol=1e-12)
    np.testing.assert_allclose(by_name.z0, by_index.z0)


def test_only_overlapping_frequencies_are_kept():
    fa = np.array([1e9, 2e9, 3e9, 4e9])
    fb = np.array([3e9, 4e9, 5e9])
    sa = random_s(2, 9, nf=4)
    sb = random_s(2, 10, nf=3)
    c = connect(make(sa, f=fa), 1, make(sb, f=fb), 0)
    # common points: 3 and 4 GHz = A indices 2, 3 and B indices 0, 1
    s_exp, _ = solve_connection(sa[2:], 50, 1, sb[:2], 50, 0)
    np.testing.assert_allclose(c.f, [3e9, 4e9])
    np.testing.assert_allclose(c.s, s_exp, atol=1e-9)


# NOT SETTLED: The order of the ports in the result is not stated (for example when a 2-port is connected to a middle port of a multiport); does B's free port take position k, or do all remaining A ports come before B's?
# NOT SETTLED: "Overlapping frequencies" does not cover grids whose ranges overlap but whose points differ; should the result use only shared points, or interpolate onto one network's grid?
