import numpy as np
import pytest

from skrf.network import Network, innerconnect

FREQS = np.array([1e9, 2e9, 3e9])


def make_network(s, z0=50.0):
    s = np.array(s, dtype=complex)
    z = np.zeros(s.shape[:2], dtype=complex)
    z[:] = z0
    return Network(s=s, f=FREQS.copy(), z0=z, f_unit="Hz")


def random_s(nports, seed=0):
    rng = np.random.default_rng(seed)
    shape = (len(FREQS), nports, nports)
    s = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    # Scale each matrix to spectral norm 0.8 so it is passive
    return 0.8 * s / np.linalg.norm(s, ord=2, axis=(1, 2))[:, None, None]


def reference_connect(s, pairs):
    """Solve b = S a with a_k = b_l and a_l = b_k (equal real z0)."""
    n = s.shape[1]
    internal = [p for pair in pairs for p in pair]
    external = [p for p in range(n) if p not in internal]
    perm = np.zeros((len(internal), len(internal)))
    for i in range(len(pairs)):
        perm[2 * i, 2 * i + 1] = 1
        perm[2 * i + 1, 2 * i] = 1
    out = []
    for m in s:
        see = m[np.ix_(external, external)]
        sei = m[np.ix_(external, internal)]
        sie = m[np.ix_(internal, external)]
        sii = m[np.ix_(internal, internal)]
        # a_i = P b_i and b_i = Sie a_e + Sii a_i
        # => S' = See + Sei (I - P Sii)^-1 P Sie
        x = np.linalg.solve(np.eye(len(internal)) - perm @ sii, perm @ sie)
        out.append(see + sei @ x)
    return np.array(out)


def series_s(z, z1, z2):
    """S-matrix of a series impedance between real references z1 and z2."""
    d = z + z1 + z2
    t = 2 * np.sqrt(z1 * z2) / d
    return np.array([[(z + z2 - z1) / d, t], [t, (z + z1 - z2) / d]])


def two_blocks(a, b):
    s = np.zeros((len(FREQS), 4, 4), dtype=complex)
    s[:, :2, :2] = a
    s[:, 2:, 2:] = b
    return s


@pytest.mark.parametrize("k,l", [(0, 1), (1, 3), (3, 1), (0, 4), (2, 3)])
def test_single_connection_matches_wave_solution(k, l):
    s = random_s(5)
    result = innerconnect(make_network(s), k, l)
    # 5 - 2*1 = 3 ports; expected from a_k = b_l, a_l = b_k
    assert result.nports == 3
    np.testing.assert_allclose(result.s, reference_connect(s, [(k, l)]), atol=1e-10)


@pytest.mark.parametrize("k,l", [(0, 2), (0, 4), (4, 1)])
def test_multiple_consecutive_ports(k, l):
    s = random_s(6, seed=1)
    result = innerconnect(make_network(s), k, l, num=2)
    # 6 - 2*2 = 2 ports; pairs are (k, l) and (k+1, l+1)
    expected = reference_connect(s, [(k, l), (k + 1, l + 1)])
    assert result.nports == 2
    np.testing.assert_allclose(result.s, expected, atol=1e-10)


def test_cascade_of_series_resistors():
    s = two_blocks(series_s(30, 50, 50), series_s(20, 50, 50))
    result = innerconnect(make_network(s), 1, 2)
    # 30 + 20 = 50 ohm series: S11 = 50/(50+100) = 1/3, S21 = 100/150 = 2/3
    expected = np.tile(np.array([[1 / 3, 2 / 3], [2 / 3, 1 / 3]]), (3, 1, 1))
    np.testing.assert_allclose(result.s, expected, atol=1e-10)


def test_impedance_mismatch_between_connected_ports():
    s = two_blocks(series_s(30, 50, 75), series_s(20, 100, 60))
    result = innerconnect(make_network(s, [50, 75, 100, 60]), 1, 2)
    # 30 + 20 = 50 ohm series between 50 and 60 ohm references, d = 160
    # S11 = (50+60-50)/160, S22 = (50+50-60)/160, S21 = 2*sqrt(50*60)/160
    t = 2 * np.sqrt(50 * 60) / 160
    expected = np.tile(np.array([[60 / 160, t], [t, 40 / 160]]), (3, 1, 1))
    np.testing.assert_allclose(result.s, expected, atol=1e-10)


def test_remaining_reference_impedances_and_frequency_are_kept():
    ntwk = make_network(random_s(5), [10, 20, 30, 20, 50])
    result = innerconnect(ntwk, 1, 3)
    # ports 1 and 3 are removed, leaving original ports 0, 2, 4
    np.testing.assert_allclose(result.z0, np.tile([10, 30, 50], (3, 1)))
    np.testing.assert_allclose(result.f, FREQS)


def test_input_network_is_not_modified():
    s = random_s(4)
    ntwk = make_network(s)
    result = innerconnect(ntwk, 0, 2)
    assert result is not ntwk
    assert ntwk.nports == 4
    np.testing.assert_allclose(ntwk.s, s)


def test_ports_given_by_name():
    s = random_s(4)
    ntwk = make_network(s)
    ntwk.port_names = ["in", "x", "out", "y"]
    result = innerconnect(ntwk, "x", "y")
    # "x" is index 1 and "y" is index 3
    np.testing.assert_allclose(result.s, reference_connect(s, [(1, 3)]), atol=1e-10)


# LOOKS WRONG: the summary says the result is an (n-2)-port network, I would expect (n-2*num), as the Returns section states, because num pairs are removed.

# NOT SETTLED: the port names of the result are unspecified; should a named network keep the names of its surviving ports?
