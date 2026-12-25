import itertools

import numpy as np
import pytest

from skrf.network import Network, evenodd2delta

FREQ = [1.0, 2.0, 3.0]
NF = len(FREQ)


def _network(s, z0=50):
    s = np.array(s, dtype=complex)
    if s.ndim == 2:
        s = np.tile(s, (NF, 1, 1))
    return Network(f=FREQ, f_unit="GHz", s=s, z0=z0)


def _even_odd_s(se, so):
    # input port order [1e, 1o, 2e, 2o]: even uses 0, 2; odd uses 1, 3
    s = np.zeros((4, 4), dtype=complex)
    s[np.ix_([0, 2], [0, 2])] = se
    s[np.ix_([1, 3], [1, 3])] = so
    return s


def _single_ended(se, so):
    # Listed here as [a1, b1, a2, b2] (conductors a, b; ends 1, 2).
    # a = (e + o)/sqrt(2), b = (e - o)/sqrt(2), so for each pair of ends:
    # same conductor = (Se + So)/2, other conductor = (Se - So)/2
    se = np.array(se, dtype=complex)
    so = np.array(so, dtype=complex)
    same = (se + so) / 2
    other = (se - so) / 2
    return np.kron(same, np.eye(2)) + np.kron(other, np.array([[0, 1], [1, 0]]))


def _assert_equal_up_to_port_order(actual, expected):
    # The output port order is not documented, so accept any relabelling,
    # but the same one must hold at every frequency.
    expected = np.broadcast_to(expected, actual.shape)
    matches = any(
        np.allclose(actual[:, p, :][:, :, p], expected, rtol=0, atol=1e-8)
        for p in map(list, itertools.permutations(range(4)))
    )
    assert matches, f"got\n{actual[0]}\nexpected (up to port order)\n{expected[0]}"


def test_returns_four_port_network_on_same_frequencies():
    n = _network(np.zeros((4, 4)))
    out = evenodd2delta(n)
    assert isinstance(out, Network)
    assert out.s.shape == (NF, 4, 4)
    np.testing.assert_allclose(out.f, n.f)


@pytest.mark.parametrize("z0", [50, 75])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("doublehalf", [True, False])
def test_output_port_impedance_is_z0(z0, renormalize, doublehalf):
    out = evenodd2delta(
        _network(np.zeros((4, 4))), z0=z0,
        renormalize=renormalize, doublehalf=doublehalf,
    )
    np.testing.assert_allclose(out.z0, np.full((NF, 4), z0))


def test_identical_modes_give_two_uncoupled_lines():
    t = 0.6 - 0.3j
    x = [[0.1, t], [t, 0.1]]
    out = evenodd2delta(_network(_even_odd_s(x, x)), doublehalf=False)
    # same = (x + x)/2 = x; other = (x - x)/2 = 0
    _assert_equal_up_to_port_order(out.s, _single_ended(x, x))


def test_different_modes_without_renormalization():
    se = [[0.2, 0.7j], [0.7j, 0.3]]
    so = [[-0.1, 0.5], [0.5, 0.1j]]
    out = evenodd2delta(
        _network(_even_odd_s(se, so)), renormalize=False, doublehalf=False
    )
    # e.g. S_a1a1 = (0.2 + (-0.1))/2 = 0.05
    #      S_a1b1 = (0.2 - (-0.1))/2 = 0.15
    #      S_a2a1 = (0.7j + 0.5)/2 = 0.25 + 0.35j
    #      S_b2a1 = (0.7j - 0.5)/2 = -0.25 + 0.35j
    _assert_equal_up_to_port_order(out.s, _single_ended(se, so))


def test_frequency_dependent_data_is_converted_per_frequency():
    s = []
    expected = []
    for k in (1, 2, 3):
        se = [[0.1 * k, 0.2j], [0.2j, 0.1 * k]]
        so = [[-0.05 * k, 0.4], [0.4, -0.05 * k]]
        s.append(_even_odd_s(se, so))
        # same = (Se + So)/2, other = (Se - So)/2 at each frequency
        expected.append(_single_ended(se, so))
    out = evenodd2delta(_network(s), renormalize=False, doublehalf=False)
    _assert_equal_up_to_port_order(out.s, np.array(expected))


def test_renormalize_false_ignores_input_impedances():
    se = [[0.2, 0.5], [0.5, 0.2]]
    so = [[0.4, 0.1], [0.1, 0.4]]
    n = _network(_even_odd_s(se, so), z0=[80, 30, 80, 30])
    out = evenodd2delta(n, renormalize=False, doublehalf=False)
    # same = [[0.3, 0.3], [0.3, 0.3]]; other = [[-0.1, 0.2], [0.2, -0.1]]
    _assert_equal_up_to_port_order(out.s, _single_ended(se, so))


def test_renormalizes_mode_impedances_to_z0():
    n = _network(np.zeros((4, 4)), z0=[100, 25, 100, 25])
    out = evenodd2delta(n, z0=50, doublehalf=False)
    # Ge = (100 - 50)/(100 + 50) = 1/3; Go = (25 - 50)/(25 + 50) = -1/3
    # same = (1/3 - 1/3)/2 = 0; other = (1/3 + 1/3)/2 = 1/3
    se = np.eye(2) / 3
    so = -np.eye(2) / 3
    _assert_equal_up_to_port_order(out.s, _single_ended(se, so))


def test_renormalizes_to_non_default_z0():
    n = _network(np.zeros((4, 4)), z0=[150, 50, 150, 50])
    out = evenodd2delta(n, z0=75, doublehalf=False)
    # Ge = (150 - 75)/(150 + 75) = 1/3; Go = (50 - 75)/(50 + 75) = -0.2
    # same = (1/3 - 0.2)/2 = 1/15; other = (1/3 + 0.2)/2 = 4/15
    se = np.eye(2) / 3
    so = -0.2 * np.eye(2)
    _assert_equal_up_to_port_order(out.s, _single_ended(se, so))


def test_doublehalf_doubles_even_and_halves_odd():
    n = _network(np.zeros((4, 4)), z0=[50, 50, 50, 50])
    out = evenodd2delta(n, z0=50, doublehalf=True)
    # even: 2*50 = 100 -> Ge = 50/150 = 1/3
    # odd:  50/2 = 25  -> Go = -25/75 = -1/3
    # same = 0; other = 1/3
    se = np.eye(2) / 3
    so = -np.eye(2) / 3
    _assert_equal_up_to_port_order(out.s, _single_ended(se, so))


def test_doublehalf_waveport_impedances_matched_to_z0():
    n = _network(np.zeros((4, 4)), z0=[25, 100, 25, 100])
    out = evenodd2delta(n, z0=50, doublehalf=True)
    # even: 2*25 = 50, odd: 100/2 = 50 -> no reflection, no coupling
    _assert_equal_up_to_port_order(out.s, np.zeros((4, 4)))


def test_renormalization_of_transmitting_network():
    se = np.array([[0.1, 0.8], [0.8, 0.1]], dtype=complex)
    so = np.array([[0.2j, 0.6], [0.6, 0.2j]], dtype=complex)
    ze, zo = 80.0, 30.0
    n = _network(_even_odd_s(se, so), z0=[ze, zo, ze, zo])
    out = evenodd2delta(n, z0=50, doublehalf=False)

    def renorm(s, z_old):
        # Z = z_old (I + S)(I - S)^-1; S' = (Z - 50 I)(Z + 50 I)^-1
        i = np.eye(2)
        z = z_old * (i + s) @ np.linalg.inv(i - s)
        return (z - 50 * i) @ np.linalg.inv(z + 50 * i)

    expected = _single_ended(renorm(se, ze), renorm(so, zo))
    _assert_equal_up_to_port_order(out.s, expected)


# NOT SETTLED: the order of the output's single-ended ports is not stated (the tests accept any order), so which index is which conductor at which end?
# NOT SETTLED: when z0 is a list of unequal values, do its entries refer to the even/odd ports used for renormalizing, the output single-ended ports, or both in the same index order?
