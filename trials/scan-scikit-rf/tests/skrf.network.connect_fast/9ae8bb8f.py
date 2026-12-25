import numpy as np
import pytest

from skrf.network import Network, connect, connect_fast

F = np.array([1e9, 2e9])

A_S = np.array([
    [[0.1, 0.7], [0.6, 0.2]],
    [[0.0, 0.5j], [0.5j, 0.5]],
], dtype=complex)

B_S = np.array([
    [[0.3, 0.5], [0.4, 0.25]],
    [[0.5, 0.8], [0.8, 0.0]],
], dtype=complex)


def make(s, z0=50):
    return Network(f=F, f_unit="hz", s=np.array(s, dtype=complex), z0=z0)


def constant(matrix, z0=50):
    return make([matrix, matrix], z0=z0)


def test_cascade_two_two_ports():
    result = connect_fast(make(A_S), 1, make(B_S), 0)
    expected = np.array([
        [
            # D = 1 - 0.2*0.3 = 0.94
            # S11 = 0.1 + 0.7*0.6*0.3/D; S12 = 0.7*0.5/D
            [0.1 + 0.126 / 0.94, 0.35 / 0.94],
            # S21 = 0.4*0.6/D; S22 = 0.25 + 0.4*0.5*0.2/D
            [0.24 / 0.94, 0.25 + 0.04 / 0.94],
        ],
        [
            # D = 1 - 0.5*0.5 = 0.75
            # S11 = 0 + 0.5j*0.5j*0.5/D = -0.125/D; S12 = 0.5j*0.8/D
            [-0.125 / 0.75, 0.4j / 0.75],
            # S21 = 0.8*0.5j/D; S22 = 0 + 0.8*0.8*0.5/D
            [0.4j / 0.75, 0.32 / 0.75],
        ],
    ])
    assert result.s.shape == (2, 2, 2)
    np.testing.assert_allclose(result.s, expected, atol=1e-12)


def test_frequency_and_reference_impedance_kept():
    result = connect_fast(make(A_S), 1, make(B_S), 0)
    np.testing.assert_allclose(result.f, [1e9, 2e9])
    # both remaining ports were 50 ohm
    np.testing.assert_allclose(result.z0, [[50, 50], [50, 50]])


@pytest.mark.parametrize(
    "k, expected",
    [
        # load on port 1: 0.1 + 0.7*0.6*0.5/(1 - 0.2*0.5) = 0.1 + 0.21/0.9
        (1, 0.1 + 0.21 / 0.9),
        # load on port 0: 0.2 + 0.6*0.7*0.5/(1 - 0.1*0.5) = 0.2 + 0.21/0.95
        (0, 0.2 + 0.21 / 0.95),
    ],
)
def test_terminate_two_port(k, expected):
    two_port = constant([[0.1, 0.7], [0.6, 0.2]])
    load = constant([[0.5]])
    result = connect_fast(two_port, k, load, 0)
    assert result.s.shape == (2, 1, 1)
    np.testing.assert_allclose(result.s[:, 0, 0], [expected, expected])


def test_one_port_as_first_argument():
    two_port = constant([[0.1, 0.7], [0.6, 0.2]])
    load = constant([[0.5]])
    result = connect_fast(load, 0, two_port, 1)
    # 0.1 + 0.7*0.6*0.5/(1 - 0.2*0.5) = 0.1 + 0.21/0.9
    expected = 0.1 + 0.21 / 0.9
    assert result.s.shape == (2, 1, 1)
    np.testing.assert_allclose(result.s[:, 0, 0], [expected, expected])


def test_terminate_middle_port_of_three_port():
    three_port = constant([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.15],
    ])
    result = connect_fast(three_port, 1, constant([[0.5]]), 0)
    # S'ij = Sij + Si1*0.5*S1j/(1 - 0.5*0.5), denominator 0.75
    expected = np.array([
        # 0.1 + 0.2*0.5*0.4/0.75; 0.3 + 0.2*0.5*0.6/0.75
        [0.1 + 0.04 / 0.75, 0.3 + 0.06 / 0.75],
        # 0.7 + 0.8*0.5*0.4/0.75; 0.15 + 0.8*0.5*0.6/0.75
        [0.7 + 0.16 / 0.75, 0.15 + 0.24 / 0.75],
    ])
    np.testing.assert_allclose(result.s, np.array([expected, expected]))


def test_rank_and_surviving_ports_of_multiports():
    a = constant(np.diag([0.1, 0.2, 0.3]))
    b = constant(np.diag([0.4, 0.5, 0.6]))
    result = connect_fast(a, 1, b, 2)
    # rank = 3 + 3 - 2 = 4
    assert result.s.shape == (2, 4, 4)
    for s in result.s:
        # uncoupled ports stay uncoupled; 0.2 and 0.6 are consumed
        np.testing.assert_allclose(s - np.diag(np.diag(s)), 0, atol=1e-12)
        np.testing.assert_allclose(
            np.sort(np.diag(s).real), [0.1, 0.3, 0.4, 0.5]
        )


def test_matched_thru_leaves_network_unchanged():
    thru = constant([[0, 1], [1, 0]])
    result = connect_fast(make(A_S), 1, thru, 0)
    np.testing.assert_allclose(result.s, A_S, atol=1e-12)


def test_impedance_step_between_connected_ports():
    thru_50 = constant([[0, 1], [1, 0]], z0=50)
    thru_75 = constant([[0, 1], [1, 0]], z0=75)
    result = connect_fast(thru_50, 1, thru_75, 0)
    # a junction from 50 to 75 ohm: S11 = (75 - 50)/(75 + 50) = 0.2
    # S22 = -0.2; S21 = S12 = 2*sqrt(50*75)/(50 + 75) = sqrt(0.96)
    t = np.sqrt(0.96)
    expected = np.array([[0.2, t], [t, -0.2]])
    np.testing.assert_allclose(result.s, np.array([expected, expected]))
    np.testing.assert_allclose(result.z0, [[50, 75], [50, 75]])


def test_load_with_different_reference_impedance():
    thru = constant([[0, 1], [1, 0]], z0=50)
    load = constant([[0.2]], z0=75)
    result = connect_fast(thru, 1, load, 0)
    # ZL = 75*(1 + 0.2)/(1 - 0.2) = 112.5
    # Gamma at 50 ohm = (112.5 - 50)/(112.5 + 50) = 62.5/162.5 = 5/13
    np.testing.assert_allclose(result.s[:, 0, 0], [5 / 13, 5 / 13])
    np.testing.assert_allclose(result.z0, [[50], [50]])


def test_alias_matches_connect():
    fast = connect_fast(make(A_S), 1, make(B_S), 0)
    regular = connect(make(A_S), 1, make(B_S), 0)
    np.testing.assert_allclose(fast.s, regular.s)
    np.testing.assert_allclose(fast.z0, regular.z0)
    np.testing.assert_allclose(fast.f, regular.f)


# LOOKS WRONG: `k` and `l` are described as "starting" port indices, I would expect "port index", since there is no count parameter and rank nports_A + nports_B - 2 means exactly one connection.

# NOT SETTLED: The order of the result's ports is not given; should it be A's remaining ports then B's, or should B's port take the place of port `k` in some cases (such as a 2-port joined to a multiport)?
