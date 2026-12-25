import numpy as np
import pytest

from skrf.network import Network, parallelconnect

FREQ = np.array([1e9, 2e9, 3e9])
THRU = [[0, 1], [1, 0]]
A_S = [[0.1, 0.2], [0.3, 0.4]]
B_S = [[0.5, 0.6], [0.7, 0.2]]


def make(s, z0=50, name="n"):
    s = np.asarray(s, dtype=complex)
    return Network(f=FREQ, f_unit="Hz", s=np.tile(s, (len(FREQ), 1, 1)), z0=z0, name=name)


def check(result, expected):
    expected = np.asarray(expected, dtype=complex)
    assert result.s.shape == (len(FREQ),) + expected.shape
    np.testing.assert_allclose(result.s, np.tile(expected, (len(FREQ), 1, 1)), atol=1e-10)
    np.testing.assert_allclose(result.f, FREQ)


def test_single_port_is_left_open():
    # An open has reflection +1: S = S11 + S12*S21/(1 - S22)
    # = 0.1 + 0.2*0.3/(1 - 0.4) = 0.1 + 0.1 = 0.2
    check(parallelconnect(make(A_S), [1]), [[0.2]])


def test_two_two_ports_connected():
    # D = 1 - A22*B11 = 1 - 0.4*0.5 = 0.8
    expected = [
        # S11 = 0.1 + 0.2*0.5*0.3/0.8 = 0.1375; S12 = 0.2*0.6/0.8 = 0.15
        [0.1375, 0.15],
        # S21 = 0.7*0.3/0.8 = 0.2625; S22 = 0.2 + 0.7*0.4*0.6/0.8 = 0.41
        [0.2625, 0.41],
    ]
    check(parallelconnect([make(A_S), make(B_S)], [1, 0]), expected)


def test_sequence_entries_match_int_entries():
    # Same circuit and arithmetic as test_two_two_ports_connected
    expected = [[0.1375, 0.15], [0.2625, 0.41]]
    check(parallelconnect([make(A_S), make(B_S)], [[1], [0]]), expected)


def test_three_thrus_form_ideal_tee():
    # Junction of N=3 equal-impedance lines: Sii = 2/3 - 1 = -1/3, Sij = 2/3
    expected = np.full((3, 3), 2 / 3) - np.eye(3)
    check(parallelconnect([make(THRU), make(THRU), make(THRU)], [1, 1, 1]), expected)


@pytest.mark.parametrize(
    "gamma, s11, s21",
    [
        # 50 ohm shunt: y = 50/50 = 1; S11 = -y/(2+y) = -1/3; S21 = 2/(2+y) = 2/3
        (0.0, -1 / 3, 2 / 3),
        # 100 ohm shunt: gamma = 50/150 = 1/3; y = 0.5; S11 = -0.5/2.5 = -0.2; S21 = 2/2.5 = 0.8
        (1 / 3, -0.2, 0.8),
        # open: y = 0; S11 = 0; S21 = 1
        (1.0, 0.0, 1.0),
    ],
)
def test_shunt_load_at_junction(gamma, s11, s21):
    result = parallelconnect([make(THRU), make(THRU), make([[gamma]])], [1, 1, 0])
    check(result, [[s11, s21], [s21, s11]])


def test_different_reference_impedances():
    # Direct joint of a 50 ohm port and a 75 ohm port
    # S11 = (75-50)/(75+50) = 0.2; S22 = (50-75)/125 = -0.2
    # S21 = S12 = 2*sqrt(50*75)/125
    t = 2 * np.sqrt(50 * 75) / 125
    result = parallelconnect([make(THRU, z0=50), make(THRU, z0=75)], [1, 1])
    check(result, [[0.2, t], [t, -0.2]])
    np.testing.assert_allclose(result.z0, np.tile([50, 75], (len(FREQ), 1)))


def test_innerconnect_two_ports_of_one_network():
    s = [
        [0.1, 0, 0.5, 0],
        [0, 0.2, 0, 0.5],
        [0.5, 0, 0, 0],
        [0, 0.5, 0, 0],
    ]
    # Joined ports 2 and 3 have no self or mutual terms, so
    # S = See + Sei*[[0,1],[1,0]]*Sie
    # S00 = 0.1; S11 = 0.2; S01 = S10 = 0.5*0.5 = 0.25
    check(parallelconnect(make(s), [[2, 3]]), [[0.1, 0.25], [0.25, 0.2]])


def decoupled_networks():
    a = make(np.diag([0.11, 0]), name="a")
    b = make(np.diag([0.22, 0]), name="b")
    c = make(np.diag([0, 0.31, 0.32, 0.33]), name="c")
    return [a, b, c]


def test_remaining_ports_keep_original_order():
    # Joined ports are decoupled from the rest, so each remaining reflection is unchanged:
    # order A[0], B[0], C[1], C[2], C[3]; count = 2+2+4-3 = 5
    result = parallelconnect(decoupled_networks(), [1, 1, 0])
    check(result, np.diag([0.11, 0.22, 0.31, 0.32, 0.33]))


def test_ports_given_by_name():
    a, b = make(A_S, name="a"), make(B_S, name="b")
    a.port_names = ["in", "out"]
    b.port_names = ["left", "right"]
    # "out" is A port 1, "left" is B port 0; arithmetic as in test_two_two_ports_connected
    check(parallelconnect([a, b], ["out", "left"]), [[0.1375, 0.15], [0.2625, 0.41]])


def test_names_inside_a_sequence():
    a = make(A_S)
    a.port_names = ["in", "out"]
    b = make(B_S)
    b.port_names = ["left", "right"]
    # Same arithmetic as test_two_two_ports_connected
    check(parallelconnect([a, b], [["out"], ["left"]]), [[0.1375, 0.15], [0.2625, 0.41]])


def test_result_takes_given_name():
    result = parallelconnect([make(A_S), make(B_S)], [1, 0], name="joined")
    assert result.name == "joined"


# LOOKS WRONG: example 3 says "Innerconnect the ntwkC's port 1 and 3" and draws ports 1 and 3, but the call passes [[2, 3]]; I would expect [[1, 3]].
# LOOKS WRONG: example 5 diagram labels "C[3]=[3]" and "C[3]=[4]" and omits [2] of C; I would expect [2]=C[1], [3]=C[2], [4]=C[3] from the stated port ordering.

# NOT SETTLED: with complex reference impedances the junction result depends on the wave definition; which s_def does the function assume, and what if the input networks use different ones?
