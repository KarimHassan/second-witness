import numpy as np
import pytest

from skrf.network import Network, cascade_list

F = [1.0, 2.0, 3.0]
Z0 = 50.0


def make(s, name="n"):
    """Build a Network on the grid F from one matrix or a stack of matrices."""
    s = np.asarray(s, dtype=complex)
    if s.ndim == 2:
        s = np.tile(s, (len(F), 1, 1))
    return Network(s=s, f=F, f_unit="GHz", z0=Z0, name=name)


def series(z):
    # Series impedance z in a Z0 system:
    # S11 = S22 = z / (z + 2*Z0), S21 = S12 = 2*Z0 / (z + 2*Z0)
    r = z / (z + 2 * Z0)
    t = 2 * Z0 / (z + 2 * Z0)
    return make([[r, t], [t, r]])


def assert_s(net, expected):
    expected = np.asarray(expected, dtype=complex)
    if expected.ndim == 2:
        expected = np.tile(expected, (len(F), 1, 1))
    assert net.s.shape == expected.shape
    np.testing.assert_allclose(net.s, expected, rtol=0, atol=1e-10)


A = [[0.1, 0.2], [0.6, 0.5]]
B = [[0.4, 0.3], [0.7, 0.2]]


def test_two_nonreciprocal_two_ports():
    # D = 1 - A22*B11 = 1 - 0.5*0.4 = 0.8
    expected = [
        # S11 = 0.1 + 0.2*0.4*0.6/0.8 = 0.16
        # S12 = 0.2*0.3/0.8 = 0.075
        [0.16, 0.075],
        # S21 = 0.7*0.6/0.8 = 0.525
        # S22 = 0.2 + 0.7*0.5*0.3/0.8 = 0.33125
        [0.525, 0.33125],
    ]
    assert_s(cascade_list([make(A), make(B)]), expected)


def test_list_order_is_respected():
    # B then A: D = 1 - B22*A11 = 1 - 0.2*0.1 = 0.98
    expected = [
        # S11 = 0.4 + 0.3*0.1*0.7/0.98
        # S12 = 0.3*0.2/0.98
        [0.4 + 0.021 / 0.98, 0.06 / 0.98],
        # S21 = 0.6*0.7/0.98
        # S22 = 0.5 + 0.6*0.2*0.2/0.98
        [0.42 / 0.98, 0.5 + 0.024 / 0.98],
    ]
    assert_s(cascade_list([make(B), make(A)]), expected)


def test_three_series_resistors_add():
    # 10 + 20 + 70 = 100 ohm
    # S11 = 100/(100+100) = 0.5, S21 = 100/(100+100) = 0.5
    out = cascade_list([series(10.0), series(20.0), series(70.0)])
    assert_s(out, [[0.5, 0.5], [0.5, 0.5]])


def test_series_then_shunt_resistor():
    # shunt 50 ohm: Zp = 50
    # S11 = -Z0/(2*Zp+Z0) = -1/3, S21 = 2*Zp/(2*Zp+Z0) = 2/3
    shunt = make([[-1 / 3, 2 / 3], [2 / 3, -1 / 3]])
    # ABCD = [[1,50],[0,1]] @ [[1,0],[0.02,1]] = [[2,50],[0.02,1]]
    # den = A + B/Z0 + C*Z0 + D = 2+1+1+1 = 5
    # S11 = (2+1-1-1)/5 = 0.2
    # S12 = 2*(AD-BC)/5 = 2*(2-1)/5 = 0.4
    # S21 = 2/5 = 0.4
    # S22 = (-2+1-1+1)/5 = -0.2
    out = cascade_list([series(50.0), shunt])
    assert_s(out, [[0.2, 0.4], [0.4, -0.2]])


def test_matched_lines_add_phase_at_each_frequency():
    def line(phases):
        s = np.zeros((len(F), 2, 2), dtype=complex)
        s[:, 0, 1] = s[:, 1, 0] = np.exp(-1j * np.asarray(phases))
        return make(s)

    out = cascade_list(
        [line([0.1, 0.2, 0.3]), line([0.4, 0.5, 0.6]), line([0.7, 0.8, 0.9])]
    )
    # total phase: 0.1+0.4+0.7 = 1.2, 0.2+0.5+0.8 = 1.5, 0.3+0.6+0.9 = 1.8
    t = np.exp(-1j * np.array([1.2, 1.5, 1.8]))
    expected = np.zeros((len(F), 2, 2), dtype=complex)
    expected[:, 0, 1] = expected[:, 1, 0] = t
    assert_s(out, expected)


def test_frequency_and_impedance_are_kept():
    out = cascade_list([make(A), make(B)])
    # 1, 2, 3 GHz = 1e9, 2e9, 3e9 Hz
    np.testing.assert_allclose(out.f, [1e9, 2e9, 3e9])
    # every port of every input is 50 ohm
    np.testing.assert_allclose(out.z0, np.full((3, 2), 50.0))


def test_tuple_is_accepted():
    # 25 + 75 = 100 ohm: S11 = S21 = 100/200 = 0.5
    out = cascade_list((series(25.0), series(75.0)))
    assert_s(out, [[0.5, 0.5], [0.5, 0.5]])


@pytest.mark.parametrize("nports", [2, 4])
def test_single_network_is_unchanged(nports):
    # a cascade of one network is that network
    s = (np.arange(nports**2).reshape(nports, nports) + 1) * (0.01 + 0.005j)
    assert_s(cascade_list([make(s)]), s)


def test_inputs_are_not_modified():
    a, b = make(A), make(B)
    networks = [a, b]
    cascade_list(networks)
    assert len(networks) == 2
    assert networks[0] is a and networks[1] is b
    assert_s(a, A)
    assert_s(b, B)


# LOOKS WRONG: the return is documented as a "2-port Network", I would expect a 2N-port Network, because the inputs are 2N-port networks and cascading them keeps N ports on each side.

# NOT SETTLED: port numbering of 2N-port networks is not stated; which port indices of one network connect to which port indices of the next?
