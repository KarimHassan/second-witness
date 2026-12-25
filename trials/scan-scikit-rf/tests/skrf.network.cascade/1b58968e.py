import numpy as np
import pytest

from skrf.network import Network, cascade


def make_net(s, z0=50, f=(1e9,)):
    f = np.asarray(f, dtype=float)
    s = np.asarray(s, dtype=complex)
    if s.ndim == 2:
        s = np.repeat(s[None, :, :], len(f), axis=0)
    return Network(s=s, f=f, z0=z0, f_unit="Hz")


def random_s(seed, nfreq, nports):
    rng = np.random.default_rng(seed)
    shape = (nfreq, nports, nports)
    # Entries are kept small so that (I - A22 B11) is well conditioned
    return (rng.uniform(-1, 1, shape) + 1j * rng.uniform(-1, 1, shape)) / (2 * nports)


def expected_cascade(sa, sb):
    # Solve the wave equations with A ports N..2N-1 joined to B ports 0..N-1
    n = sa.shape[-1] // 2
    a11, a12, a21, a22 = sa[:, :n, :n], sa[:, :n, n:], sa[:, n:, :n], sa[:, n:, n:]
    b11, b12, b21, b22 = sb[:, :n, :n], sb[:, :n, n:], sb[:, n:, :n], sb[:, n:, n:]
    eye = np.eye(n)
    x = np.linalg.inv(eye - b11 @ a22)
    y = np.linalg.inv(eye - a22 @ b11)
    # S11 = A11 + A12 (I - B11 A22)^-1 B11 A21
    s11 = a11 + a12 @ x @ b11 @ a21
    # S12 = A12 (I - B11 A22)^-1 B12
    s12 = a12 @ x @ b12
    # S21 = B21 (I - A22 B11)^-1 A21
    s21 = b21 @ y @ a21
    # S22 = B22 + B21 (I - A22 B11)^-1 A22 B12
    s22 = b22 + b21 @ y @ a22 @ b12
    return np.block([[s11, s12], [s21, s22]])


def test_two_port_hand_computed():
    a = make_net([[0.1, 0.2], [0.3, 0.4]])
    b = make_net([[0.5, 0.6], [0.7, 0.8]])
    c = cascade(a, b)
    # D = 1 - 0.4*0.5 = 0.8
    # S11 = 0.1 + 0.2*0.5*0.3/0.8 = 0.1375
    # S12 = 0.2*0.6/0.8 = 0.15
    # S21 = 0.7*0.3/0.8 = 0.2625
    # S22 = 0.8 + 0.7*0.4*0.6/0.8 = 1.01
    np.testing.assert_allclose(c.s[0], [[0.1375, 0.15], [0.2625, 1.01]], atol=1e-12)


def test_series_resistors_add():
    # Series 50 ohm in a 50 ohm system: S11 = 50/150 = 1/3, S21 = 100/150 = 2/3
    r = make_net([[1 / 3, 2 / 3], [2 / 3, 1 / 3]])
    c = cascade(r, r)
    # Series 100 ohm: S11 = 100/200 = 0.5, S21 = 100/200 = 0.5
    np.testing.assert_allclose(c.s[0], [[0.5, 0.5], [0.5, 0.5]], atol=1e-12)


def test_matched_lines_add_phase_at_each_frequency():
    f = [1e9, 2e9]
    ta = np.exp(-1j * np.array([0.3, 0.6]))
    tb = np.exp(-1j * np.array([0.5, 1.0]))
    sa = np.zeros((2, 2, 2), dtype=complex)
    sb = np.zeros((2, 2, 2), dtype=complex)
    sa[:, 0, 1] = sa[:, 1, 0] = ta
    sb[:, 0, 1] = sb[:, 1, 0] = tb
    c = cascade(make_net(sa, f=f), make_net(sb, f=f))
    expected = np.zeros((2, 2, 2), dtype=complex)
    # phases add: 0.3+0.5 = 0.8 rad and 0.6+1.0 = 1.6 rad
    expected[:, 0, 1] = expected[:, 1, 0] = np.exp(-1j * np.array([0.8, 1.6]))
    np.testing.assert_allclose(c.s, expected, atol=1e-12)
    np.testing.assert_allclose(c.f, f)


def test_four_port_port_mapping():
    sa = np.zeros((4, 4))
    sa[3, 0], sa[2, 1] = 0.5, 0.25  # A crosses over going forward
    sa[0, 3], sa[1, 2] = 0.2, 0.1
    sb = np.zeros((4, 4))
    sb[2, 0], sb[3, 1] = 0.8, 0.6  # B goes straight through
    sb[0, 2], sb[1, 3] = 0.7, 0.9
    c = cascade(make_net(sa), make_net(sb))
    expected = np.zeros((4, 4))
    expected[3, 0] = 0.30  # 0 -> A3 = B1 -> B3: 0.5*0.6
    expected[2, 1] = 0.20  # 1 -> A2 = B0 -> B2: 0.25*0.8
    expected[1, 2] = 0.07  # 2 -> B0 = A2 -> A1: 0.7*0.1
    expected[0, 3] = 0.18  # 3 -> B1 = A3 -> A0: 0.9*0.2
    np.testing.assert_allclose(c.s[0], expected, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_general_2n_port_with_reflections(n):
    f = [1e9, 2e9, 3e9]
    sa = random_s(10 + n, len(f), 2 * n)
    sb = random_s(20 + n, len(f), 2 * n)
    c = cascade(make_net(sa, f=f), make_net(sb, f=f))
    assert c.nports == 2 * n
    # expected values follow from the wave equations in expected_cascade
    np.testing.assert_allclose(c.s, expected_cascade(sa, sb), atol=1e-10)
    np.testing.assert_allclose(c.f, f)


def test_ideal_thru_is_identity():
    n = 2
    thru = np.block([[np.zeros((n, n)), np.eye(n)], [np.eye(n), np.zeros((n, n))]])
    s = random_s(3, 1, 2 * n)
    net = make_net(s)
    t = make_net(thru)
    # joining a matched, straight-through network changes nothing
    np.testing.assert_allclose(cascade(net, t).s, s, atol=1e-12)
    np.testing.assert_allclose(cascade(t, net).s, s, atol=1e-12)


def test_impedance_step_at_joint():
    thru = [[0, 1], [1, 0]]
    c = cascade(make_net(thru, z0=50), make_net(thru, z0=75))
    # Direct joint between a 50 ohm port and a 75 ohm port
    # S11 = (75-50)/(75+50) = 0.2, S22 = -0.2
    # S21 = S12 = 2*sqrt(50*75)/125
    t = 2 * np.sqrt(50 * 75) / 125
    np.testing.assert_allclose(c.s[0], [[0.2, t], [t, -0.2]], atol=1e-12)
    # external ports keep their reference impedances
    np.testing.assert_allclose(c.z0[0], [50, 75])


# LOOKS WRONG: "to ports 0 through N of `ntwkB`" is stated, I would expect "ports 0 through N-1", because A ports N..2N-1 are N ports, 0..N is N+1 ports, and the diagram joins A's N..2N-1 to B's 0..N-1.
# LOOKS WRONG: "Cascade two 2, 2N-ports Networks" is stated, I would expect "Cascade two 2N-port Networks", because the stray "2," suggests the inputs might be restricted to 2-ports, contradicting the general 2N-port diagram.
