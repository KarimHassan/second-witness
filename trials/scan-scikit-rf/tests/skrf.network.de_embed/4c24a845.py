import numpy as np
import pytest

from skrf.network import Network, de_embed

F_GHZ = [1.0, 2.0, 3.0]


def make_net(s11, s12, s21, s22):
    s = np.zeros((len(F_GHZ), 2, 2), dtype=complex)
    s[:, 0, 0] = s11
    s[:, 0, 1] = s12
    s[:, 1, 0] = s21
    s[:, 1, 1] = s22
    return Network(f=F_GHZ, f_unit="ghz", s=s, z0=50)


def assert_s(net, s11, s12, s21, s22):
    expected = make_net(s11, s12, s21, s22).s
    np.testing.assert_allclose(net.s, expected, rtol=0, atol=1e-10)


def test_returns_network_with_same_ports_frequency_and_z0():
    a = make_net(0, 0.5, 0.5, 0)
    b = make_net(0, 0.25, 0.25, 0)
    c = de_embed(a, b)
    assert isinstance(c, Network)
    assert c.s.shape == (3, 2, 2)
    np.testing.assert_allclose(c.f, [1e9, 2e9, 3e9])  # GHz -> Hz
    np.testing.assert_allclose(c.z0, 50 * np.ones((3, 2)))


def test_matched_attenuator_removed():
    a = make_net(0, 0.5, 0.5, 0)
    b = make_net(0, 0.1, 0.1, 0)
    # transmissions multiply in cascade, so c = 0.1 / 0.5 = 0.2
    assert_s(de_embed(a, b), 0, 0.2, 0.2, 0)


def test_matched_line_phase_removed_per_frequency():
    a_t = np.exp(-1j * np.array([0.1, 0.2, 0.3]))
    b_t = np.exp(-1j * np.array([0.5, 0.9, 1.3]))
    c = de_embed(make_net(0, a_t, a_t, 0), make_net(0, b_t, b_t, 0))
    # phase = b - a = 0.5-0.1, 0.9-0.2, 1.3-0.3 = 0.4, 0.7, 1.0 rad
    c_t = np.exp(-1j * np.array([0.4, 0.7, 1.0]))
    assert_s(c, 0, c_t, c_t, 0)


def test_non_reciprocal_matched_networks():
    a = make_net(0, 0.5, 2.0, 0)  # s12 = 0.5, s21 = 2
    b = make_net(0, 0.1, 6.0, 0)  # s12 = 0.1, s21 = 6
    # s12 = 0.1 / 0.5 = 0.2; s21 = 6 / 2 = 3
    assert_s(de_embed(a, b), 0, 0.2, 3.0, 0)


def test_series_resistor_removed_from_series_resistor():
    # series Z: s11 = Z/(Z+100), s21 = 100/(Z+100)
    a = make_net(1 / 3, 2 / 3, 2 / 3, 1 / 3)  # Z = 50: 50/150, 100/150
    b = make_net(0.6, 0.4, 0.4, 0.6)  # Z = 150: 150/250, 100/250
    # remaining Z = 150 - 50 = 100: s11 = 100/200, s21 = 100/200
    assert_s(de_embed(a, b), 0.5, 0.5, 0.5, 0.5)


def test_first_argument_is_removed_from_input_side_of_second():
    a = make_net(1 / 3, 2 / 3, 2 / 3, 1 / 3)  # series 50 ohm
    # b = series 50 ohm followed by shunt 50 ohm
    # ABCD = [[1,50],[0,1]] @ [[1,0],[0.02,1]] = [[2,50],[0.02,1]]
    # den = A + B/50 + C*50 + D = 2+1+1+1 = 5
    # s11 = (2+1-1-1)/5 = 0.2; s22 = (-2+1-1+1)/5 = -0.2
    # s21 = 2/5 = 0.4; s12 = 2*(2*1-50*0.02)/5 = 0.4
    b = make_net(0.2, 0.4, 0.4, -0.2)
    # remainder is shunt 50 ohm, y = 1: s11 = -y/(2+y) = -1/3, s21 = 2/(2+y) = 2/3
    assert_s(de_embed(a, b), -1 / 3, 2 / 3, 2 / 3, -1 / 3)


def test_de_embedding_network_from_itself_gives_thru():
    a = make_net(0.2 + 0.1j, 0.7 - 0.2j, 0.6 - 0.3j, -0.1 + 0.2j)
    # a^-1 cascaded with a is an ideal thru
    assert_s(de_embed(a, a), 0, 1, 1, 0)


def test_thru_as_first_argument_leaves_second_unchanged():
    thru = make_net(0, 1, 1, 0)
    b = make_net(0.2 + 0.1j, 0.7 - 0.2j, 0.6 - 0.3j, -0.1 + 0.2j)
    # inverse of a thru is a thru, so c = b
    assert_s(de_embed(thru, b), 0.2 + 0.1j, 0.7 - 0.2j, 0.6 - 0.3j, -0.1 + 0.2j)


def test_matches_documented_expression():
    a = make_net(0.1j, 0.8, 0.8, 0.2)
    b = make_net(0.3, 0.5j, 0.4j, -0.2j)
    np.testing.assert_allclose(de_embed(a, b).s, (a.inv ** b).s, rtol=0, atol=1e-10)


def test_inputs_are_not_modified():
    a = make_net(1 / 3, 2 / 3, 2 / 3, 1 / 3)
    b = make_net(0.6, 0.4, 0.4, 0.6)
    a_s, b_s = a.s.copy(), b.s.copy()
    de_embed(a, b)
    np.testing.assert_array_equal(a.s, a_s)
    np.testing.assert_array_equal(b.s, b_s)


# LOOKS WRONG: Returns says "ntwkB de-embedded from ntwkA", expected "ntwkA de-embedded from ntwkB", because the summary line and `ntwkA.inv ** ntwkB` both remove ntwkA from ntwkB.
