import numpy as np
import pytest

from skrf.network import Network, two_port_reflect


FREQS = np.array([1e9, 2e9, 3e9])
S_A = np.array([0.5 + 0.1j, -0.2 + 0.3j, 0.0 - 0.7j])
S_B = np.array([-0.9 + 0.0j, 0.4 - 0.4j, 0.1 + 0.2j])


def make_one_port(s_values, name, z0=50, freqs=FREQS):
    s = np.array(s_values, dtype=complex).reshape(-1, 1, 1)
    return Network(f=np.array(freqs), s=s, z0=z0, f_unit="Hz", name=name)


def test_result_is_a_two_port_network():
    result = two_port_reflect(make_one_port(S_A, "alpha"), make_one_port(S_B, "bravo"))

    assert isinstance(result, Network)
    # 3 frequency points, 2 ports by 2 ports -> (3, 2, 2)
    assert result.s.shape == (3, 2, 2)


def test_port_reflections_come_from_respective_inputs():
    result = two_port_reflect(make_one_port(S_A, "alpha"), make_one_port(S_B, "bravo"))

    # S11 is the network seen from port 1: S_A
    np.testing.assert_allclose(result.s[:, 0, 0], S_A)
    # S22 is the network seen from port 2: S_B
    np.testing.assert_allclose(result.s[:, 1, 1], S_B)


def test_reflective_two_port_has_no_transmission():
    result = two_port_reflect(make_one_port(S_A, "alpha"), make_one_port(S_B, "bravo"))

    # A reflective two-port passes nothing between ports: S21 = 0 at all 3 points
    np.testing.assert_allclose(result.s[:, 1, 0], np.zeros(3), atol=1e-12)
    # and S12 = 0 at all 3 points
    np.testing.assert_allclose(result.s[:, 0, 1], np.zeros(3), atol=1e-12)


def test_swapping_inputs_swaps_ports():
    result = two_port_reflect(make_one_port(S_B, "bravo"), make_one_port(S_A, "alpha"))

    # port 1 is now S_B
    np.testing.assert_allclose(result.s[:, 0, 0], S_B)
    # port 2 is now S_A
    np.testing.assert_allclose(result.s[:, 1, 1], S_A)


@pytest.mark.parametrize("pass_none", [False, True])
def test_missing_second_network_reuses_first(pass_none):
    ntwk = make_one_port(S_A, "alpha")
    result = two_port_reflect(ntwk, None) if pass_none else two_port_reflect(ntwk)

    expected = np.zeros((3, 2, 2), dtype=complex)
    # ntwk2 is None -> ntwk1 is used, so S11 = S_A
    expected[:, 0, 0] = S_A
    # and S22 = S_A, with S12 = S21 = 0
    expected[:, 1, 1] = S_A
    np.testing.assert_allclose(result.s, expected, atol=1e-12)


def test_ideal_short_and_open():
    short = make_one_port([-1, -1, -1], "short")
    opened = make_one_port([1, 1, 1], "open")
    result = two_port_reflect(short, opened)

    # [[short, 0], [0, open]] = [[-1, 0], [0, 1]] at each of 3 points
    expected = np.tile(np.array([[-1, 0], [0, 1]], dtype=complex), (3, 1, 1))
    np.testing.assert_allclose(result.s, expected, atol=1e-12)


def test_single_frequency_point():
    a = make_one_port([0.3j], "alpha", freqs=[5e9])
    b = make_one_port([-0.6], "bravo", freqs=[5e9])
    result = two_port_reflect(a, b)

    # one point: [[0.3j, 0], [0, -0.6]]
    np.testing.assert_allclose(result.s, np.array([[[0.3j, 0], [0, -0.6]]]), atol=1e-12)


def test_frequency_is_inherited():
    result = two_port_reflect(make_one_port(S_A, "alpha"), make_one_port(S_B, "bravo"))

    # same 1, 2, 3 GHz points as ntwk1, in Hz
    np.testing.assert_allclose(result.f, [1e9, 2e9, 3e9])


def test_common_reference_impedance_is_kept():
    result = two_port_reflect(
        make_one_port(S_A, "alpha", z0=75), make_one_port(S_B, "bravo", z0=75)
    )

    # both inputs are 75 ohm -> every port at every point is 75 ohm: shape (3, 2)
    np.testing.assert_allclose(result.z0, np.full((3, 2), 75))


def test_explicit_name_is_used():
    result = two_port_reflect(
        make_one_port(S_A, "alpha"), make_one_port(S_B, "bravo"), name="custom"
    )

    # name argument given -> it is the name of the combined network
    assert result.name == "custom"


def test_default_name_is_built_from_both_input_names():
    result = two_port_reflect(make_one_port(S_A, "alpha"), make_one_port(S_B, "bravo"))

    # name=None -> constructed from "alpha" and "bravo"; exact format is not stated
    assert "alpha" in result.name
    assert "bravo" in result.name


def test_inputs_are_not_modified():
    a = make_one_port(S_A, "alpha")
    b = make_one_port(S_B, "bravo")
    two_port_reflect(a, b, name="custom")

    # the result is a copy, so ntwk1 keeps its (3, 1, 1) data and its name
    np.testing.assert_allclose(a.s, S_A.reshape(3, 1, 1))
    assert a.name == "alpha"
    # ntwk2 is only read
    np.testing.assert_allclose(b.s, S_B.reshape(3, 1, 1))
    assert b.name == "bravo"


# LOOKS WRONG: the Note says the name is inherited from `ntwk1`, but the `name` parameter says a None name is constructed from both input names (and a given name is used); the Note should exclude name from the inherited properties.

# NOT SETTLED: when the inputs have different z0, does port 2 take `ntwk2`'s z0 (it is the network seen from port 2) or `ntwk1`'s (the result is copied from `ntwk1`)?
