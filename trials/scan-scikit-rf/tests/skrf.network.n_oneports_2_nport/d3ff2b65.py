import numpy as np
import pytest

from skrf.network import Network, n_oneports_2_nport

F_GHZ = np.array([1.0, 2.0, 3.0])


def make_oneport(values, z0=50):
    s = np.asarray(values, dtype=complex).reshape(-1, 1, 1)
    return Network(f=F_GHZ, f_unit="GHz", s=s, z0=z0)


def make_entries(n_ports, z0=50):
    """One-ports for an n-port, listed row by row, each with a unique value."""
    oneports = []
    for row in range(n_ports):
        for col in range(n_ports):
            # S(row+1, col+1) at frequency index k = (row+1)/10 + j*(col+1)/10 + 0.01*k
            values = [(row + 1) / 10 + 1j * (col + 1) / 10 + 0.01 * k for k in range(3)]
            oneports.append(make_oneport(values, z0=z0))
    return oneports


def test_returns_network():
    result = n_oneports_2_nport(make_entries(2))
    assert isinstance(result, Network)


@pytest.mark.parametrize("n_ports", [1, 2, 3, 4])
def test_s_matrix_shape(n_ports):
    result = n_oneports_2_nport(make_entries(n_ports))
    # 3 frequency points, n_ports x n_ports matrix built from n_ports**2 entries
    assert result.s.shape == (3, n_ports, n_ports)
    assert result.nports == n_ports


def test_two_port_order_is_s11_s12_s21_s22():
    s11 = make_oneport([0.11, 0.12, 0.13])
    s12 = make_oneport([0.21j, 0.22j, 0.23j])
    s21 = make_oneport([-0.31, -0.32, -0.33])
    s22 = make_oneport([-0.41j, -0.42j, -0.43j])

    result = n_oneports_2_nport([s11, s12, s21, s22])

    # each matrix element is the corresponding input's values, unchanged
    np.testing.assert_allclose(result.s[:, 0, 0], [0.11, 0.12, 0.13])
    np.testing.assert_allclose(result.s[:, 0, 1], [0.21j, 0.22j, 0.23j])
    np.testing.assert_allclose(result.s[:, 1, 0], [-0.31, -0.32, -0.33])
    np.testing.assert_allclose(result.s[:, 1, 1], [-0.41j, -0.42j, -0.43j])


@pytest.mark.parametrize("n_ports", [1, 3, 4])
def test_row_major_order_for_other_port_counts(n_ports):
    result = n_oneports_2_nport(make_entries(n_ports))

    expected = np.empty((3, n_ports, n_ports), dtype=complex)
    for k in range(3):
        for row in range(n_ports):
            for col in range(n_ports):
                # (row+1)/10 + j*(col+1)/10 + 0.01*k
                expected[k, row, col] = (row + 1) / 10 + 1j * (col + 1) / 10 + 0.01 * k

    np.testing.assert_allclose(result.s, expected)


def test_frequency_is_preserved():
    entries = make_entries(2)
    result = n_oneports_2_nport(entries)
    # all inputs share one frequency axis, so the output has the same axis
    np.testing.assert_allclose(result.f, entries[0].f)


def test_common_reference_impedance_of_50_ohm():
    result = n_oneports_2_nport(make_entries(2))
    # every input is referenced to 50 ohm: 3 frequencies x 2 ports, all 50
    np.testing.assert_allclose(result.z0, np.full((3, 2), 50))


def test_name_kwarg_is_passed_to_network():
    result = n_oneports_2_nport(make_entries(2), name="assembled")
    assert result.name == "assembled"


def test_comments_kwarg_is_passed_to_network():
    result = n_oneports_2_nport(make_entries(2), comments="built from one-ports")
    assert result.comments == "built from one-ports"


def test_z0_kwarg_matching_inputs():
    result = n_oneports_2_nport(make_entries(2, z0=75), z0=75)
    # inputs and keyword both say 75 ohm: 3 frequencies x 2 ports
    np.testing.assert_allclose(result.z0, np.full((3, 2), 75))


def test_accepts_tuple_sequence():
    entries = make_entries(2)
    result = n_oneports_2_nport(tuple(entries))
    # list index = 2*row + col
    for row in range(2):
        for col in range(2):
            np.testing.assert_allclose(result.s[:, row, col], entries[2 * row + col].s[:, 0, 0])


def test_inputs_are_not_modified():
    entries = make_entries(2)
    before = [ntwk.s.copy() for ntwk in entries]
    n_oneports_2_nport(entries)

    assert len(entries) == 4
    for ntwk, original in zip(entries, before):
        assert ntwk.s.shape == (3, 1, 1)
        np.testing.assert_allclose(ntwk.s, original)


# LOOKS WRONG: "Build an N-port Network from list of N one-ports", but I would expect N**2 one-ports, since the stated order s11,s12,s21,s22 gives four entries for a 2-port.

# NOT SETTLED: the output port impedances when the one-ports have different or non-50-ohm z0 are unstated; which input's z0 (if any) should each port of the N-port take?
