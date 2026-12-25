import numpy as np
import pytest

from skrf.network import Network

FREQS = np.array([1e9, 2e9, 3e9])

# Every entry is distinct and nonzero, so a swapped or misplaced term is detected.
S2 = np.array(
    [
        [[0.11 + 0.01j, 0.12 + 0.02j], [0.21 + 0.03j, 0.22 + 0.04j]],
        [[0.31 - 0.01j, 0.32 - 0.02j], [0.41 - 0.03j, 0.42 - 0.04j]],
        [[-0.51 + 0.05j, -0.52 + 0.06j], [-0.61 + 0.07j, -0.62 + 0.08j]],
    ]
)


def make_twoport():
    return Network(s=S2.copy(), f=FREQS.copy(), f_unit="Hz", z0=50)


def expected_s(port1, port2, nports, base):
    """Zero matrix with the two-port's S-parameters placed at the chosen ports."""
    i = port1 - base
    j = port2 - base
    out = np.zeros((3, nports, nports), dtype=complex)  # added ports are all zeros
    out[:, i, i] = S2[:, 0, 0]  # S11 -> (port1, port1)
    out[:, i, j] = S2[:, 0, 1]  # S12 -> (port1, port2)
    out[:, j, i] = S2[:, 1, 0]  # S21 -> (port2, port1)
    out[:, j, j] = S2[:, 1, 1]  # S22 -> (port2, port2)
    return out


def matching_bases(s, port1, port2, nports):
    """Return which port numbering bases (0 or 1) explain the result."""
    found = set()
    for base in (0, 1):
        expected = expected_s(port1, port2, nports, base)
        if s.shape == expected.shape and np.allclose(s, expected, rtol=0, atol=1e-12):
            found.add(base)
    return found


# Port numbers from 1 to nports-1 are valid with either 0- or 1-based numbering.
CASES = [
    (1, 2, 3),
    (2, 1, 3),
    (1, 2, 4),
    (1, 3, 4),
    (3, 1, 4),
    (2, 5, 6),
    (7, 2, 8),
]


@pytest.mark.parametrize("port1, port2, nports", CASES)
def test_s_parameters_placed_and_added_ports_zero(port1, port2, nports):
    result = twoport_to_nport_call(port1, port2, nports)
    # expected: S[port_a, port_b] = S2[a, b], all other entries 0
    assert matching_bases(result.s, port1, port2, nports)


def test_port_numbering_is_consistent_across_calls():
    bases = {0, 1}
    for port1, port2, nports in CASES:
        result = twoport_to_nport_call(port1, port2, nports)
        bases &= matching_bases(result.s, port1, port2, nports)
    # exactly one numbering convention must explain every call
    assert len(bases) == 1


@pytest.mark.parametrize("port1, port2, nports", CASES)
def test_result_is_nport_network(port1, port2, nports):
    result = twoport_to_nport_call(port1, port2, nports)
    assert isinstance(result, Network)
    assert result.nports == nports  # requested number of ports
    assert result.s.shape == (3, nports, nports)  # 3 frequencies, N x N
    assert result.z0.shape == (3, nports)  # one impedance per frequency and port


def test_nonzero_entry_count():
    result = twoport_to_nport_call(1, 3, 5)
    # 3 frequencies * 4 two-port terms = 12 nonzero entries
    assert np.count_nonzero(result.s) == 12


def test_frequency_is_preserved():
    result = twoport_to_nport_call(1, 2, 4)
    # same frequency points as the input: 1, 2 and 3 GHz
    np.testing.assert_allclose(result.f, [1e9, 2e9, 3e9])


def test_swapping_port_arguments_swaps_ports():
    forward = twoport_to_nport_call(1, 3, 4)
    swapped = twoport_to_nport_call(3, 1, 4)
    base = matching_bases(forward.s, 1, 3, 4)
    assert len(base) == 1
    b = base.pop()
    order = list(range(4))
    i, j = 1 - b, 3 - b
    order[i], order[j] = order[j], order[i]
    # swapping port1 and port2 permutes the same two rows and columns
    np.testing.assert_allclose(swapped.s, forward.s[:, order][:, :, order])


def test_input_network_is_not_modified():
    ntwk = make_twoport()
    twoport_to_nport(ntwk, 1, 2, 4)
    assert ntwk.nports == 2
    np.testing.assert_allclose(ntwk.s, S2)
    np.testing.assert_allclose(ntwk.f, FREQS)


def test_kwargs_are_passed_to_resulting_network():
    result = twoport_to_nport(make_twoport(), 1, 2, 3, name="expanded", comments="three ports")
    assert result.name == "expanded"  # given to Network.__init__
    assert result.comments == "three ports"  # given to Network.__init__


def twoport_to_nport_call(port1, port2, nports):
    return twoport_to_nport(make_twoport(), port1, port2, nports)


from skrf.network import twoport_to_nport  # noqa: E402

# NOT SETTLED: port numbering base is unstated; are `port1` and `port2` 0-based or 1-based?
# NOT SETTLED: reference impedance is unstated for a non-50-ohm input; do `port1`/`port2` keep the two-port's z0, and what z0 do the added ports get?
