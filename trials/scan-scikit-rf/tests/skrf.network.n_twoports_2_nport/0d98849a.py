import numpy as np
import pytest

from skrf.network import Network, n_twoports_2_nport

FREQ_GHZ = np.array([1.0, 2.0, 3.0])


def full_s(nports, seed=0):
    """Random non-reciprocal n-port S-matrix, so transposed or swapped entries are detected."""
    rng = np.random.default_rng(seed)
    shape = (len(FREQ_GHZ), nports, nports)
    return rng.uniform(-0.5, 0.5, shape) + 1j * rng.uniform(-0.5, 0.5, shape)


def two_port(s_full, a, b, name, z0=50):
    """Two-port with VNA port 1 on DUT index a and VNA port 2 on DUT index b (0-based)."""
    s = s_full[:, [a, b], :][:, :, [a, b]]
    return Network(f=FREQ_GHZ, f_unit="GHz", s=s, z0=z0, name=name)


def test_three_port_is_fully_reconstructed():
    s = full_s(3)
    ntwks = [
        two_port(s, 0, 1, "p12"),
        two_port(s, 1, 2, "p23"),
        two_port(s, 0, 2, "p13"),
    ]
    result = n_twoports_2_nport(ntwks, nports=3)
    assert result.nports == 3
    assert result.s.shape == (3, 3, 3)  # 3 frequencies, 3x3 ports
    # every entry is covered by at least one measurement, so result equals the DUT
    np.testing.assert_allclose(result.s, s)


def test_frequency_is_preserved():
    s = full_s(2)
    result = n_twoports_2_nport([two_port(s, 0, 1, "p12")], nports=2)
    # [1, 2, 3] GHz = [1e9, 2e9, 3e9] Hz
    np.testing.assert_allclose(result.f, [1e9, 2e9, 3e9])


def test_s21_maps_to_row_one_column_zero():
    s = np.zeros((3, 2, 2), dtype=complex)
    s[:, 0, 0] = 0.1
    s[:, 0, 1] = 0.2
    s[:, 1, 0] = 0.3
    s[:, 1, 1] = 0.4
    result = n_twoports_2_nport([two_port(s, 0, 1, "p12")], nports=2)
    np.testing.assert_allclose(result.s[:, 0, 0], 0.1)  # S11 = ntwk.s[:,0,0]
    np.testing.assert_allclose(result.s[:, 0, 1], 0.2)  # S12 = ntwk.s[:,0,1]
    np.testing.assert_allclose(result.s[:, 1, 0], 0.3)  # S21 = ntwk.s[:,1,0]
    np.testing.assert_allclose(result.s[:, 1, 1], 0.4)  # S22 = ntwk.s[:,1,1]


def test_reversed_port_order_in_name():
    s = full_s(3)
    # "p31": VNA port 1 on DUT port 3 (index 2), VNA port 2 on DUT port 1 (index 0)
    result = n_twoports_2_nport([two_port(s, 2, 0, "p31")], nports=3)
    expected = np.zeros_like(s)
    for i, j in [(0, 0), (0, 2), (2, 0), (2, 2)]:
        expected[:, i, j] = s[:, i, j]
    np.testing.assert_allclose(result.s, expected)


def test_unspecified_entries_are_zero():
    s = full_s(4)
    result = n_twoports_2_nport([two_port(s, 1, 3, "p24")], nports=4)
    expected = np.zeros_like(s)  # default fill is 0
    # ports 2 and 4 are indices 2-1=1 and 4-1=3
    for i, j in [(1, 1), (1, 3), (3, 1), (3, 3)]:
        expected[:, i, j] = s[:, i, j]
    np.testing.assert_allclose(result.s, expected)


def test_missing_pair_leaves_only_its_transmission_terms_zero():
    s = full_s(3)
    ntwks = [two_port(s, 0, 1, "p12"), two_port(s, 1, 2, "p23")]
    result = n_twoports_2_nport(ntwks, nports=3)
    expected = s.copy()
    expected[:, 0, 2] = 0  # pair 1-3 never measured
    expected[:, 2, 0] = 0  # pair 1-3 never measured
    np.testing.assert_allclose(result.s, expected)


def test_list_order_does_not_matter():
    s = full_s(3)
    ntwks = [
        two_port(s, 0, 2, "p13"),
        two_port(s, 1, 2, "p23"),
        two_port(s, 0, 1, "p12"),
    ]
    result = n_twoports_2_nport(ntwks, nports=3)
    np.testing.assert_allclose(result.s, s)


def test_offby_zero():
    s = full_s(3)
    # with offby=0, digit k is matrix index k - 0 = k
    ntwks = [
        two_port(s, 0, 1, "p01"),
        two_port(s, 1, 2, "p12"),
        two_port(s, 0, 2, "p02"),
    ]
    result = n_twoports_2_nport(ntwks, nports=3, offby=0)
    np.testing.assert_allclose(result.s, s)


@pytest.mark.parametrize(
    "pair",
    [
        (3, 11),  # indices 2 and 10
        (2, 12),  # indices 1 and 11; separator must keep "12" distinct from "1"
        (11, 12),  # indices 10 and 11
    ],
)
def test_port_sep_with_more_than_ten_ports(pair):
    s = full_s(12)
    m, n = pair
    a, b = m - 1, n - 1  # offby=1
    result = n_twoports_2_nport(
        [two_port(s, a, b, f"p{m}_{n}")], nports=12, port_sep="_"
    )
    expected = np.zeros_like(s)
    for i, j in [(a, a), (a, b), (b, a), (b, b)]:
        expected[:, i, j] = s[:, i, j]
    assert result.s.shape == (3, 12, 12)
    np.testing.assert_allclose(result.s, expected)


def test_common_reference_impedance_is_kept():
    s = full_s(3)
    ntwks = [
        two_port(s, 0, 1, "p12", z0=75),
        two_port(s, 1, 2, "p23", z0=75),
        two_port(s, 0, 2, "p13", z0=75),
    ]
    result = n_twoports_2_nport(ntwks, nports=3)
    # S-parameters referenced to 75 ohm stay referenced to 75 ohm
    np.testing.assert_allclose(result.z0, 75 * np.ones((3, 3)))
    np.testing.assert_allclose(result.s, s)


def test_kwargs_are_passed_to_network():
    s = full_s(2)
    result = n_twoports_2_nport(
        [two_port(s, 0, 1, "p12")], nports=2, name="rebuilt"
    )
    assert isinstance(result, Network)
    assert result.name == "rebuilt"


# LOOKS WRONG: "maximum of 10 ports" can leave port_sep as "", I would expect at most 9 with the default offby=1, because port 10 needs two digits (10 ports only fit with offby=0).
# LOOKS WRONG: port_sep is required "to format the trace names like S{}", I would expect a complete pattern such as S{m}{port_sep}{n}, because "S{}" shows neither two indices nor the separator.

# NOT SETTLED: two-ports sharing a DUT port can report different reflection values there; should the result take the first, the last, or an average?
