import numpy as np
import pytest

from skrf.network import Network, subnetwork


def make_network(nports=4, name="device"):
    nf = 3
    f = np.array([1.0, 2.0, 3.0])
    s = np.zeros((nf, nports, nports), dtype=complex)
    for k in range(nf):
        for i in range(nports):
            for j in range(nports):
                # s[k, i, j] = (100k + 10i + j)/1000 - 1j*(j + 1)/100
                s[k, i, j] = (100 * k + 10 * i + j) / 1000 - 1j * (j + 1) / 100
    # z0 of port i at every frequency = 50 + 10*i ohm
    z0 = np.tile(50.0 + 10.0 * np.arange(nports), (nf, 1))
    return Network(f=f, s=s, z0=z0, f_unit="GHz", name=name)


@pytest.mark.parametrize(
    "ports",
    [[0, 1], [1, 2], [0, 2], [1, 3], [0, 1, 3], [0, 1, 2, 3], [2]],
)
def test_s_parameters_are_those_of_selected_ports(ports):
    ntwk = make_network()
    sub = subnetwork(ntwk, ports)
    n = len(ports)
    assert sub.s.shape == (3, n, n)  # 3 frequencies, n kept ports
    for a, i in enumerate(ports):
        for b, j in enumerate(ports):
            # matched unselected ports: sub S[a, b] = original S[i, j]
            np.testing.assert_allclose(sub.s[:, a, b], ntwk.s[:, i, j])


def test_explicit_two_port_values():
    sub = subnetwork(make_network(), [0, 2])
    # first frequency, k=0: (10i + j)/1000 - 1j*(j+1)/100 for i, j in {0, 2}
    expected = np.array(
        [
            [0.000 - 0.01j, 0.002 - 0.03j],
            [0.020 - 0.01j, 0.022 - 0.03j],
        ]
    )
    np.testing.assert_allclose(sub.s[0], expected)


def test_reference_impedance_follows_selected_ports():
    sub = subnetwork(make_network(), [1, 3])
    # port 1: 50 + 10 = 60; port 3: 50 + 30 = 80
    expected = np.tile([60.0, 80.0], (3, 1))
    np.testing.assert_allclose(sub.z0, expected)


def test_frequency_is_preserved():
    sub = subnetwork(make_network(), [0, 1])
    # 1, 2, 3 GHz = 1e9, 2e9, 3e9 Hz
    np.testing.assert_allclose(sub.f, [1e9, 2e9, 3e9])


def test_matched_resistive_splitter():
    # ideal matched resistive 3-port splitter: Sii = 0, Sij = 0.5
    s3 = 0.5 * (np.ones((3, 3)) - np.eye(3))
    ntwk = Network(
        f=np.array([1.0]), s=s3[None, :, :], z0=50, f_unit="GHz", name="tee"
    )
    sub = subnetwork(ntwk, [0, 2])
    # third port matched, so no reflection from it: delete row and column 1
    np.testing.assert_allclose(sub.s[0], [[0.0, 0.5], [0.5, 0.0]])


def test_returns_network_and_leaves_input_unchanged():
    ntwk = make_network()
    s_before = ntwk.s.copy()
    z0_before = ntwk.z0.copy()
    sub = subnetwork(ntwk, [0, 2])
    assert isinstance(sub, Network)
    assert sub is not ntwk
    assert ntwk.name == "device"
    np.testing.assert_allclose(ntwk.s, s_before)
    np.testing.assert_allclose(ntwk.z0, z0_before)


def test_default_name_uses_one_based_indices():
    sub = subnetwork(make_network(), [0, 2])
    # 0+1 = 1, 2+1 = 3 -> 'device13'
    assert sub.name == "device13"


@pytest.mark.parametrize(
    "offby, expected",
    [
        (0, "device02"),  # 0+0, 2+0
        (1, "device13"),  # 0+1, 2+1
        (2, "device24"),  # 0+2, 2+2
    ],
)
def test_offby_sets_starting_index_in_name(offby, expected):
    sub = subnetwork(make_network(), [0, 2], offby=offby)
    assert sub.name == expected


def test_offby_does_not_change_selected_ports():
    ntwk = make_network()
    sub = subnetwork(ntwk, [0, 2], offby=0)
    # ports are still Python indices 0 and 2
    np.testing.assert_allclose(sub.s, ntwk.s[:, [0, 2]][:, :, [0, 2]])


def test_ports_given_by_name():
    ntwk = make_network()
    ntwk.port_names = ["in", "thru", "coupled", "isolated"]
    sub = subnetwork(ntwk, ["in", "coupled"])
    # 'in' is index 0, 'coupled' is index 2
    np.testing.assert_allclose(sub.s, ntwk.s[:, [0, 2]][:, :, [0, 2]])
    # z0: 50 + 0 = 50, 50 + 20 = 70
    np.testing.assert_allclose(sub.z0, np.tile([50.0, 70.0], (3, 1)))
    # name indices: 0+1 = 1, 2+1 = 3
    assert sub.name == "device13"


# NOT SETTLED: ports listed out of ascending order, such as [2, 0], could be reordered as listed or kept in original order; does the list order define the new port order and name?
# NOT SETTLED: port numbers of two or more digits could be concatenated directly or separated in the name; what name should ports such as [0, 10] produce?
