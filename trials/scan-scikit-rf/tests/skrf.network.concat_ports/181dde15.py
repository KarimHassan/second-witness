import numpy as np
import pytest

from skrf.network import Network, concat_ports

FREQS = np.array([1.0, 2.0, 3.0])


def make_net(nports, tag, z0_start):
    """Network whose entries encode (tag, frequency, row, column)."""
    s = np.zeros((len(FREQS), nports, nports), dtype=complex)
    for k in range(len(FREQS)):
        for i in range(nports):
            for j in range(nports):
                # real = (100*tag + 10*i + j + 1)/1000, imag = (k + 1)/100
                s[k, i, j] = (100 * tag + 10 * i + j + 1) / 1000 + 1j * (k + 1) / 100
    # port p has reference impedance z0_start + p
    z0 = np.tile(np.arange(nports) + z0_start, (len(FREQS), 1)).astype(complex)
    return Network(f=FREQS, f_unit="GHz", s=s, z0=z0)


def block_diag_s(nets):
    """Uncoupled networks stacked front-to-back: each S on the diagonal, zero elsewhere."""
    total = sum(n.s.shape[1] for n in nets)
    out = np.zeros((len(FREQS), total, total), dtype=complex)
    start = 0
    for n in nets:
        size = n.s.shape[1]
        out[:, start:start + size, start:start + size] = n.s
        start += size
    return out


def test_first_two_two_ports_full_matrix():
    a = make_net(2, 1, 10)
    b = make_net(2, 2, 20)
    result = concat_ports([a, b], port_order="first")

    # order: 0=a0, 1=a1, 2=b0, 3=b1
    expected = np.zeros((3, 4, 4), dtype=complex)
    expected[:, 0:2, 0:2] = a.s
    expected[:, 2:4, 2:4] = b.s

    assert result.s.shape == (3, 4, 4)
    np.testing.assert_allclose(result.s, expected, atol=1e-12)
    # z0 follows the ports: a0=10, a1=11, b0=20, b1=21
    np.testing.assert_allclose(result.z0, np.tile([10, 11, 20, 21], (3, 1)))


def test_second_two_two_ports_full_matrix():
    a = make_net(2, 1, 10)
    b = make_net(2, 2, 20)
    result = concat_ports([a, b], port_order="second")

    # order: 0=a0, 1=b0, 2=a1, 3=b1
    expected = np.zeros((3, 4, 4), dtype=complex)
    for i in range(2):
        for j in range(2):
            expected[:, 2 * i, 2 * j] = a.s[:, i, j]          # a port i -> 2*i
            expected[:, 2 * i + 1, 2 * j + 1] = b.s[:, i, j]  # b port i -> 2*i+1

    assert result.s.shape == (3, 4, 4)
    np.testing.assert_allclose(result.s, expected, atol=1e-12)
    # z0 follows the ports: a0=10, b0=20, a1=11, b1=21
    np.testing.assert_allclose(result.z0, np.tile([10, 20, 11, 21], (3, 1)))


def test_default_port_order_is_second():
    a = make_net(2, 1, 10)
    b = make_net(2, 2, 20)
    result = concat_ports([a, b])

    # a0->0, a1->2, b0->1, b1->3
    np.testing.assert_allclose(result.s[:, 2, 0], a.s[:, 1, 0])
    np.testing.assert_allclose(result.s[:, 3, 1], b.s[:, 1, 0])
    np.testing.assert_allclose(result.s[:, 1, 0], 0, atol=1e-12)
    np.testing.assert_allclose(result.z0, np.tile([10, 20, 11, 21], (3, 1)))


@pytest.mark.parametrize("count", [3, 4])
def test_second_many_two_ports_left_then_right(count):
    nets = [make_net(2, t + 1, 10 * (t + 1)) for t in range(count)]
    result = concat_ports(nets, port_order="second")

    expected = np.zeros((3, 2 * count, 2 * count), dtype=complex)
    for n, net in enumerate(nets):
        ports = [n, count + n]  # left port -> n, right port -> count + n
        for i in range(2):
            for j in range(2):
                expected[:, ports[i], ports[j]] = net.s[:, i, j]

    np.testing.assert_allclose(result.s, expected, atol=1e-12)
    # left impedances 10*(n+1), then right impedances 10*(n+1) + 1
    z0 = [10 * (n + 1) for n in range(count)] + [10 * (n + 1) + 1 for n in range(count)]
    np.testing.assert_allclose(result.z0, np.tile(z0, (3, 1)))


def test_first_many_two_ports_front_to_back():
    nets = [make_net(2, t + 1, 10 * (t + 1)) for t in range(4)]
    result = concat_ports(nets, port_order="first")

    np.testing.assert_allclose(result.s, block_diag_s(nets), atol=1e-12)
    # ports stay in network order
    np.testing.assert_allclose(
        result.z0, np.tile([10, 11, 20, 21, 30, 31, 40, 41], (3, 1))
    )


def test_first_mixed_port_counts():
    a = make_net(1, 1, 10)
    b = make_net(3, 2, 20)
    result = concat_ports([a, b], port_order="first")

    # 1 + 3 = 4 ports
    assert result.s.shape == (3, 4, 4)
    np.testing.assert_allclose(result.s, block_diag_s([a, b]), atol=1e-12)
    np.testing.assert_allclose(result.z0, np.tile([10, 20, 21, 22], (3, 1)))


@pytest.mark.parametrize("port_order", ["first", "second"])
def test_returns_network_with_same_frequencies(port_order):
    a = make_net(2, 1, 10)
    b = make_net(2, 2, 20)
    result = concat_ports([a, b], port_order=port_order)

    assert isinstance(result, Network)
    np.testing.assert_allclose(result.f, a.f)


# LOOKS WRONG: the example uses air.line(100, z0=[0,1]), I would expect positive reference impedances such as [50, 50], because a 0 ohm port reference gives no usable S-parameter definition.
# NOT SETTLED: 'second' is only illustrated with 2-ports; how should ports be ordered for 1-ports, 3-ports, 4-ports or mixed port counts?
# NOT SETTLED: if the networks have different frequency axes, should the function reject them or interpolate onto a common axis?
