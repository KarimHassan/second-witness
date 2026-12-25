import numpy as np
import pytest

from skrf.network import Network, overlap_multi


def _s_values(f, offset, slope, nports):
    # Real, positive and linear in f, so that linear or cubic interpolation,
    # in rectangular or polar form, gives the same value.
    f = np.asarray(f, dtype=float)
    base = offset + slope * f
    s = np.zeros((len(f), nports, nports), dtype=complex)
    for i in range(nports):
        for j in range(nports):
            s[:, i, j] = base + 0.01 * (i * nports + j)
    return s


def _net(f, offset=0.1, slope=0.01, nports=1, name="net"):
    f = np.asarray(f, dtype=float)
    return Network(f=f, s=_s_values(f, offset, slope, nports), z0=50,
                   f_unit="Hz", name=name)


def test_returns_one_network_per_input():
    nets = [_net([1, 2, 3, 4]), _net([2, 3, 4, 5]), _net([0, 1, 2, 3])]
    result = overlap_multi(nets)
    # 3 inputs -> 3 outputs
    assert len(result) == 3
    assert all(isinstance(n, Network) for n in result)


def test_identical_frequencies_leave_data_unchanged():
    f = [1, 2, 3, 4]
    a = _net(f, offset=0.1, slope=0.01)
    b = _net(f, offset=0.3, slope=0.02)
    ra, rb = overlap_multi([a, b])
    # overlap of [1, 4] with [1, 4] is the whole grid
    np.testing.assert_allclose(ra.f, [1, 2, 3, 4])
    np.testing.assert_allclose(rb.f, [1, 2, 3, 4])
    # no cropping and no change of points -> same s
    np.testing.assert_allclose(ra.s, a.s)
    np.testing.assert_allclose(rb.s, b.s)


def test_partial_overlap_on_shared_grid_is_cropped():
    a = _net([1, 2, 3, 4, 5], offset=0.1, slope=0.01)
    b = _net([3, 4, 5, 6, 7], offset=0.3, slope=0.02)
    ra, rb = overlap_multi([a, b])
    # [1, 5] intersect [3, 7] = [3, 5]
    np.testing.assert_allclose(ra.f, [3, 4, 5])
    np.testing.assert_allclose(rb.f, [3, 4, 5])
    # 0.1 + 0.01*[3, 4, 5] = [0.13, 0.14, 0.15]
    np.testing.assert_allclose(ra.s[:, 0, 0], [0.13, 0.14, 0.15])
    # 0.3 + 0.02*[3, 4, 5] = [0.36, 0.38, 0.40]
    np.testing.assert_allclose(rb.s[:, 0, 0], [0.36, 0.38, 0.40])


def test_later_network_is_interpolated_onto_first_grid():
    a = _net([1, 2, 3, 4, 5, 6], offset=0.1, slope=0.01)
    b = _net([1.5, 2.5, 3.5, 4.5, 5.5], offset=0.3, slope=0.02)
    ra, rb = overlap_multi([a, b])
    # points of the first network inside [1.5, 5.5]: 2, 3, 4, 5
    np.testing.assert_allclose(ra.f, [2, 3, 4, 5])
    np.testing.assert_allclose(rb.f, [2, 3, 4, 5])
    # first network is not interpolated: 0.1 + 0.01*f
    np.testing.assert_allclose(ra.s[:, 0, 0], [0.12, 0.13, 0.14, 0.15])
    # second network: 0.3 + 0.02*f
    np.testing.assert_allclose(rb.s[:, 0, 0], [0.34, 0.36, 0.38, 0.40])


def test_overlap_is_mutual_when_last_network_is_narrowest():
    a = _net(np.arange(1, 11), offset=0.1, slope=0.01)
    b = _net(np.arange(2, 10), offset=0.3, slope=0.02)
    c = _net([3.5, 4.5, 5.5, 6.5], offset=0.2, slope=0.03)
    result = overlap_multi([a, b, c])
    # [1, 10] ∩ [2, 9] ∩ [3.5, 6.5] = [3.5, 6.5]; first grid there: 4, 5, 6
    for net in result:
        np.testing.assert_allclose(net.f, [4, 5, 6])
    # 0.1 + 0.01*[4, 5, 6]
    np.testing.assert_allclose(result[0].s[:, 0, 0], [0.14, 0.15, 0.16])
    # 0.3 + 0.02*[4, 5, 6]
    np.testing.assert_allclose(result[1].s[:, 0, 0], [0.38, 0.40, 0.42])
    # 0.2 + 0.03*[4, 5, 6]
    np.testing.assert_allclose(result[2].s[:, 0, 0], [0.32, 0.35, 0.38])


def test_overlap_is_mutual_when_middle_network_is_narrowest():
    a = _net(np.arange(1, 11))
    b = _net([4, 5, 6])
    c = _net(np.arange(2, 10))
    result = overlap_multi([a, b, c])
    # [1, 10] ∩ [4, 6] ∩ [2, 9] = [4, 6]
    assert len(result) == 3
    for net in result:
        np.testing.assert_allclose(net.f, [4, 5, 6])


def test_first_network_narrower_than_others():
    a = _net([4, 5, 6], offset=0.1, slope=0.01)
    b = _net([1, 3, 5, 7, 9], offset=0.3, slope=0.02)
    ra, rb = overlap_multi([a, b])
    # [4, 6] lies inside [1, 9] -> the first grid is kept
    np.testing.assert_allclose(ra.f, [4, 5, 6])
    np.testing.assert_allclose(rb.f, [4, 5, 6])
    # 0.3 + 0.02*[4, 5, 6]
    np.testing.assert_allclose(rb.s[:, 0, 0], [0.38, 0.40, 0.42])


def test_two_port_elements_are_interpolated_individually():
    a = _net([2, 3, 4], offset=0.1, slope=0.01, nports=2)
    b = _net([1, 5], offset=0.3, slope=0.02, nports=2)
    ra, rb = overlap_multi([a, b])
    np.testing.assert_allclose(rb.f, [2, 3, 4])
    assert ra.s.shape == (3, 2, 2)
    assert rb.s.shape == (3, 2, 2)
    # element (i, j) = 0.3 + 0.02*f + 0.01*(2*i + j)
    expected = np.array([
        [[0.34, 0.35], [0.36, 0.37]],  # f = 2
        [[0.36, 0.37], [0.38, 0.39]],  # f = 3
        [[0.38, 0.39], [0.40, 0.41]],  # f = 4
    ])
    np.testing.assert_allclose(rb.s, expected)


def test_output_order_matches_input_order():
    a = _net([1, 2, 3], offset=0.1, slope=0.0)
    b = _net([1, 2, 3], offset=0.5, slope=0.0)
    c = _net([1, 2, 3], offset=0.8, slope=0.0)
    result = overlap_multi([a, b, c])
    # slope 0 -> each s is its own offset
    assert [n.s[0, 0, 0].real for n in result] == pytest.approx([0.1, 0.5, 0.8])


def test_inputs_are_not_modified():
    a = _net([1, 2, 3, 4, 5])
    b = _net([2.5, 3.5, 4.5, 5.5])
    a_f, a_s = a.f.copy(), a.s.copy()
    b_f, b_s = b.f.copy(), b.s.copy()
    overlap_multi([a, b])
    # the function returns its result; the arguments keep their data
    np.testing.assert_array_equal(a.f, a_f)
    np.testing.assert_array_equal(a.s, a_s)
    np.testing.assert_array_equal(b.f, b_f)
    np.testing.assert_array_equal(b.s, b_s)


# NOT SETTLED: the interpolation method is not stated; should later networks be interpolated linearly or cubically, and in real/imaginary or magnitude/phase form?
