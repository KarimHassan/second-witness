import numpy as np
import pytest

from skrf.network import Network, overlap

GHZ = 1e9


def make_network(f_ghz, s, z0=50):
    f_hz = np.asarray(f_ghz, dtype=float) * GHZ
    return Network(f=f_hz, s=np.asarray(s, dtype=complex), z0=z0, f_unit="Hz")


def line_one_port(f_ghz, offset, slope, phase=0.0):
    # Constant phase and linear, positive magnitude: linear interpolation in
    # real/imag and in magnitude/phase give the same result.
    f_ghz = np.asarray(f_ghz, dtype=float)
    values = (offset + slope * f_ghz) * np.exp(1j * phase)
    return values.reshape(-1, 1, 1)


def assert_freqs(ntwk, expected_ghz):
    expected_hz = np.asarray(expected_ghz, dtype=float) * GHZ
    assert ntwk.f.shape == expected_hz.shape
    np.testing.assert_allclose(ntwk.f, expected_hz, rtol=1e-12)


def test_returns_two_networks():
    f = [1, 2, 3]
    a = make_network(f, line_one_port(f, 0.1, 0.01))
    b = make_network(f, line_one_port(f, 0.2, 0.01))

    result = overlap(a, b)

    assert len(result) == 2
    assert isinstance(result[0], Network)
    assert isinstance(result[1], Network)


def test_identical_frequencies_keep_all_data():
    f = [1, 2, 3, 4]
    a = make_network(f, line_one_port(f, 0.1, 0.02, phase=0.3))
    b = make_network(f, line_one_port(f, 0.5, -0.03, phase=-1.1))

    a_new, b_new = overlap(a, b)

    assert_freqs(a_new, f)  # both cover 1..4 GHz
    assert_freqs(b_new, f)
    np.testing.assert_allclose(a_new.s, a.s, atol=1e-12)
    np.testing.assert_allclose(b_new.s, b.s, atol=1e-12)


def test_partial_overlap_on_shared_grid():
    fa = [1, 2, 3, 4, 5, 6]
    fb = [4, 5, 6, 7, 8, 9]
    a = make_network(fa, line_one_port(fa, 0.1, 0.02))
    b = make_network(fb, line_one_port(fb, 0.3, 0.01))

    a_new, b_new = overlap(a, b)

    assert_freqs(a_new, [4, 5, 6])  # [max(1,4), min(6,9)] = [4, 6]
    assert_freqs(b_new, [4, 5, 6])
    # a: 0.1 + 0.02*f = 0.18, 0.20, 0.22
    np.testing.assert_allclose(a_new.s[:, 0, 0], [0.18, 0.20, 0.22], atol=1e-12)
    # b: 0.3 + 0.01*f = 0.34, 0.35, 0.36
    np.testing.assert_allclose(b_new.s[:, 0, 0], [0.34, 0.35, 0.36], atol=1e-12)


def test_b_is_interpolated_onto_a_frequencies():
    fa = [1, 2, 3, 4, 5]
    fb = [1.5, 2.5, 3.5, 4.5, 5.5]
    a = make_network(fa, line_one_port(fa, 0.1, 0.05))
    b = make_network(fb, line_one_port(fb, 0.2, 0.1, phase=0.5))

    a_new, b_new = overlap(a, b)

    assert_freqs(a_new, [2, 3, 4, 5])  # A points inside [1.5, 5]
    assert_freqs(b_new, [2, 3, 4, 5])
    # a: 0.1 + 0.05*f = 0.20, 0.25, 0.30, 0.35
    np.testing.assert_allclose(a_new.s[:, 0, 0], [0.20, 0.25, 0.30, 0.35], atol=1e-10)
    # b: (0.2 + 0.1*f)*exp(0.5j) = (0.4, 0.5, 0.6, 0.7)*exp(0.5j)
    expected_b = np.array([0.4, 0.5, 0.6, 0.7]) * np.exp(0.5j)
    np.testing.assert_allclose(b_new.s[:, 0, 0], expected_b, atol=1e-10)


def test_a_is_dominant_when_b_is_finer():
    fa = [2, 4, 6]
    fb = [1, 2, 3, 4, 5, 6, 7]
    a = make_network(fa, line_one_port(fa, 0.1, 0.05))
    b = make_network(fb, line_one_port(fb, 0.2, 0.05))

    a_new, b_new = overlap(a, b)

    assert_freqs(a_new, [2, 4, 6])  # A's own points, all inside [1, 7]
    assert_freqs(b_new, [2, 4, 6])
    # b: 0.2 + 0.05*f = 0.3, 0.4, 0.5
    np.testing.assert_allclose(b_new.s[:, 0, 0], [0.3, 0.4, 0.5], atol=1e-10)


def test_a_is_dominant_when_b_is_coarser():
    fa = [2, 3, 4, 5, 6]
    fb = [1, 7]
    a = make_network(fa, line_one_port(fa, 0.1, 0.05))
    b = make_network(fb, line_one_port(fb, 0.2, 0.05))

    a_new, b_new = overlap(a, b)

    assert_freqs(a_new, [2, 3, 4, 5, 6])  # all inside [1, 7]
    assert_freqs(b_new, [2, 3, 4, 5, 6])
    # b: 0.2 + 0.05*f = 0.30, 0.35, 0.40, 0.45, 0.50
    np.testing.assert_allclose(
        b_new.s[:, 0, 0], [0.30, 0.35, 0.40, 0.45, 0.50], atol=1e-10
    )


def test_a_contained_within_b():
    fa = [4, 5, 6]
    fb = [1, 3, 5, 7, 9]
    a = make_network(fa, line_one_port(fa, 0.1, 0.02))
    b = make_network(fb, line_one_port(fb, 0.1, 0.03))

    a_new, b_new = overlap(a, b)

    assert_freqs(a_new, [4, 5, 6])
    assert_freqs(b_new, [4, 5, 6])
    np.testing.assert_allclose(a_new.s, a.s, atol=1e-12)
    # b: 0.1 + 0.03*f = 0.22, 0.25, 0.28
    np.testing.assert_allclose(b_new.s[:, 0, 0], [0.22, 0.25, 0.28], atol=1e-10)


def test_b_contained_within_a():
    fa = [1, 2, 3, 4, 5, 6, 7, 8]
    fb = [2.5, 4.5, 6.5]
    a = make_network(fa, line_one_port(fa, 0.1, 0.02))
    b = make_network(fb, line_one_port(fb, 0.1, 0.04))

    a_new, b_new = overlap(a, b)

    assert_freqs(a_new, [3, 4, 5, 6])  # A points inside [2.5, 6.5]
    assert_freqs(b_new, [3, 4, 5, 6])
    # a: 0.1 + 0.02*f = 0.16, 0.18, 0.20, 0.22
    np.testing.assert_allclose(a_new.s[:, 0, 0], [0.16, 0.18, 0.20, 0.22], atol=1e-12)
    # b: 0.1 + 0.04*f = 0.22, 0.26, 0.30, 0.34
    np.testing.assert_allclose(b_new.s[:, 0, 0], [0.22, 0.26, 0.30, 0.34], atol=1e-10)


def test_a_above_b_in_frequency():
    fa = [5, 6, 7, 8]
    fb = [2, 4, 6.5]
    a = make_network(fa, line_one_port(fa, 0.1, 0.02))
    b = make_network(fb, line_one_port(fb, 0.2, 0.02))

    a_new, b_new = overlap(a, b)

    assert_freqs(a_new, [5, 6])  # A points inside [5, 6.5]
    assert_freqs(b_new, [5, 6])
    # a: 0.1 + 0.02*f = 0.20, 0.22
    np.testing.assert_allclose(a_new.s[:, 0, 0], [0.20, 0.22], atol=1e-12)
    # b: 0.2 + 0.02*f = 0.30, 0.32
    np.testing.assert_allclose(b_new.s[:, 0, 0], [0.30, 0.32], atol=1e-10)


def test_two_port_elements_stay_in_place():
    fa = np.array([1, 2, 3, 4], dtype=float)
    fb = np.array([1.5, 2.5, 3.5, 4.5])
    base = np.array([[0.1, 0.2], [0.3, 0.4]])
    sa = base[None, :, :] * fa[:, None, None] * 0.5
    sb = base[None, :, :] * fb[:, None, None] * 0.2
    a = make_network(fa, sa)
    b = make_network(fb, sb)

    a_new, b_new = overlap(a, b)

    assert_freqs(a_new, [2, 3, 4])  # A points inside [1.5, 4]
    assert_freqs(b_new, [2, 3, 4])
    # a: base * f * 0.5 = base * (1.0, 1.5, 2.0)
    expected_a = base[None, :, :] * np.array([1.0, 1.5, 2.0])[:, None, None]
    # b: base * f * 0.2 = base * (0.4, 0.6, 0.8)
    expected_b = base[None, :, :] * np.array([0.4, 0.6, 0.8])[:, None, None]
    np.testing.assert_allclose(a_new.s, expected_a, atol=1e-10)
    np.testing.assert_allclose(b_new.s, expected_b, atol=1e-10)


def test_reference_impedances_are_retained():
    fa = [1, 2, 3, 4]
    fb = [2, 3, 4, 5]
    a = make_network(fa, line_one_port(fa, 0.1, 0.02), z0=50)
    b = make_network(fb, line_one_port(fb, 0.1, 0.02), z0=75)

    a_new, b_new = overlap(a, b)

    np.testing.assert_allclose(a_new.z0, np.full((3, 1), 50))  # 3 points: 2, 3, 4
    np.testing.assert_allclose(b_new.z0, np.full((3, 1), 75))


# NOT SETTLED: the interpolation method for ntwkB is not stated; should it be linear or higher order, and applied to real/imaginary parts or to magnitude/phase?
