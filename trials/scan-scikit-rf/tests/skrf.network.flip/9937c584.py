import numpy as np
import pytest

from skrf.network import flip


def labelled(nports):
    # a[i, j] = 10*i + j + 1j*(i + 10*j), so every entry is unique
    return np.array(
        [[10 * i + j + 1j * (i + 10 * j) for j in range(nports)] for i in range(nports)],
        dtype=complex,
    )


def swapped_port(k, n):
    # ports 0..n-1 exchange places with ports n..2n-1
    return k + n if k < n else k - n


def test_two_port_swaps_reflections_and_transmissions():
    a = np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]])
    # n = 1, port map 0->1, 1->0, so c[i, j] = a[1-i, 1-j]
    expected = np.array(
        [
            [7 + 8j, 5 + 6j],  # a[1,1], a[1,0]
            [3 + 4j, 1 + 2j],  # a[0,1], a[0,0]
        ]
    )
    np.testing.assert_array_equal(flip(a.copy()), expected)


def test_four_port_swaps_port_halves_preserving_order():
    a = np.array(
        [
            [0, 1, 2, 3],
            [10, 11, 12, 13],
            [20, 21, 22, 23],
            [30, 31, 32, 33],
        ],
        dtype=complex,
    )
    # n = 2, new ports (0,1,2,3) are old ports (2,3,0,1)
    expected = np.array(
        [
            [22, 23, 20, 21],  # old row 2, columns 2,3,0,1
            [32, 33, 30, 31],  # old row 3
            [2, 3, 0, 1],  # old row 0
            [12, 13, 10, 11],  # old row 1
        ],
        dtype=complex,
    )
    np.testing.assert_array_equal(flip(a.copy()), expected)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_every_element_follows_port_map(n):
    a = labelled(2 * n)
    c = flip(a.copy())
    assert c.shape == (2 * n, 2 * n)
    for i in range(2 * n):
        for j in range(2 * n):
            # c[i, j] = a[p(i), p(j)], where p(k) = k+n if k < n else k-n
            assert c[i, j] == a[swapped_port(i, n), swapped_port(j, n)]


@pytest.mark.parametrize("nfreq, n", [(1, 1), (5, 1), (2, 2), (4, 2), (3, 3)])
def test_frequency_stack_flips_each_frequency_independently(nfreq, n):
    # frequency f is offset by 1000*f to make each slice distinct
    a = np.array([labelled(2 * n) + 1000 * f for f in range(nfreq)])
    c = flip(a.copy())
    assert c.shape == (nfreq, 2 * n, 2 * n)
    for f in range(nfreq):
        for i in range(2 * n):
            for j in range(2 * n):
                # c[f, i, j] = a[f, p(i), p(j)]; the frequency index is unchanged
                assert c[f, i, j] == a[f, swapped_port(i, n), swapped_port(j, n)]


@pytest.mark.parametrize("shape", [(2, 2), (4, 4), (6, 6), (3, 4, 4)])
def test_flipping_twice_restores_original(shape):
    rng = np.random.default_rng(0)
    a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    # swapping the two port halves twice is the identity
    np.testing.assert_array_equal(flip(flip(a.copy())), a)
