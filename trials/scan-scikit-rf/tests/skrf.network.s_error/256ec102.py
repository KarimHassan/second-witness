import numpy as np
import pytest

from skrf.network import Network, s_error

ALL_FUNCTIONS = [
    "average_l1_norm",
    "average_l2_norm",
    "maximum_l1_norm",
    "average_normalized_l1_norm",
]

S_A = [[0.5, 0.2], [0.1j, -0.4]]
S_B = [[0.1, 0.2], [-0.1j, 0.4]]
# |A - B|     = [[0.4, 0.0], [0.2, 0.8]]
# |A| + |B|   = [[0.6, 0.4], [0.2, 0.8]]

EXPECTED_2PORT = {
    # (0.4 + 0.0 + 0.2 + 0.8) / 4 = 1.4 / 4 = 0.35
    "average_l1_norm": 0.35,
    # (0.16 + 0.0 + 0.04 + 0.64) / 4 = 0.84 / 4 = 0.21
    "average_l2_norm": 0.21,
    # max(0.4, 0.0, 0.2, 0.8) = 0.8
    "maximum_l1_norm": 0.8,
    # (2 / 4) * (0.4/0.6 + 0.0/0.4 + 0.2/0.2 + 0.8/0.8) = 0.5 * 8/3 = 4/3
    "average_normalized_l1_norm": 4 / 3,
}


def make_network(s, nfreq=1):
    s = np.array(s, dtype=complex)
    return Network(
        f=np.arange(1, nfreq + 1),
        s=np.tile(s, (nfreq, 1, 1)),
        z0=50,
        f_unit="GHz",
    )


def check_single(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.size == 1
    assert result.item() == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("name", ALL_FUNCTIONS)
def test_two_port_values(name):
    result = s_error(make_network(S_A), make_network(S_B), error_function=name)
    check_single(result, EXPECTED_2PORT[name])


def test_default_is_average_l2_norm():
    result = s_error(make_network(S_A), make_network(S_B))
    # (0.16 + 0.0 + 0.04 + 0.64) / 4 = 0.21
    check_single(result, 0.21)


@pytest.mark.parametrize(
    "name, expected",
    [
        # |0.3 - 0.4j| = 0.5, divided by 1^2
        ("average_l1_norm", 0.5),
        # 0.5^2 = 0.25
        ("average_l2_norm", 0.25),
        # max of the single difference = 0.5
        ("maximum_l1_norm", 0.5),
        # 2 * 0.5 / (0.3 + 0.4) = 10/7
        ("average_normalized_l1_norm", 10 / 7),
    ],
)
def test_one_port_complex_difference(name, expected):
    result = s_error(make_network([[0.3]]), make_network([[0.4j]]), error_function=name)
    check_single(result, expected)


@pytest.mark.parametrize(
    "name, expected",
    [
        # one difference of |0.2 - (-0.7)| = 0.9 among 9 elements: 0.9 / 9 = 0.1
        ("average_l1_norm", 0.1),
        # 0.9^2 / 9 = 0.81 / 9 = 0.09
        ("average_l2_norm", 0.09),
        # largest difference = 0.9
        ("maximum_l1_norm", 0.9),
        # (2 / 9) * 0.9 / (0.2 + 0.7) = 2/9
        ("average_normalized_l1_norm", 2 / 9),
    ],
)
def test_three_port_averages_over_all_elements(name, expected):
    s_a = np.full((3, 3), 0.2, dtype=complex)
    s_b = s_a.copy()
    s_b[1, 2] = -0.7
    result = s_error(make_network(s_a), make_network(s_b), error_function=name)
    check_single(result, expected)


@pytest.mark.parametrize("name", ALL_FUNCTIONS)
def test_identical_networks_have_zero_error(name):
    result = s_error(make_network(S_A), make_network(S_A), error_function=name)
    # every |A - A| = 0
    check_single(result, 0.0)


@pytest.mark.parametrize("name", ALL_FUNCTIONS)
def test_swapping_networks_does_not_change_error(name):
    result = s_error(make_network(S_B), make_network(S_A), error_function=name)
    # |B - A| = |A - B| and |B| + |A| = |A| + |B|
    check_single(result, EXPECTED_2PORT[name])


@pytest.mark.parametrize("name", ALL_FUNCTIONS)
def test_same_matrices_at_every_frequency(name):
    result = s_error(
        make_network(S_A, nfreq=3), make_network(S_B, nfreq=3), error_function=name
    )
    # each frequency has the same matrices, so each error equals the one-frequency value
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, EXPECTED_2PORT[name], rtol=0, atol=1e-12)


# LOOKS WRONG: "Average L2 Norm" is defined as the mean of |S^A - S^B|^2 with no square root, whereas an L2 norm would normally be a root (e.g. RMS), since the stated quantity is a mean squared error.
# LOOKS WRONG: decibels are given as 20*log10(delta) for all metrics, but the L2 formula yields a squared (power-like) quantity, for which 10*log10(delta) would be expected.

# NOT SETTLED: the formulas sum only over ports, so for several frequencies should the function return one error per frequency, or reduce over frequency too (and if so, how)?
