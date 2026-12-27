import random

import numpy as np
import pytest

from filterpy.monte_carlo.resampling import systematic_resample


def _seed(seed):
    np.random.seed(seed)
    random.seed(seed)


def test_returns_integer_ndarray_of_length_n():
    _seed(0)
    got = systematic_resample(np.array([0.1, 0.2, 0.3, 0.4]))
    assert isinstance(got, np.ndarray)
    assert np.issubdtype(got.dtype, np.integer)
    assert got.shape == (4,)  # N = 4 weights, so 4 resamples


def test_accepts_plain_list():
    _seed(1)
    got = systematic_resample([0.25, 0.25, 0.25, 0.25])
    # one position in each [i/4, (i+1)/4), and weight i covers exactly that interval
    np.testing.assert_array_equal(got, [0, 1, 2, 3])


@pytest.mark.parametrize("n", [1, 2, 8, 64])
def test_uniform_weights_select_each_index_once(n):
    for seed in range(50):
        _seed(seed)
        got = systematic_resample(np.full(n, 1.0 / n))
        # N*w = n*(1/n) = 1 copy of each index
        np.testing.assert_array_equal(got, np.arange(n))


def test_exact_multiples_of_one_over_n():
    for seed in range(50):
        _seed(seed)
        got = systematic_resample([0.5, 0.25, 0.25, 0.0])
        # copies = 4*w = 4*0.5, 4*0.25, 4*0.25, 4*0 = 2, 1, 1, 0
        np.testing.assert_array_equal(got, [0, 0, 1, 2])


@pytest.mark.parametrize("hot", [0, 2, 4])
def test_all_weight_on_one_index(hot):
    weights = np.zeros(5)
    weights[hot] = 1.0
    for seed in range(50):
        _seed(seed)
        got = systematic_resample(weights)
        # copies of hot = 5*1.0 = 5
        np.testing.assert_array_equal(got, [hot] * 5)


def test_single_shared_offset_gives_only_two_outcomes():
    # cumulative weights: 0.125, 0.375, 0.625, 1.0; positions (i + u)/4
    # u < 0.5: positions lie in bins 0, 1, 2, 3
    # u > 0.5: positions lie in bins 1, 2, 3, 3
    seen = set()
    for seed in range(200):
        _seed(seed)
        got = systematic_resample([0.125, 0.25, 0.25, 0.375])
        seen.add(tuple(int(i) for i in got))
    assert seen == {(0, 1, 2, 3), (1, 2, 3, 3)}


def test_copy_counts_are_floor_or_ceil_of_n_times_weight():
    gen = np.random.RandomState(123)
    for seed in range(200):
        weights = gen.rand(17)
        weights /= weights.sum()
        _seed(seed)
        got = systematic_resample(weights)
        assert got.shape == (17,)
        assert got.min() >= 0
        assert got.max() < 17
        assert np.all(np.diff(got) >= 0)  # positions increase, so indexes cannot decrease
        counts = np.bincount(got, minlength=17)
        # evenly spaced points 1/N apart in an interval of width w: floor(N*w) or ceil(N*w)
        assert np.all(counts >= np.floor(17 * weights - 1e-9))
        assert np.all(counts <= np.ceil(17 * weights + 1e-9))


def test_mean_copy_count_matches_n_times_weight():
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    trials = 4000
    total = np.zeros(4)
    _seed(2024)
    for _ in range(trials):
        total += np.bincount(systematic_resample(weights), minlength=4)
    # E[copies] = 4*w = 0.4, 0.8, 1.2, 1.6
    # standard error <= 0.5/sqrt(4000) = 0.008, so 0.05 is over 6 standard errors
    np.testing.assert_allclose(total / trials, [0.4, 0.8, 1.2, 1.6], rtol=0, atol=0.05)


def test_does_not_modify_input():
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    original = weights.copy()
    _seed(3)
    systematic_resample(weights)
    np.testing.assert_array_equal(weights, original)


def test_second_call_reflects_changed_weights():
    weights = np.array([1.0, 0.0, 0.0, 0.0])
    _seed(4)
    first = systematic_resample(weights)
    np.testing.assert_array_equal(first, [0, 0, 0, 0])  # 4*1.0 = 4 copies of 0
    weights[0] = 0.0
    weights[3] = 1.0
    second = systematic_resample(weights)
    np.testing.assert_array_equal(second, [3, 3, 3, 3])  # 4*1.0 = 4 copies of 3


# LOOKS WRONG: the summary says "systemic resampling", I would expect "systematic resampling", because that is the name of the method and of the function.

# NOT SETTLED: normalisation of weights; must they sum to 1, or should the function accept unnormalised weights and normalise them itself?
