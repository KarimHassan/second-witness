import numpy as np
import pytest

from filterpy.monte_carlo.resampling import residual_resample


def _counts(indexes, n):
    return np.bincount(np.asarray(indexes), minlength=n)


def test_returns_integer_ndarray_of_length_n():
    np.random.seed(0)
    weights = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
    result = residual_resample(weights)
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    assert result.shape == (5,)  # N = 5 weights, so 5 resampled indexes


def test_indexes_are_valid():
    np.random.seed(1)
    weights = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
    for _ in range(200):
        result = residual_resample(weights)
        assert np.all(result >= 0)
        assert np.all(result < 5)  # valid indexes are 0..N-1


def test_accepts_plain_list():
    result = residual_resample([0.5, 0.25, 0.25, 0.0])
    # N*w = 4*[.5, .25, .25, 0] = [2, 1, 1, 0]
    np.testing.assert_array_equal(_counts(result, 4), [2, 1, 1, 0])


def test_uniform_weights_select_each_particle_once():
    result = residual_resample(np.full(8, 0.125))
    # N*w = 8 * 0.125 = 1 for every particle
    np.testing.assert_array_equal(_counts(result, 8), np.ones(8, dtype=int))


def test_integer_expected_counts_are_reproduced_exactly():
    weights = np.array([0.125, 0.0, 0.5, 0.25, 0.0, 0.125, 0.0, 0.0])
    result = residual_resample(weights)
    # N*w = 8*w = [1, 0, 4, 2, 0, 1, 0, 0], total 8, nothing remaining
    np.testing.assert_array_equal(_counts(result, 8), [1, 0, 4, 2, 0, 1, 0, 0])


def test_all_weight_on_one_particle():
    result = residual_resample(np.array([0.0, 0.0, 1.0, 0.0]))
    # N*w = [0, 0, 4, 0]
    np.testing.assert_array_equal(result, [2, 2, 2, 2])


def test_single_particle():
    result = residual_resample(np.array([1.0]))
    # N*w = 1*1 = 1 copy of index 0
    np.testing.assert_array_equal(result, [0])


@pytest.mark.parametrize("seed", range(20))
def test_each_particle_gets_at_least_floor_n_w(seed):
    rng = np.random.RandomState(seed)
    weights = rng.random_sample(17)
    weights /= weights.sum()
    np.random.seed(seed)
    result = residual_resample(weights)
    assert len(result) == 17
    # guaranteed copies are int(N*w) with N = 17
    minimum = np.floor(17 * weights).astype(int)
    assert np.all(_counts(result, 17) >= minimum)


def test_remainder_is_drawn_only_from_particles_with_a_residual():
    np.random.seed(2)
    weights = np.array([0.5625, 0.25, 0.1875, 0.0])
    # N*w = [2.25, 1, 0.75, 0]; int parts [2, 1, 0, 0]; 1 remaining
    # residuals [0.25, 0, 0.75, 0], so only particle 0 or 2 can get it
    for _ in range(500):
        counts = _counts(residual_resample(weights), 4)
        assert counts.sum() == 4
        assert counts[0] in (2, 3)
        assert counts[1] == 1
        assert counts[2] in (0, 1)
        assert counts[3] == 0


def test_mean_counts_equal_n_w():
    np.random.seed(3)
    weights = np.array([0.5625, 0.25, 0.1875, 0.0])
    trials = 4000
    total = np.zeros(4)
    for _ in range(trials):
        total += _counts(residual_resample(weights), 4)
    # E[count] = N*w = 4*[.5625, .25, .1875, 0] = [2.25, 1, 0.75, 0]
    np.testing.assert_allclose(total / trials, [2.25, 1.0, 0.75, 0.0], atol=0.05)


# NOT SETTLED: the "standard resampling algorithm" for the remainder is not named; should it be multinomial, systematic, stratified or another, since each gives a different joint distribution of counts?
# NOT SETTLED: the documentation does not say whether weights must sum to 1; should unnormalised weights be normalised by the function, or is normalising them the caller's job?
