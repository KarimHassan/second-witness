import numpy as np
import pytest

from filterpy.monte_carlo.resampling import residual_resample


def _counts(indexes, n):
    return np.bincount(np.asarray(indexes), minlength=n)


def test_returns_integer_ndarray_of_length_n_with_valid_indexes():
    np.random.seed(1)
    weights = [0.1, 0.2, 0.3, 0.15, 0.25]  # N = 5
    result = residual_resample(weights)
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    assert result.shape == (5,)  # one index per particle
    assert np.all(result >= 0)
    assert np.all(result < 5)


def test_uniform_weights_select_each_particle_once():
    # N*w = 4*0.25 = 1 for each particle, nothing remains
    result = residual_resample([0.25, 0.25, 0.25, 0.25])
    np.testing.assert_array_equal(np.sort(result), [0, 1, 2, 3])


def test_integer_expected_counts_are_deterministic():
    # N*w = 4*0.5, 4*0.25, 4*0.25, 4*0 = 2, 1, 1, 0
    result = residual_resample(np.array([0.5, 0.25, 0.25, 0.0]))
    np.testing.assert_array_equal(_counts(result, 4), [2, 1, 1, 0])


def test_single_dominant_particle():
    # N*w = 0, 0, 4*1 = 4, 0
    result = residual_resample([0.0, 0.0, 1.0, 0.0])
    np.testing.assert_array_equal(result, [2, 2, 2, 2])


def test_single_particle():
    # N*w = 1*1 = 1
    result = residual_resample([1.0])
    np.testing.assert_array_equal(result, [0])


def test_accepts_tuple():
    # N*w = 2*0.5 = 1 each
    result = residual_resample((0.5, 0.5))
    np.testing.assert_array_equal(np.sort(result), [0, 1])


def test_many_uniform_particles():
    n = 1024  # 1/1024 is exact in binary, so N*w = 1 for each particle
    result = residual_resample(np.full(n, 1.0 / n))
    np.testing.assert_array_equal(np.sort(result), np.arange(n))


@pytest.mark.parametrize("seed", range(50))
def test_remainder_is_drawn_only_from_nonzero_residuals(seed):
    np.random.seed(seed)
    # N*w = 2, 1, 0.5, 0.5: deterministic counts 2, 1, 0, 0
    # one slot remains, residuals 0, 0, 0.5, 0.5
    counts = _counts(residual_resample([0.5, 0.25, 0.125, 0.125]), 4)
    assert counts[0] == 2
    assert counts[1] == 1
    assert counts[2] + counts[3] == 1  # 4 - 3 = 1


@pytest.mark.parametrize("seed", range(50))
def test_each_particle_gets_at_least_integer_part(seed):
    np.random.seed(seed)
    # N*w = 1.6, 1.2, 0.8, 0.4: integer parts 1, 1, 0, 0
    counts = _counts(residual_resample([0.4, 0.3, 0.2, 0.1]), 4)
    assert counts.sum() == 4
    assert np.all(counts >= [1, 1, 0, 0])


def test_zero_weight_particle_is_never_selected():
    np.random.seed(3)
    # N*w = 1.5, 0, 1.5: zero integer part and zero residual for index 1
    for _ in range(200):
        counts = _counts(residual_resample([0.5, 0.0, 0.5]), 3)
        assert counts[1] == 0
        assert counts[0] >= 1
        assert counts[2] >= 1


def test_mean_counts_match_n_times_weight():
    np.random.seed(12345)
    weights = [0.4, 0.3, 0.2, 0.1]
    trials = 20000
    total = np.zeros(4)
    for _ in range(trials):
        total += _counts(residual_resample(weights), 4)
    # E[count] = N*w = 4*0.4, 4*0.3, 4*0.2, 4*0.1 = 1.6, 1.2, 0.8, 0.4
    # standard error is at most about 0.005, so 0.03 is a wide margin
    np.testing.assert_allclose(total / trials, [1.6, 1.2, 0.8, 0.4], rtol=0, atol=0.03)


def test_second_call_reflects_changed_weights():
    weights = [0.5, 0.5, 0.0, 0.0]
    # N*w = 2, 2, 0, 0
    first = residual_resample(weights)
    np.testing.assert_array_equal(_counts(first, 4), [2, 2, 0, 0])

    weights[:] = [0.0, 0.0, 0.25, 0.75]
    # N*w = 0, 0, 1, 3
    second = residual_resample(weights)
    np.testing.assert_array_equal(_counts(second, 4), [0, 0, 1, 3])


# NOT SETTLED: whether weights must already sum to 1, and should unnormalized weights such as [2, 2] be normalized internally or rejected?
