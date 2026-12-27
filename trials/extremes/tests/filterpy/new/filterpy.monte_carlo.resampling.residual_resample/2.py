import numpy as np
import pytest

from filterpy.monte_carlo.resampling import residual_resample


def _counts(indexes, n):
    indexes = np.asarray(indexes)
    assert indexes.shape == (n,)
    assert np.issubdtype(indexes.dtype, np.integer)
    assert np.all(indexes >= 0)
    assert np.all(indexes < n)
    return np.bincount(indexes, minlength=n)


def test_returns_integer_ndarray_of_length_n():
    result = residual_resample([0.375, 0.375, 0.125, 0.125])
    assert isinstance(result, np.ndarray)
    _counts(result, 4)


def test_uniform_weights_select_each_particle_once():
    # N*w = 4*0.25 = 1 for every particle, so nothing remains
    counts = _counts(residual_resample([0.25, 0.25, 0.25, 0.25]), 4)
    np.testing.assert_array_equal(counts, [1, 1, 1, 1])


def test_integer_expected_counts_are_deterministic():
    # N*w = 4*[0.5, 0.25, 0.25, 0] = [2, 1, 1, 0], sum 4, nothing remains
    counts = _counts(residual_resample(np.array([0.5, 0.25, 0.25, 0.0])), 4)
    np.testing.assert_array_equal(counts, [2, 1, 1, 0])


def test_all_weight_on_one_particle():
    # N*w = 4*[0, 0, 1, 0] = [0, 0, 4, 0]
    result = residual_resample([0.0, 0.0, 1.0, 0.0])
    np.testing.assert_array_equal(result, [2, 2, 2, 2])


def test_single_particle():
    # N*w = 1*1 = 1 copy of index 0
    np.testing.assert_array_equal(residual_resample([1.0]), [0])


def test_guaranteed_copies_and_remainder():
    np.random.seed(1)
    weights = [0.375, 0.375, 0.125, 0.125]
    for _ in range(200):
        counts = _counts(residual_resample(weights), 4)
        # N*w = [1.5, 1.5, 0.5, 0.5], int gives [1, 1, 0, 0]
        assert np.all(counts >= [1, 1, 0, 0])
        # 4 - (1+1+0+0) = 2 draws remain, so at most floor + 2
        assert np.all(counts <= [3, 3, 2, 2])
        assert counts.sum() == 4


def test_particles_without_residual_get_no_extra_copies():
    np.random.seed(2)
    # N*w = 4*[0.5, 0.375, 0.125, 0] = [2, 1.5, 0.5, 0]
    weights = [0.5, 0.375, 0.125, 0.0]
    for _ in range(200):
        counts = _counts(residual_resample(weights), 4)
        assert counts[0] == 2  # int(2) = 2, residual 0
        assert counts[3] == 0  # zero weight
        assert counts[1] >= 1  # int(1.5) = 1
        assert counts[1] + counts[2] == 2  # 4 - 2 - 0


def test_tiny_weight_is_never_lost_from_dominant_particle():
    np.random.seed(3)
    tiny = 1e-12
    weights = [1.0 - tiny, tiny, 0.0, 0.0]
    for _ in range(50):
        counts = _counts(residual_resample(weights), 4)
        # int(4*(1 - 1e-12)) = 3 guaranteed copies
        assert counts[0] >= 3
        assert counts[2] == 0
        assert counts[3] == 0


def test_mean_counts_match_n_times_weight():
    np.random.seed(4)
    weights = [0.375, 0.375, 0.125, 0.125]
    trials = 4000
    total = np.zeros(4)
    for _ in range(trials):
        total += _counts(residual_resample(weights), 4)
    # E[count] = N*w = 4*w = [1.5, 1.5, 0.5, 0.5]
    # per-trial std < 1, so the std of the mean is < 1/sqrt(4000) = 0.016
    np.testing.assert_allclose(total / trials, [1.5, 1.5, 0.5, 0.5],
                               rtol=0, atol=0.08)


def test_second_call_after_changing_weights_in_place():
    weights = np.array([0.5, 0.25, 0.25, 0.0])
    # 4*w = [2, 1, 1, 0]
    np.testing.assert_array_equal(
        _counts(residual_resample(weights), 4), [2, 1, 1, 0])

    weights[:] = [0.0, 0.25, 0.25, 0.5]
    # 4*w = [0, 1, 1, 2]
    np.testing.assert_array_equal(
        _counts(residual_resample(weights), 4), [0, 1, 1, 2])


def test_second_call_with_different_length():
    # 4*w = [1, 1, 1, 1]
    np.testing.assert_array_equal(
        _counts(residual_resample([0.25] * 4), 4), [1, 1, 1, 1])
    # 8*w = 8*[0.5, 0.125, 0.375, 0, 0, 0, 0, 0] = [4, 1, 3, 0, 0, 0, 0, 0]
    weights = [0.5, 0.125, 0.375, 0.0, 0.0, 0.0, 0.0, 0.0]
    np.testing.assert_array_equal(
        _counts(residual_resample(weights), 8), [4, 1, 3, 0, 0, 0, 0, 0])


# NOT SETTLED: the documentation does not say whether weights must sum to 1, so should unnormalized weights be normalized, rejected, or used as given?
# NOT SETTLED: "a standard resampling algorithm" is not named, so which one (multinomial, systematic, stratified) draws the remaining indexes?
