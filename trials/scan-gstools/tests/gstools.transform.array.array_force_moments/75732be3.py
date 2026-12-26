import numpy as np
import pytest

from gstools.transform.array import array_force_moments


def _field(shape=(200,), loc=3.0, scale=2.5, seed=1234):
    return np.random.default_rng(seed).normal(loc, scale, size=shape)


def _assert_variance(values, expected):
    # The estimator is not documented, so accept population or sample variance,
    # but nothing else.
    population = np.var(values)
    sample = np.var(values, ddof=1)
    assert np.isclose(population, expected, rtol=1e-10) or np.isclose(
        sample, expected, rtol=1e-10
    )


def test_default_mean_is_zero_and_variance_is_one():
    out = array_force_moments(_field())
    # default mean = 0
    assert np.mean(out) == pytest.approx(0.0, abs=1e-10)
    # default var = 1
    _assert_variance(out, 1.0)


@pytest.mark.parametrize(
    "mean, var",
    [
        (0.0, 4.0),  # expected mean 0, variance 4
        (10.0, 1.0),  # expected mean 10, variance 1
        (-7.5, 0.25),  # expected mean -7.5, variance 0.25
        (100.0, 9.0),  # expected mean 100, variance 9
    ],
)
def test_requested_moments_are_forced(mean, var):
    out = array_force_moments(_field(), mean=mean, var=var)
    assert np.mean(out) == pytest.approx(mean, abs=1e-10)
    _assert_variance(out, var)


def test_small_field_gets_requested_moments():
    field = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = array_force_moments(field, mean=10.0, var=4.0)
    # requested mean = 10
    assert np.mean(out) == pytest.approx(10.0)
    # requested var = 4
    _assert_variance(out, 4.0)


def test_returns_array_with_input_shape():
    field = _field(shape=(4, 5, 6))
    out = array_force_moments(field, mean=2.0, var=3.0)
    assert isinstance(out, np.ndarray)
    # same field, transformed: shape stays (4, 5, 6)
    assert out.shape == (4, 5, 6)


def test_moments_apply_to_whole_multidimensional_field():
    field = _field(shape=(20, 30))
    out = array_force_moments(field, mean=2.0, var=3.0)
    # mean over all 20 * 30 = 600 values is 2
    assert np.mean(out) == pytest.approx(2.0)
    # variance over all 600 values is 3
    _assert_variance(out, 3.0)


def test_transformation_is_linear_in_field_values():
    field = _field()
    out = array_force_moments(field, mean=5.0, var=2.0)
    # a normal field with new first two moments is a linear map of the old one,
    # so the absolute correlation is 1
    assert abs(np.corrcoef(field, out)[0, 1]) == pytest.approx(1.0)


def test_variance_scales_deviations_by_square_root():
    field = _field()
    out_1 = array_force_moments(field, mean=0.0, var=1.0)
    out_4 = array_force_moments(field, mean=0.0, var=4.0)
    # standard deviation ratio = sqrt(4 / 1) = 2, whichever estimator is used
    np.testing.assert_allclose(out_4, 2.0 * out_1, atol=1e-10)


def test_mean_only_shifts_the_result():
    field = _field()
    out_0 = array_force_moments(field, mean=0.0, var=2.0)
    out_8 = array_force_moments(field, mean=8.0, var=2.0)
    # shift = 8 - 0 = 8 at every point
    np.testing.assert_allclose(out_8 - out_0, 8.0, atol=1e-10)


def test_result_does_not_depend_on_input_offset():
    field = _field()
    out = array_force_moments(field, mean=1.0, var=2.0)
    shifted = array_force_moments(field + 50.0, mean=1.0, var=2.0)
    # the input mean is replaced by the desired one, so an offset of 50 cancels
    np.testing.assert_allclose(shifted, out, atol=1e-10)

# NOT SETTLED: "variance" has no estimator given (the tests accept either): should it be the population variance (ddof=0) or the sample variance (ddof=1)?
# NOT SETTLED: `var` may be None but its meaning is not described: should None keep the input variance, skip rescaling in some other way, or do something else?
