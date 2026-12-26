import numpy as np
import pytest

import gstools as gs
from gstools.field.generator import Fourier

# Large sample for the statistical checks; all seeds are fixed.
N = 200_000


def make_model(nugget):
    return gs.Gaussian(dim=2, var=1.5, len_scale=2.0, nugget=nugget)


def make_generator(nugget, seed=1234):
    return Fourier(make_model(nugget), period=[10.0, 10.0], mode_no=8, seed=seed)


@pytest.mark.parametrize("shape", [(1,), (7,), (50,), (3, 4)])
def test_shape_matches_requested_shape(shape):
    out = make_generator(nugget=0.5).get_nugget(shape)
    assert np.shape(out) == shape  # "same shape as the summed modes"


@pytest.mark.parametrize("shape", [(7,), (3, 4)])
def test_zero_nugget_keeps_requested_shape(shape):
    out = make_generator(nugget=0.0).get_nugget(shape)
    assert np.shape(out) == shape  # the documented return shape


def test_zero_nugget_gives_zero_noise():
    out = make_generator(nugget=0.0).get_nugget((20,))
    # noise variance = nugget = 0, so every value is 0
    np.testing.assert_array_equal(out, 0.0)


def test_values_are_real_and_finite():
    out = np.asarray(make_generator(nugget=0.5).get_nugget((100,)))
    assert np.isrealobj(out)
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("nugget", [0.25, 1.0, 4.0])
def test_mean_is_zero(nugget):
    out = make_generator(nugget).get_nugget((N,))
    # expected mean 0; standard error = sqrt(nugget / N), allow 5 of them
    assert abs(np.mean(out)) < 5 * np.sqrt(nugget / N)


@pytest.mark.parametrize("nugget", [0.25, 1.0, 4.0])
def test_variance_equals_model_nugget(nugget):
    out = make_generator(nugget).get_nugget((N,))
    # The nugget is the variogram jump at the origin, i.e. the variance of the
    # uncorrelated noise: expected variance = nugget (0.25, 1.0, 4.0).
    # Standard error = nugget * sqrt(2 / N), allow 5 of them.
    assert abs(np.var(out) - nugget) < 5 * nugget * np.sqrt(2 / N)


def test_values_are_normally_distributed():
    out = np.asarray(make_generator(nugget=4.0).get_nugget((N,)))
    z = (out - out.mean()) / out.std()
    # normal: P(|z| < 1) = 0.682689, SE = sqrt(0.6827 * 0.3173 / N) = 0.00104
    assert abs(np.mean(np.abs(z) < 1) - 0.682689) < 5 * 0.00104
    # normal: P(|z| < 2) = 0.954500, SE = sqrt(0.9545 * 0.0455 / N) = 0.00047
    assert abs(np.mean(np.abs(z) < 2) - 0.954500) < 5 * 0.00047
    # normal: skewness 0, SE = sqrt(6 / N) = 0.0055
    assert abs(np.mean(z**3)) < 5 * 0.0055
    # normal: kurtosis 3, SE = sqrt(24 / N) = 0.011
    assert abs(np.mean(z**4) - 3.0) < 5 * 0.011


def test_values_are_spatially_uncorrelated():
    out = np.asarray(make_generator(nugget=1.0).get_nugget((N,)))
    corr = np.corrcoef(out[:-1], out[1:])[0, 1]
    # nugget noise has lag correlation 0; SE = 1 / sqrt(N) = 0.00224
    assert abs(corr) < 5 * 0.00224


def test_same_seed_reproduces_values():
    first = make_generator(nugget=0.5, seed=42).get_nugget((30,))
    second = make_generator(nugget=0.5, seed=42).get_nugget((30,))
    np.testing.assert_allclose(first, second)


def test_different_seeds_give_different_values():
    first = make_generator(nugget=0.5, seed=42).get_nugget((30,))
    second = make_generator(nugget=0.5, seed=43).get_nugget((30,))
    assert not np.allclose(first, second)


def test_updated_model_nugget_is_used():
    gen = make_generator(nugget=0.25)
    gen.update(model=make_model(nugget=4.0))
    out = gen.get_nugget((N,))
    # new nugget 4.0 gives variance 4.0; SE = 4 * sqrt(2 / N) = 0.01265
    assert abs(np.var(out) - 4.0) < 5 * 0.01265


# LOOKS WRONG: the class formula uses sqrt(2 S(k_i) dk), but if the Fourier grid covers both k and -k I would expect sqrt(S(k_i) dk), because with independent Z1 and Z2 the factor 2 gives twice the model variance.

# NOT SETTLED: repeated get_nugget calls on one generator could return fresh draws or the same values; which is intended?
