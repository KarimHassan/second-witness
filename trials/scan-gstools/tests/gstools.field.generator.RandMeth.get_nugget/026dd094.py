import numpy as np
import pytest

from gstools import Gaussian
from gstools.field.generator import RandMeth

SIZE = 200000


def make_model(nugget, var=2.0):
    return Gaussian(dim=2, var=var, len_scale=10.0, nugget=nugget)


def make_generator(nugget, seed=12345, var=2.0):
    return RandMeth(make_model(nugget, var=var), mode_no=100, seed=seed)


@pytest.mark.parametrize("shape", [(1,), (7,), (3, 4), (2, 3, 5)])
def test_nugget_has_requested_shape(shape):
    values = make_generator(1.5).get_nugget(shape)
    # documented: same shape as the summed modes, which is the argument
    assert np.shape(values) == shape


def test_nugget_values_are_real_and_finite():
    values = np.asarray(make_generator(1.5).get_nugget((50, 20)))
    assert np.isrealobj(values)
    assert np.all(np.isfinite(values))


@pytest.mark.parametrize("shape", [(10,), (4, 6)])
def test_zero_nugget_gives_zeros_in_requested_shape(shape):
    values = make_generator(0.0).get_nugget(shape)
    assert np.shape(values) == shape
    # a nugget variance of 0 means every value is sqrt(0) * z = 0
    np.testing.assert_array_equal(values, np.zeros(shape))


def test_nugget_mean_is_zero():
    values = make_generator(4.0).get_nugget((SIZE,))
    # noise has mean 0; standard error = sqrt(4 / 200000) = 0.0045
    assert np.mean(values) == pytest.approx(0.0, abs=0.03)


@pytest.mark.parametrize("nugget", [0.25, 1.0, 4.0])
def test_nugget_variance_equals_model_nugget(nugget):
    values = make_generator(nugget).get_nugget((SIZE,))
    # the model nugget is a variance: Var = nugget (0.25, 1.0, 4.0)
    # relative standard error = sqrt(2 / 200000) = 0.0032
    assert np.var(values) == pytest.approx(nugget, rel=0.03)


@pytest.mark.parametrize("var", [0.1, 10.0])
def test_nugget_variance_does_not_depend_on_model_variance(var):
    values = make_generator(4.0, var=var).get_nugget((SIZE,))
    # Var = nugget = 4.0, whatever the value of var
    assert np.var(values) == pytest.approx(4.0, rel=0.03)


def test_nugget_is_normally_distributed():
    values = np.asarray(make_generator(4.0).get_nugget((SIZE,)))
    # standardise with std = sqrt(4) = 2
    z = values / 2.0
    # P(|Z| < 1) = erf(1 / sqrt(2)) = 0.6827
    assert np.mean(np.abs(z) < 1) == pytest.approx(0.6827, abs=0.01)
    # P(|Z| < 2) = erf(2 / sqrt(2)) = 0.9545
    assert np.mean(np.abs(z) < 2) == pytest.approx(0.9545, abs=0.005)
    # normal third moment = 0
    assert np.mean(z**3) == pytest.approx(0.0, abs=0.06)
    # normal fourth moment = 3
    assert np.mean(z**4) == pytest.approx(3.0, abs=0.15)


def test_nugget_values_are_spatially_uncorrelated():
    values = np.asarray(make_generator(1.0).get_nugget((SIZE,)))
    corr = np.corrcoef(values[:-1], values[1:])[0, 1]
    # a nugget is uncorrelated noise: correlation = 0, SE = 1/sqrt(200000)
    assert corr == pytest.approx(0.0, abs=0.015)


def test_same_seed_gives_same_nugget():
    first = make_generator(1.0, seed=7).get_nugget((100,))
    second = make_generator(1.0, seed=7).get_nugget((100,))
    np.testing.assert_allclose(first, second)


def test_different_seeds_give_different_nugget():
    first = make_generator(1.0, seed=7).get_nugget((100,))
    second = make_generator(1.0, seed=8).get_nugget((100,))
    assert not np.allclose(first, second)


def test_nugget_follows_updated_model():
    generator = make_generator(1.0)
    generator.update(model=make_model(9.0))
    values = generator.get_nugget((SIZE,))
    # after the update, Var = new nugget = 9.0
    assert np.var(values) == pytest.approx(9.0, rel=0.03)


# NOT SETTLED: nothing says how the random state advances between calls; should repeated get_nugget calls on one instance with a fixed seed return new draws or the same values?
