import numpy as np
import pytest

from gstools import Gaussian
from gstools.field.generator import Generator, RandMeth

# Generator is abstract, so get_nugget is exercised through its concrete
# subclass RandMeth.

N = 200_000


def make_generator(nugget, var=1.0, seed=12345):
    model = Gaussian(dim=2, var=var, len_scale=3.0, nugget=nugget)
    return RandMeth(model, seed=seed, mode_no=100)


def test_randmeth_is_a_generator():
    assert isinstance(make_generator(1.0), Generator)


@pytest.mark.parametrize("shape", [(1,), (7,), (4, 5), (2, 3, 4)])
def test_nugget_has_requested_shape(shape):
    nugget = make_generator(2.5).get_nugget(shape)
    assert isinstance(nugget, np.ndarray)
    # documented: same shape as the summed modes, i.e. the given tuple
    assert nugget.shape == shape


def test_zero_nugget_has_requested_shape_and_is_zero():
    nugget = make_generator(0.0).get_nugget((4, 5))
    # documented: an array in the shape of the summed modes
    assert isinstance(nugget, np.ndarray)
    assert nugget.shape == (4, 5)
    # nugget variance 0 means no nugget noise: sqrt(0) * z = 0
    np.testing.assert_array_equal(nugget, np.zeros((4, 5)))


def test_nugget_values_are_finite_and_real():
    nugget = make_generator(2.5).get_nugget((1000,))
    assert np.isrealobj(nugget)
    assert np.all(np.isfinite(nugget))


def test_nugget_has_zero_mean():
    nugget = make_generator(2.5).get_nugget((N,))
    # zero-mean noise; standard error = sqrt(2.5 / 200000) = 0.0035
    assert np.mean(nugget) == pytest.approx(0.0, abs=0.02)


@pytest.mark.parametrize("variance", [0.04, 2.5, 9.0])
def test_nugget_variance_equals_model_nugget(variance):
    nugget = make_generator(variance).get_nugget((N,))
    # the model nugget is a variance, so Var = nugget
    # relative standard error = sqrt(2 / 200000) = 0.0032
    assert np.var(nugget) == pytest.approx(variance, rel=0.02)


def test_nugget_variance_does_not_depend_on_model_variance():
    nugget = make_generator(0.5, var=20.0).get_nugget((N,))
    # only the nugget part counts: 0.5, not 20 and not 20 + 0.5 = 20.5
    assert np.var(nugget) == pytest.approx(0.5, rel=0.02)


def test_nugget_is_normally_distributed():
    nugget = make_generator(4.0).get_nugget((N,))
    z = nugget / 2.0  # standard deviation = sqrt(4) = 2
    # P(|Z| < 1) = erf(1 / sqrt(2)) = 0.6827
    assert np.mean(np.abs(z) < 1) == pytest.approx(0.6827, abs=0.006)
    # P(|Z| < 2) = erf(2 / sqrt(2)) = 0.9545
    assert np.mean(np.abs(z) < 2) == pytest.approx(0.9545, abs=0.003)
    # third standardized moment of a normal distribution = 0
    assert np.mean(z**3) == pytest.approx(0.0, abs=0.05)
    # fourth standardized moment of a normal distribution = 3
    assert np.mean(z**4) == pytest.approx(3.0, abs=0.15)


def test_nugget_values_are_spatially_uncorrelated():
    nugget = make_generator(1.0).get_nugget((N,))
    # a nugget effect has no correlation between distinct points: rho = 0
    rho = np.corrcoef(nugget[:-1], nugget[1:])[0, 1]
    assert rho == pytest.approx(0.0, abs=0.015)


def test_nugget_follows_updated_model():
    generator = make_generator(1.0)
    generator.update(model=Gaussian(dim=2, var=1.0, len_scale=3.0, nugget=6.0))
    nugget = generator.get_nugget((N,))
    # the updated model has nugget 6, so Var = 6
    assert np.var(nugget) == pytest.approx(6.0, rel=0.02)
