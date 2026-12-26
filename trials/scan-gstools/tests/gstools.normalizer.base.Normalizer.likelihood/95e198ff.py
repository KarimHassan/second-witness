import numpy as np
import pytest

from gstools.normalizer.base import Normalizer


DATASETS = [
    [0.1, 0.5, 1.3, 2.0, 2.2],
    [-1.5, -0.3, 0.0, 0.4, 1.9],
    [10.0, 10.5, 11.0, 13.0],
]


@pytest.mark.parametrize("data", DATASETS)
def test_likelihood_returns_scalar_float(data):
    result = Normalizer().likelihood(data)
    assert np.ndim(result) == 0
    assert isinstance(result, float)


@pytest.mark.parametrize("data", DATASETS)
def test_likelihood_is_finite_and_positive(data):
    # a likelihood is a product of densities; for small, spread-out samples it is > 0
    result = Normalizer().likelihood(data)
    assert np.isfinite(result)
    assert result > 0


@pytest.mark.parametrize("data", DATASETS)
def test_likelihood_is_exponential_of_loglikelihood(data):
    norm = Normalizer()
    # expected = exp(log-likelihood), by the definition of the log-likelihood
    expected = np.exp(norm.loglikelihood(data))
    assert norm.likelihood(data) == pytest.approx(expected, rel=1e-10, abs=0)


@pytest.mark.parametrize("data", DATASETS)
def test_log_of_likelihood_matches_loglikelihood(data):
    norm = Normalizer()
    # expected = log(likelihood) = loglikelihood
    expected = norm.loglikelihood(data)
    assert np.log(norm.likelihood(data)) == pytest.approx(expected, rel=1e-10)


def test_likelihood_accepts_array_like_inputs():
    data = [0.1, 0.5, 1.3, 2.0, 2.2]
    norm = Normalizer()
    # the same values in any array_like container must give the same likelihood
    expected = norm.likelihood(np.array(data))
    assert norm.likelihood(data) == pytest.approx(expected, rel=1e-12, abs=0)
    assert norm.likelihood(tuple(data)) == pytest.approx(expected, rel=1e-12, abs=0)


def test_likelihood_does_not_depend_on_sample_order():
    norm = Normalizer()
    # reordering a sample does not change the product of its densities
    expected = norm.likelihood([0.1, 0.5, 1.3, 2.0, 2.2])
    result = norm.likelihood([2.0, 0.1, 2.2, 1.3, 0.5])
    assert result == pytest.approx(expected, rel=1e-12, abs=0)


def test_likelihood_uses_current_parameters_without_refitting():
    norm = Normalizer()
    data = [0.1, 0.5, 1.3, 2.0, 2.2]
    # evaluating other data must not change the result for the first data
    expected = norm.likelihood(data)
    norm.likelihood([10.0, 10.5, 11.0, 13.0])
    assert norm.likelihood(data) == pytest.approx(expected, rel=1e-12, abs=0)


# LOOKS WRONG: `data` of likelihood is described as "Input data to fit the transformation to", I would expect "data to evaluate the likelihood for", because the method uses the current parameters and fitting is done by `fit`.

# NOT SETTLED: No likelihood formula is given, so no absolute value is tested; are the mean and variance of the normalized data estimated from the data or fixed (e.g. 0 and 1), and are constant terms and the derivative (Jacobian) factor included?
