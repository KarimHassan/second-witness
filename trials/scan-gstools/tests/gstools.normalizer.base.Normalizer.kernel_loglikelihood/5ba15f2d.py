import numpy as np
import pytest

from gstools.normalizer.base import Normalizer

DATA = np.array([0.3, 1.1, 1.9, 2.4, 3.8, 5.2])
OTHER = np.array([10.0, 10.5, 12.0, 15.0, 21.0, 30.0])


def test_returns_finite_float_scalar():
    result = Normalizer().kernel_loglikelihood(DATA)
    assert np.ndim(result) == 0
    assert isinstance(float(result), float)
    assert np.isfinite(result)


def test_accepts_array_like_list():
    norm = Normalizer()
    # a list and an array hold the same data, so the value must be the same
    expected = norm.kernel_loglikelihood(DATA)
    assert norm.kernel_loglikelihood(DATA.tolist()) == pytest.approx(expected)


def test_independent_of_sample_order():
    norm = Normalizer()
    # a likelihood of a sample is a product over its points: order is irrelevant
    expected = norm.kernel_loglikelihood(DATA)
    shuffled = DATA[[3, 0, 5, 1, 4, 2]]
    assert norm.kernel_loglikelihood(shuffled) == pytest.approx(expected)


def test_does_not_modify_input():
    data = DATA.copy()
    Normalizer().kernel_loglikelihood(data)
    np.testing.assert_array_equal(data, DATA)


def test_repeated_evaluation_uses_same_current_parameters():
    norm = Normalizer()
    first = norm.kernel_loglikelihood(DATA)
    norm.kernel_loglikelihood(OTHER)
    # evaluation is not fitting: (value after other call) == (first value)
    assert norm.kernel_loglikelihood(DATA) == pytest.approx(first)


def test_differs_from_loglikelihood_only_by_additive_constant():
    norm = Normalizer()
    # loglikelihood = kernel + C, with C constant for a fixed sample size,
    # so (loglik - kernel)(DATA) == (loglik - kernel)(OTHER), both of size 6
    diff_data = norm.loglikelihood(DATA) - norm.kernel_loglikelihood(DATA)
    diff_other = norm.loglikelihood(OTHER) - norm.kernel_loglikelihood(OTHER)
    assert diff_data == pytest.approx(diff_other)


def test_ranks_datasets_like_loglikelihood():
    norm = Normalizer()
    # C cancels: kernel(DATA) - kernel(OTHER) == loglik(DATA) - loglik(OTHER)
    kernel_diff = norm.kernel_loglikelihood(DATA) - norm.kernel_loglikelihood(
        OTHER
    )
    full_diff = norm.loglikelihood(DATA) - norm.loglikelihood(OTHER)
    assert kernel_diff == pytest.approx(full_diff)


# LOOKS WRONG: `data` is described as "Input data to fit the transformation to", I would expect "data to evaluate the likelihood for", because the method uses the current parameters and is not documented to fit anything.

# NOT SETTLED: No formula is given for the kernel log-likelihood, so its value is untested; are the normal mean and variance fixed or estimated from the transformed data (divisor n or n-1), and exactly which additive constants are dropped?
