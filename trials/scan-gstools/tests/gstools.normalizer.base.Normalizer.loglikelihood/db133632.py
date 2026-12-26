import numpy as np
import pytest

from gstools.normalizer.base import Normalizer


DATA = [1.0, 2.0, 3.0, 4.0, 5.0]


@pytest.mark.parametrize(
    "data",
    [
        DATA,
        [0.3, 0.7, 1.9, 2.2],
        [-2.0, -0.5, 0.1, 1.4, 3.0, 3.1],
    ],
)
def test_loglikelihood_returns_finite_float(data):
    result = Normalizer().loglikelihood(np.array(data))
    # documented return type is float
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_loglikelihood_accepts_array_like():
    norm = Normalizer()
    expected = norm.loglikelihood(np.array(DATA))
    # a list and a tuple hold the same values as the array
    assert norm.loglikelihood(DATA) == pytest.approx(expected)
    assert norm.loglikelihood(tuple(DATA)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "data",
    [DATA, [0.3, 0.7, 1.9, 2.2], [-2.0, -0.5, 0.1, 1.4, 3.0, 3.1]],
)
def test_loglikelihood_is_log_of_likelihood(data):
    norm = Normalizer()
    # log-likelihood = ln(likelihood), by definition
    expected = np.log(norm.likelihood(data))
    assert norm.loglikelihood(data) == pytest.approx(expected)


def test_loglikelihood_does_not_depend_on_sample_order():
    norm = Normalizer()
    # the same sample [1, 2, 3, 4, 5], reordered, has the same likelihood
    expected = norm.loglikelihood(DATA)
    assert norm.loglikelihood([4.0, 1.0, 5.0, 3.0, 2.0]) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "data",
    [DATA, [0.3, 0.7, 1.9, 2.2], [-2.0, -0.5, 0.1, 1.4, 3.0, 3.1]],
)
def test_loglikelihood_does_not_exceed_best_normal_fit(data):
    norm = Normalizer()
    values = np.asarray(norm.normalize(data), dtype=float)
    factor = np.asarray(norm.derivative(data), dtype=float) * np.ones(
        values.shape
    )
    # target PDF = normal PDF(normalize(x)) * derivative(x).
    # Over all means and variances, the normal log-likelihood is at most
    # -n/2 * (ln(2 pi var) + 1), with var = mean((y - mean(y))**2).
    # If y = [1, 2, 3, 4, 5]: var = (4+1+0+1+4)/5 = 2,
    # bound = -2.5 * (ln(4 pi) + 1) = -2.5 * 3.531024 = -8.82756
    bound = -0.5 * values.size * (np.log(2 * np.pi * np.var(values)) + 1)
    bound += np.sum(np.log(factor))
    assert norm.loglikelihood(data) <= bound + 1e-9


def test_loglikelihood_does_not_modify_input():
    data = np.array(DATA)
    Normalizer().loglikelihood(data)
    # input must still be [1, 2, 3, 4, 5]
    np.testing.assert_array_equal(data, np.array(DATA))


def test_loglikelihood_uses_current_state_without_refitting():
    norm = Normalizer()
    first = norm.loglikelihood(DATA)
    norm.loglikelihood([10.0, 20.0, 70.0])
    # "with current parameters": evaluating other data changes nothing
    assert norm.loglikelihood(DATA) == pytest.approx(first)


# LOOKS WRONG: `loglikelihood` describes `data` as "Input data to fit the transformation to", I would expect "data whose log-likelihood is evaluated", because the method is stated to use the current parameters rather than fit them.

# NOT SETTLED: No formula is given: are the normal distribution's mean and variance fixed or estimated from the transformed data (and with which divisor), and are the constant terms such as ln(2 pi) included?
