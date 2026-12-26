import math

import gstools as gs
import numpy as np
import pytest
from gstools.transform.field import normal_to_uquad

# The input values have sample mean m and population variance equal to the
# model variance, so model-based and sample-based moments agree.
# sum(z) = 0, sum(z**2) = 4 + 1 + 1 + 1 + 1 + 4 = 12, 12 / 12 values = 1
Z = np.array([-2, -1, -1, 0, 0, 0, 0, 0, 0, 1, 1, 2], dtype=float)
POS = np.arange(12, dtype=float)
MEAN = 3.0
VAR = 4.0


def make_field(values=None, mean=MEAN, var=VAR, name="field", **kwargs):
    fld = gs.field.Field(gs.Gaussian(dim=1, var=var), mean=mean, **kwargs)
    fld.set_pos([POS], "unstructured")
    if values is None:
        values = mean + math.sqrt(var) * Z
    fld.post_field(np.array(values, dtype=float), name=name, process=False)
    return fld


def unit_uquad():
    # U-quadratic CDF on [-1, 1]: F(x) = (x**3 + 1) / 2
    # F(x) = Phi(z)  =>  x = cbrt(2 * Phi(z) - 1) = cbrt(erf(z / sqrt(2)))
    return np.cbrt([math.erf(z / math.sqrt(2)) for z in Z])


def expected(a, b):
    # x = (a + b) / 2 + (b - a) / 2 * unit quantile
    return (a + b) / 2 + (b - a) / 2 * unit_uquad()


@pytest.mark.parametrize(
    "a, b",
    [
        (0.0, 1.0),  # 0.5 + 0.5 * u
        (-1.0, 1.0),  # 0 + 1 * u
        (2.0, 10.0),  # 6 + 4 * u
        (-7.0, -3.0),  # -5 + 2 * u
    ],
)
def test_explicit_bounds_quantiles(a, b):
    result = normal_to_uquad(make_field(), a=a, b=b)
    np.testing.assert_allclose(result, expected(a, b), atol=1e-10)


def test_known_values():
    result = normal_to_uquad(make_field(), a=-1.0, b=1.0)
    # erf(1 / sqrt(2)) = 0.6826894921, cube root = 0.880
    # erf(2 / sqrt(2)) = 0.9544997361, cube root = 0.985
    u1 = 0.6826894921370859 ** (1 / 3)
    u2 = 0.9544997361036416 ** (1 / 3)
    want = [-u2, -u1, -u1, 0, 0, 0, 0, 0, 0, u1, u1, u2]
    np.testing.assert_allclose(result, want, atol=1e-10)


def test_default_bounds_keep_mean_and_variance():
    # var = 3 / 20 * (b - a)**2  =>  half width = sqrt(5 / 3 * var)
    # mean 3, var 4: a = 3 - sqrt(20 / 3), b = 3 + sqrt(20 / 3)
    half = math.sqrt(20.0 / 3.0)
    result = normal_to_uquad(make_field())
    np.testing.assert_allclose(
        result, expected(3.0 - half, 3.0 + half), atol=1e-10
    )


def test_distribution_of_large_normal_sample():
    n = 20001
    pos = np.arange(n, dtype=float)
    rng = np.random.default_rng(1234)
    values = rng.standard_normal(n)
    values = (values - values.mean()) / values.std()
    fld = gs.field.Field(gs.Gaussian(dim=1, var=1.0), mean=0.0)
    fld.set_pos([pos], "unstructured")
    fld.post_field(values, process=False)
    result = normal_to_uquad(fld, a=1.0, b=5.0)
    assert result.min() >= 1.0
    assert result.max() <= 5.0
    # mean = (1 + 5) / 2 = 3
    assert result.mean() == pytest.approx(3.0, abs=0.05)
    # var = 3 / 20 * (5 - 1)**2 = 2.4
    assert result.var() == pytest.approx(2.4, abs=0.06)
    # F(2) = ((2 - 3)**3 + 2**3) / (2 * 2**3) = 7 / 16
    assert np.mean(result <= 2.0) == pytest.approx(7 / 16, abs=0.02)


def test_store_true_overwrites_field():
    fld = make_field()
    result = normal_to_uquad(fld, a=0.0, b=1.0)
    np.testing.assert_allclose(fld.field, expected(0.0, 1.0), atol=1e-10)
    np.testing.assert_allclose(result, fld.field)


def test_store_false_leaves_field_unchanged():
    fld = make_field()
    before = fld.field.copy()
    result = normal_to_uquad(fld, a=0.0, b=1.0, store=False)
    np.testing.assert_allclose(result, expected(0.0, 1.0), atol=1e-10)
    np.testing.assert_array_equal(fld.field, before)


def test_store_under_given_name():
    fld = make_field()
    before = fld.field.copy()
    result = normal_to_uquad(fld, a=0.0, b=1.0, store="uquad")
    np.testing.assert_allclose(fld["uquad"], expected(0.0, 1.0), atol=1e-10)
    np.testing.assert_allclose(result, fld["uquad"])
    np.testing.assert_array_equal(fld.field, before)


def test_named_input_field():
    fld = make_field(name="other")
    result = normal_to_uquad(fld, a=0.0, b=1.0, field="other")
    np.testing.assert_allclose(result, expected(0.0, 1.0), atol=1e-10)
    np.testing.assert_allclose(fld["other"], result)


def test_process_keeps_mean():
    half = math.sqrt(20.0 / 3.0)  # sqrt(5 / 3 * 4)
    result = normal_to_uquad(make_field(), process=True, keep_mean=True)
    np.testing.assert_allclose(
        result, expected(3.0 - half, 3.0 + half), atol=1e-10
    )


def test_process_removes_and_restores_trend():
    def trend(x):
        return 0.5 * x

    values = trend(POS) + MEAN + 2.0 * Z  # sqrt(var) = 2
    fld = make_field(values=values, trend=trend)
    half = math.sqrt(20.0 / 3.0)  # sqrt(5 / 3 * 4)
    result = normal_to_uquad(fld, process=True)
    # transformed detrended values plus the trend 0.5 * x
    want = expected(3.0 - half, 3.0 + half) + 0.5 * POS
    np.testing.assert_allclose(result, want, atol=1e-10)


# NOT SETTLED: the input normal distribution's mean and variance are not defined; should they come from the Field (fld.mean and model variance, with or without nugget) or from the sample values?
# NOT SETTLED: with process=True and keep_mean=False, is the mean left out of the returned field, or only removed during the transformation and added back afterwards?
