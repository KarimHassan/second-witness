import numpy as np
import pytest
from scipy.stats import arcsine, norm

import gstools as gs
from gstools.transform.field import normal_to_arcsin

MEAN = 3.0
VAR = 4.0  # standard deviation = sqrt(4) = 2

# sum of squares = 4 + 1 + 0.25 + 0 + 0.25 + 1 + 4 = 10.5, population variance = 10.5 / 7 = 1.5
_Z0 = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
# mean 0 and population variance 1.5 / 1.5 = 1
Z = _Z0 / np.sqrt(1.5)
# sample mean 3 and variance 4, so model and sample statistics agree
VALUES = MEAN + 2.0 * Z
POS = np.arange(7.0)


def make_field(values=VALUES, pos=POS, **kwargs):
    model = gs.Gaussian(dim=1, var=VAR, len_scale=1.0)
    fld = gs.field.Field(model, mean=MEAN, **kwargs)
    fld(pos, field=np.array(values, copy=True), post_process=False)
    return fld


def expected_arcsin(z, a, b):
    # arcsine quantile: a + (b - a) * sin^2(pi * p / 2), with p = Phi(z)
    return a + (b - a) * np.sin(np.pi * norm.cdf(z) / 2.0) ** 2


@pytest.mark.parametrize("a, b", [(0.0, 1.0), (-1.0, 1.0), (2.0, 10.0), (-7.0, -3.0)])
def test_explicit_bounds_values(a, b):
    out = np.ravel(normal_to_arcsin(make_field(), a=a, b=b))
    # order preserving: a + (b - a) * sin^2(pi * Phi(z) / 2)
    increasing = expected_arcsin(Z, a, b)
    # order reversing gives the same distribution: same formula with -z
    decreasing = expected_arcsin(-Z, a, b)
    assert np.allclose(out, increasing) or np.allclose(out, decreasing)


def test_median_maps_to_midpoint():
    out = np.ravel(normal_to_arcsin(make_field(), a=2.0, b=10.0))
    # z = 0 -> p = 0.5 -> 2 + 8 * sin^2(pi / 4) = 2 + 8 * 0.5 = 6
    assert out[3] == pytest.approx(6.0)


def test_output_within_bounds():
    out = normal_to_arcsin(make_field(), a=2.0, b=10.0)
    # support of the distribution is [a, b] = [2, 10]
    assert np.all(out >= 2.0)
    assert np.all(out <= 10.0)


def test_output_is_arcsine_distributed():
    n = 20000
    z = norm.ppf((np.arange(n) + 0.5) / n)
    z = z / np.std(z)
    fld = make_field(values=MEAN + 2.0 * z, pos=np.arange(float(n)))
    out = np.sort(np.ravel(normal_to_arcsin(fld, a=2.0, b=10.0)))
    # quantiles of arcsine on [2, 10]: loc = 2, scale = 10 - 2 = 8
    quantiles = arcsine.ppf((np.arange(n) + 0.5) / n, loc=2.0, scale=8.0)
    np.testing.assert_allclose(out, quantiles, atol=1e-2)
    # mean = (2 + 10) / 2 = 6
    assert np.mean(out) == pytest.approx(6.0, abs=1e-2)
    # variance = (10 - 2)^2 / 8 = 8
    assert np.var(out) == pytest.approx(8.0, abs=2e-2)


def test_default_bounds_keep_mean_and_variance():
    out = np.ravel(normal_to_arcsin(make_field()))
    # (a + b) / 2 = 3 and (b - a)^2 / 8 = 4 -> b - a = sqrt(32)
    # a = 3 - sqrt(8), b = 3 + sqrt(8)
    a = MEAN - np.sqrt(8.0)
    b = MEAN + np.sqrt(8.0)
    increasing = expected_arcsin(Z, a, b)
    decreasing = expected_arcsin(-Z, a, b)
    assert np.allclose(out, increasing) or np.allclose(out, decreasing)


def test_store_true_overwrites_field():
    fld = make_field()
    out = normal_to_arcsin(fld, a=0.0, b=1.0)
    np.testing.assert_allclose(fld.field, out)
    assert not np.allclose(fld.field, VALUES)


def test_store_false_leaves_field_unchanged():
    fld = make_field()
    out = normal_to_arcsin(fld, a=0.0, b=1.0, store=False)
    np.testing.assert_allclose(fld.field, VALUES)
    # z = 0 -> 0 + 1 * sin^2(pi / 4) = 0.5
    assert np.ravel(out)[3] == pytest.approx(0.5)


def test_store_under_given_name():
    fld = make_field()
    out = normal_to_arcsin(fld, a=0.0, b=1.0, store="transformed")
    np.testing.assert_allclose(fld["transformed"], out)
    np.testing.assert_allclose(fld.field, VALUES)


def test_field_argument_selects_input():
    fld = make_field()
    # reversed values have the same mean 3 and variance 4
    fld.post_field(VALUES[::-1].copy(), name="other", process=False)
    out = np.ravel(
        normal_to_arcsin(fld, a=0.0, b=1.0, field="other", store=False)
    )
    increasing = expected_arcsin(Z[::-1], 0.0, 1.0)
    decreasing = expected_arcsin(-Z[::-1], 0.0, 1.0)
    assert np.allclose(out, increasing) or np.allclose(out, decreasing)
    np.testing.assert_allclose(fld.field, VALUES)


def test_process_removes_and_restores_trend():
    def trend(x):
        return 10.0 + 2.0 * x

    # stored field = normal values with mean 3 and variance 4, plus trend
    fld = make_field(values=VALUES + trend(POS), trend=trend)
    out = np.ravel(
        normal_to_arcsin(fld, a=0.0, b=1.0, process=True, keep_mean=True)
    )
    # transform(stored - trend) + trend, trend = 10 + 2 * x
    increasing = expected_arcsin(Z, 0.0, 1.0) + 10.0 + 2.0 * POS
    decreasing = expected_arcsin(-Z, 0.0, 1.0) + 10.0 + 2.0 * POS
    assert np.allclose(out, increasing) or np.allclose(out, decreasing)

# NOT SETTLED: the source of the input and default mean and variance, should they come from the Field's model and mean (with or without nugget) or from the sample values?
# NOT SETTLED: the other bound when only one of a or b is given, is it derived from the mean, the variance, or the same default as when both are omitted?
