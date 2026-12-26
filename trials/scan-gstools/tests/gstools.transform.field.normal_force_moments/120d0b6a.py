import numpy as np
import pytest
import gstools as gs

from gstools.transform.field import normal_force_moments

# Targets are the moments of the Field itself: mean = 3, model variance = 4.
# The nugget is zero, so model variance and sill are the same number.
MEAN = 3.0
VAR = 4.0
N = 2000
# Population and sample variance differ by 1/N = 5e-4, so both pass this.
VAR_RTOL = 1e-3


def make_pos():
    rng = np.random.RandomState(1234)
    return rng.uniform(0, 100, N), rng.uniform(0, 100, N)


def make_srf(**kwargs):
    model = gs.Gaussian(dim=2, var=VAR, len_scale=10)
    srf = gs.SRF(model, **kwargs)
    srf(make_pos(), seed=20170519)
    return srf


def trend(x, y):
    return 0.1 * x - 0.05 * y


def assert_moments(values):
    # expected mean = 3 (the Field's mean)
    assert np.mean(values) == pytest.approx(MEAN, abs=1e-8)
    # expected variance = 4 (the model's variance)
    assert np.var(values) == pytest.approx(VAR, rel=VAR_RTOL)


def test_returns_array_with_forced_moments():
    srf = make_srf(mean=MEAN)
    out = normal_force_moments(srf)
    assert isinstance(out, np.ndarray)
    assert out.shape == (N,)
    assert_moments(out)


def test_transformation_keeps_normal_shape():
    srf = make_srf(mean=MEAN)
    original = np.array(srf["field"], copy=True)
    out = normal_force_moments(srf, store=False)
    # A normal field stays normal under an increasing linear map,
    # whose correlation with the input is 1.
    assert np.corrcoef(original, out)[0, 1] == pytest.approx(1.0, abs=1e-10)


def test_applying_twice_changes_nothing():
    srf = make_srf(mean=MEAN)
    first = np.array(normal_force_moments(srf), copy=True)
    second = normal_force_moments(srf)
    # moments are already 3 and 4, so there is nothing left to change
    np.testing.assert_allclose(second, first, rtol=1e-10, atol=1e-10)


def test_store_true_overwrites_field():
    srf = make_srf(mean=MEAN)
    out = normal_force_moments(srf, store=True)
    np.testing.assert_allclose(srf["field"], out)
    assert_moments(srf["field"])


def test_store_false_leaves_field_unchanged():
    srf = make_srf(mean=MEAN)
    original = np.array(srf["field"], copy=True)
    out = normal_force_moments(srf, store=False)
    np.testing.assert_array_equal(srf["field"], original)
    assert_moments(out)


def test_store_under_given_name():
    srf = make_srf(mean=MEAN)
    original = np.array(srf["field"], copy=True)
    out = normal_force_moments(srf, store="forced")
    np.testing.assert_array_equal(srf["field"], original)
    np.testing.assert_allclose(srf["forced"], out)
    assert_moments(srf["forced"])


def test_field_argument_selects_input():
    srf = make_srf(mean=MEAN)
    srf(make_pos(), seed=42, store="other")
    default = np.array(srf["field"], copy=True)
    other = np.array(srf["other"], copy=True)
    out = normal_force_moments(srf, field="other", store=False)
    assert_moments(out)
    assert np.corrcoef(other, out)[0, 1] == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_array_equal(srf["field"], default)
    np.testing.assert_array_equal(srf["other"], other)


@pytest.mark.parametrize("keep_mean", [True, False])
def test_process_removes_and_restores_trend_and_mean(keep_mean):
    srf = make_srf(mean=MEAN, trend=trend)
    x, y = make_pos()
    out = normal_force_moments(
        srf, store=False, process=True, keep_mean=keep_mean
    )
    # output = trend + (normal field with mean 3 and variance 4)
    assert_moments(out - trend(x, y))


@pytest.mark.parametrize("keep_mean", [True, False])
def test_process_uses_normalizer(keep_mean):
    srf = make_srf(mean=MEAN, normalizer=gs.normalizer.LogNormal)
    out = normal_force_moments(
        srf, store=False, process=True, keep_mean=keep_mean
    )
    assert np.all(out > 0)
    # output = exp(normal field), so log(output) has mean 3 and variance 4
    assert_moments(np.log(out))


# NOT SETTLED: the target variance is not stated; with a non-zero nugget, should it be the model variance or the sill (variance plus nugget)?
# NOT SETTLED: the variance estimator is not stated; should the forced variance use the population (ddof=0) or sample (ddof=1) definition?
