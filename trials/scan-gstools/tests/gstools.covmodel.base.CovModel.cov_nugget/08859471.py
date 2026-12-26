import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exponential(CovModel):
    """Minimal user-defined model with correlation exp(-h)."""

    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float))


class Gaussian(CovModel):
    """Minimal user-defined model with correlation exp(-h^2)."""

    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float) ** 2)


def make_model(**kwargs):
    params = {"dim": 3, "var": 2.0, "len_scale": 4.0, "nugget": 0.5, "rescale": 1.0}
    params.update(kwargs)
    return Exponential(**params)


def test_zero_distance_includes_nugget():
    model = make_model()
    # var + nugget = 2.0 + 0.5 = 2.5
    np.testing.assert_allclose(model.cov_nugget(np.array([0.0])), [2.5])


def test_scalar_zero_distance():
    model = make_model()
    # var + nugget = 2.0 + 0.5 = 2.5
    assert np.squeeze(model.cov_nugget(0.0)) == pytest.approx(2.5)


def test_scalar_positive_distance():
    model = make_model()
    # var * exp(-r / len_scale) = 2 * exp(-4 / 4) = 2 * exp(-1)
    assert np.squeeze(model.cov_nugget(4.0)) == pytest.approx(2.0 * np.exp(-1.0))


def test_positive_distances_exclude_nugget():
    model = make_model()
    r = np.array([1.0, 4.0, 8.0])
    # 2 * exp(-1/4), 2 * exp(-4/4), 2 * exp(-8/4)
    expected = [2.0 * np.exp(-0.25), 2.0 * np.exp(-1.0), 2.0 * np.exp(-2.0)]
    np.testing.assert_allclose(model.cov_nugget(r), expected)


def test_small_positive_distance_has_no_nugget():
    model = make_model()
    # 2 * exp(-0.001 / 4) = 2 * exp(-0.00025), about 1.9995 and not 2.5
    np.testing.assert_allclose(
        model.cov_nugget(np.array([0.001])), [2.0 * np.exp(-0.00025)]
    )


def test_mixed_zero_and_positive_unordered():
    model = make_model()
    r = np.array([4.0, 0.0, 8.0, 0.0])
    # 2*exp(-1), 2+0.5, 2*exp(-2), 2+0.5
    expected = [2.0 * np.exp(-1.0), 2.5, 2.0 * np.exp(-2.0), 2.5]
    np.testing.assert_allclose(model.cov_nugget(r), expected)


def test_two_dimensional_input_keeps_shape():
    model = make_model()
    r = np.array([[0.0, 4.0], [8.0, 0.0]])
    # zeros: 2+0.5 = 2.5; r=4: 2*exp(-1); r=8: 2*exp(-2)
    expected = np.array([[2.5, 2.0 * np.exp(-1.0)], [2.0 * np.exp(-2.0), 2.5]])
    result = model.cov_nugget(r)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected)


def test_integer_input_is_not_truncated():
    model = make_model()
    r = np.array([0, 4, 8])
    # 2+0.5 = 2.5, 2*exp(-1), 2*exp(-2)
    expected = [2.5, 2.0 * np.exp(-1.0), 2.0 * np.exp(-2.0)]
    np.testing.assert_allclose(model.cov_nugget(r), expected)


def test_input_is_not_modified():
    model = make_model()
    r = np.array([0.0, 4.0, 8.0])
    original = r.copy()
    model.cov_nugget(r)
    np.testing.assert_array_equal(r, original)


def test_zero_nugget():
    model = make_model(nugget=0.0)
    r = np.array([0.0, 4.0])
    # r=0: 2+0 = 2; r=4: 2*exp(-1)
    np.testing.assert_allclose(model.cov_nugget(r), [2.0, 2.0 * np.exp(-1.0)])


def test_rescale_divides_length_scale():
    model = make_model(rescale=2.0)
    r = np.array([0.0, 4.0])
    # rescaled length = 4/2 = 2; r=0: 2.5; r=4: 2*exp(-4/2) = 2*exp(-2)
    np.testing.assert_allclose(model.cov_nugget(r), [2.5, 2.0 * np.exp(-2.0)])


def test_other_correlation_function():
    model = Gaussian(dim=2, var=3.0, len_scale=2.0, nugget=1.0, rescale=1.0)
    r = np.array([0.0, 1.0, 4.0])
    # r=0: 3+1 = 4; r=1: 3*exp(-(1/2)^2); r=4: 3*exp(-(4/2)^2)
    expected = [4.0, 3.0 * np.exp(-0.25), 3.0 * np.exp(-4.0)]
    np.testing.assert_allclose(model.cov_nugget(r), expected)


def test_isotropic_ignores_anisotropy_and_rotation():
    model = make_model(anis=[0.5, 0.25], angles=[0.3, 0.2, 0.1])
    r = np.array([0.0, 4.0])
    # main length scale stays 4: r=0: 2.5; r=4: 2*exp(-1)
    np.testing.assert_allclose(model.cov_nugget(r), [2.5, 2.0 * np.exp(-1.0)])


def test_updated_parameters_are_used():
    model = make_model()
    model.var = 3.0
    model.nugget = 1.0
    model.len_scale = 2.0
    r = np.array([0.0, 4.0])
    # r=0: 3+1 = 4; r=4: 3*exp(-4/2) = 3*exp(-2)
    np.testing.assert_allclose(model.cov_nugget(r), [4.0, 3.0 * np.exp(-2.0)])


def test_complements_vario_nugget():
    model = make_model()
    r = np.array([0.0, 1.0, 4.0, 20.0])
    # covariance + variogram = sill = var + nugget = 2 + 0.5 = 2.5
    total = model.cov_nugget(r) + model.vario_nugget(r)
    np.testing.assert_allclose(total, np.full(4, 2.5))


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget.", I would expect "Bounds for the anisotropy ratios.", because `nugget_bounds` already covers the nugget.

# NOT SETTLED: For latlon=True, is `r` in `cov_nugget` the chordal distance 2*sin(alpha/2) or the great-circle distance, and is it scaled by `geo_scale`?
