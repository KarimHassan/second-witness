import numpy as np
import pytest

import gstools as gs
from gstools.krige.base import Krige


def make_model(var=2.0, len_scale=2.0, nugget=0.0):
    return gs.Exponential(dim=1, var=var, len_scale=len_scale, nugget=nugget)


def make_krige(**kwargs):
    model = kwargs.pop("model", make_model())
    return Krige(model, [[0.0, 1.0, 3.0]], [1.0, 4.0, 2.0], **kwargs)


def predict(krige, x):
    field, _ = krige([np.asarray(x, dtype=float)])
    return np.asarray(field)


def test_new_conditions_replace_old_ones():
    krige = make_krige()
    krige.set_condition([[5.0, 7.0]], [10.0, 20.0])
    assert krige.cond_no == 2  # two new points
    np.testing.assert_allclose(np.ravel(krige.cond_pos), [5.0, 7.0])
    np.testing.assert_allclose(krige.cond_val, [10.0, 20.0])
    # exact data without nugget is reproduced at the new points
    np.testing.assert_allclose(predict(krige, [5.0, 7.0]), [10.0, 20.0])


def test_nan_values_are_ignored_with_their_positions():
    krige = make_krige()
    krige.set_condition([[0.0, 1.0, 2.0, 3.0]], [1.0, np.nan, 5.0, np.nan])
    assert krige.cond_no == 2  # 4 values - 2 nan
    np.testing.assert_allclose(np.ravel(krige.cond_pos), [0.0, 2.0])
    np.testing.assert_allclose(krige.cond_val, [1.0, 5.0])
    np.testing.assert_allclose(predict(krige, [0.0, 2.0]), [1.0, 5.0])


def test_only_values_given_keeps_positions():
    krige = make_krige()
    krige.set_condition(cond_val=[7.0, 8.0, 9.0])
    np.testing.assert_allclose(np.ravel(krige.cond_pos), [0.0, 1.0, 3.0])
    np.testing.assert_allclose(predict(krige, [0.0, 1.0, 3.0]), [7.0, 8.0, 9.0])


def test_only_positions_given_keeps_values():
    krige = make_krige()
    krige.set_condition(cond_pos=[[10.0, 12.0, 15.0]])
    np.testing.assert_allclose(krige.cond_val, [1.0, 4.0, 2.0])
    np.testing.assert_allclose(predict(krige, [10.0, 12.0, 15.0]), [1.0, 4.0, 2.0])


def test_single_condition_ordinary_kriging_returns_its_value():
    krige = make_krige()
    krige.set_condition([[2.0]], [6.0])
    # one weight, which must sum to 1, so the estimate is 1 * 6 = 6 everywhere
    np.testing.assert_allclose(predict(krige, [0.0, 2.0, 9.0]), [6.0, 6.0, 6.0])


def test_call_without_arguments_updates_after_model_change():
    krige = make_krige()
    krige.model.len_scale = 0.5
    krige.model.var = 3.0
    krige.set_condition()
    fresh = make_krige(model=make_model(var=3.0, len_scale=0.5))
    x = [0.4, 2.0, 5.0]
    field, var = krige([np.array(x)])
    fresh_field, fresh_var = fresh([np.array(x)])
    np.testing.assert_allclose(field, fresh_field)
    np.testing.assert_allclose(var, fresh_var)
    np.testing.assert_allclose(krige.cond_val, [1.0, 4.0, 2.0])


@pytest.mark.parametrize("cond_err", ["nugget", 0.5])
def test_measurement_error_smooths_simple_kriging(cond_err):
    model = make_model(var=2.0, nugget=0.5)
    krige = Krige(model, [[0.0]], [1.0], unbiased=False)
    krige.set_condition([[0.0]], [5.0], cond_err=cond_err)
    # weight = C(h) / (var + err) = C(h) / (2 + 0.5)
    # estimate = C(h) / 2.5 * 5 = 2 * C(h); at h=0: 2 * 2 = 4
    expected = [4.0, 2.0 * model.covariance(1.0)]
    np.testing.assert_allclose(predict(krige, [0.0, 1.0]), expected)


def test_scalar_cond_err_applies_to_all_points():
    krige = make_krige(model=make_model(nugget=0.5))
    krige.set_condition(cond_err=0.2)
    np.testing.assert_allclose(
        np.broadcast_to(krige.cond_err, 3), [0.2, 0.2, 0.2]
    )


def test_individual_cond_err_is_stored():
    krige = make_krige(model=make_model(nugget=0.5))
    krige.set_condition(cond_err=[0.1, 0.2, 0.3])
    np.testing.assert_allclose(krige.cond_err, [0.1, 0.2, 0.3])


def test_exact_rejects_numeric_cond_err():
    krige = make_krige(model=make_model(nugget=0.5), exact=True)
    with pytest.raises(Exception):
        krige.set_condition(cond_err=0.2)


def test_exact_with_nugget_reproduces_new_values():
    krige = make_krige(model=make_model(nugget=0.5), exact=True)
    krige.set_condition(cond_val=[3.0, -1.0, 2.0], cond_err="nugget")
    np.testing.assert_allclose(predict(krige, [0.0, 1.0, 3.0]), [3.0, -1.0, 2.0])


def test_ext_drift_is_updated_and_kept_when_none():
    krige = make_krige(ext_drift=[0.0, 1.0, 5.0])
    krige.set_condition(ext_drift=[2.0, 3.0, 7.0])
    np.testing.assert_allclose(np.ravel(krige.cond_ext_drift), [2.0, 3.0, 7.0])
    krige.set_condition(cond_val=[5.0, 6.0, 7.0])
    np.testing.assert_allclose(np.ravel(krige.cond_ext_drift), [2.0, 3.0, 7.0])
    assert krige.ext_drift_no == 1


def test_multiple_ext_drifts_use_first_dimension_as_drift_index():
    drift = np.array([[0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 4.0, 2.0]])
    krige = make_krige(ext_drift=drift[:, :3])
    krige.set_condition([[0.0, 1.0, 3.0, 4.0]], [1.0, 2.0, 0.0, 5.0], drift)
    assert krige.ext_drift_no == 2
    np.testing.assert_allclose(krige.cond_ext_drift, drift)


def test_fit_normalizer_fits_to_conditioning_data():
    values = np.array([0.5, 0.7, 1.0, 1.2, 2.0, 3.5, 8.0, 20.0])
    pos = [np.arange(8.0)]
    krige = Krige(make_model(), pos, values, normalizer=gs.normalizer.BoxCox())
    krige.set_condition(pos, values, fit_normalizer=True)
    expected = gs.normalizer.BoxCox(data=values).lmbda  # fit on the same data
    assert krige.normalizer.lmbda == pytest.approx(expected, rel=1e-4)
    np.testing.assert_allclose(krige.cond_val, values)


def test_normalizer_is_not_fitted_by_default():
    krige = make_krige(normalizer=gs.normalizer.BoxCox(lmbda=0.7))
    krige.set_condition(cond_val=[1.0, 2.0, 9.0])
    assert krige.normalizer.lmbda == pytest.approx(0.7)


def test_fit_variogram_sets_sill_to_data_variance():
    rng = np.random.default_rng(1234)
    pos = rng.uniform(0.0, 50.0, (2, 200))
    values = np.sin(pos[0] / 5.0) + np.cos(pos[1] / 7.0)
    model = gs.Exponential(dim=2, var=10.0, len_scale=3.0)
    krige = Krige(model, pos, values)
    krige.set_condition(fit_variogram=True)
    # either variance estimator is accepted: sum((z - mean)^2) / n or / (n - 1)
    assert any(
        np.isclose(krige.model.sill, np.var(values, ddof=d), rtol=1e-4)
        for d in (0, 1)
    )


def test_fit_variogram_raises_for_spatio_temporal_latlon_model():
    model = gs.Exponential(latlon=True, temporal=True, len_scale=10.0)
    pos = [[0.0, 10.0, 20.0], [0.0, 15.0, 30.0], [0.0, 1.0, 2.0]]
    krige = Krige(model, pos, [1.0, 2.0, 3.0])
    with pytest.raises(Exception):
        krige.set_condition(fit_variogram=True)


# LOOKS WRONG: `cond_mean` is documented as "Trend at the conditions", same as `cond_trend`, I would expect it to describe the mean at the conditions, because the class treats `mean` and `trend` as separate inputs.

# NOT SETTLED: `cond_err` must be <= nugget, but when it is smaller, does the remaining nugget (nugget - cond_err) still enter the kriging matrix diagonal and the target covariance?
# NOT SETTLED: `fit_variogram` sets the sill to the "data variance", but is that with ddof=0 or ddof=1, and is it taken from the raw or the detrended and normalized values?
