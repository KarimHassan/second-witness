import numpy as np
import pytest

import gstools as gs
from gstools.field.cond_srf import CondSRF

SHAPES = [(7,), (4, 5), (3, 4, 2)]


def make_cond_srf(nugget):
    model = gs.Gaussian(dim=2, var=2.0, len_scale=1.5, nugget=nugget)
    krige = gs.krige.Ordinary(
        model,
        cond_pos=([0.0, 1.0, 2.5], [0.0, 2.0, 1.0]),
        cond_val=[1.0, -0.5, 0.7],
    )
    return CondSRF(krige, seed=19937)


def make_krige_var(shape):
    # positive values below the model variance of 2.0
    return np.linspace(0.1, 1.9, int(np.prod(shape))).reshape(shape)


@pytest.mark.parametrize("nugget_value", [0.0, 0.5])
@pytest.mark.parametrize("shape", SHAPES)
def test_returns_two_values_of_documented_types(nugget_value, shape):
    result = make_cond_srf(nugget_value).get_scaling(
        make_krige_var(shape), shape
    )
    assert len(result) == 2  # (var_scale, nugget)
    var_scale, nugget = result
    assert isinstance(var_scale, np.ndarray)
    assert isinstance(nugget, (np.ndarray, int, np.integer))


@pytest.mark.parametrize("nugget_value", [0.0, 0.5])
@pytest.mark.parametrize("shape", SHAPES)
def test_results_can_be_applied_to_field_of_given_shape(nugget_value, shape):
    var_scale, nugget = make_cond_srf(nugget_value).get_scaling(
        make_krige_var(shape), shape
    )
    field = np.ones(shape)
    # scaling a field and adding the nugget must keep the field shape
    result = var_scale * field + nugget
    assert result.shape == shape
    assert np.all(np.isfinite(result))
    assert np.isrealobj(result)


@pytest.mark.parametrize("shape", SHAPES)
def test_model_without_nugget_adds_nothing(shape):
    _, nugget = make_cond_srf(0.0).get_scaling(make_krige_var(shape), shape)
    # model nugget = 0, so the nugget to be added = 0
    np.testing.assert_allclose(nugget, 0.0)


@pytest.mark.parametrize("nugget_value", [0.0, 0.5])
def test_equal_kriging_variances_give_equal_scaling(nugget_value):
    shape = (4, 5)
    var_scale, _ = make_cond_srf(nugget_value).get_scaling(
        np.full(shape, 1.2), shape
    )
    values = np.broadcast_to(var_scale, shape)
    # same kriging variance and same model everywhere -> one common factor
    np.testing.assert_allclose(values, values.flat[0])


# NOT SETTLED: no formula is given for var_scale: is it a ratio of variances or of standard deviations, relative to the model variance or the sill, and how does the model nugget enter it?
# NOT SETTLED: no definition is given for the returned nugget: is it a random noise realization or a variance/amplitude, and how does it depend on krige_var and the model nugget?
