import numpy as np
import pytest

from gstools.mps import TrainingImage
from gstools.mps.model import MPSModel


def _make_ti(shape):
    # categorical pattern with values 0, 1, 2
    return TrainingImage(np.indices(shape).sum(axis=0) % 3.0)


def _model(shape=(20, 20), **kwargs):
    return MPSModel(_make_ti(shape), **kwargs)


def test_scale_default_is_none():
    # documented: default None (no dilation)
    assert _model().scale is None


def test_scale_explicit_none():
    assert _model(scale=None).scale is None


@pytest.mark.parametrize("value", [0.25, 1.0, 2.0, 3])
def test_scale_scalar_returned(value):
    result = _model(scale=value).scale
    # a scalar spec stays a scalar with the same value
    assert np.ndim(result) == 0
    assert float(result) == float(value)


@pytest.mark.parametrize(
    "shape, value",
    [
        ((20, 20), [2.0, 0.5]),  # one factor per dimension, 2-D
        ((8, 8, 8), [2.0, 0.5, 1.5]),  # one factor per dimension, 3-D
    ],
)
def test_scale_vector_returned_in_given_order(shape, value):
    result = _model(shape, scale=value).scale
    # the spec is returned: same length, same values, same order
    assert np.shape(result) == (len(shape),)
    np.testing.assert_allclose(result, value)


def test_scale_per_node_array_returned():
    # 5 * 6 = 30 strictly positive factors from 0.5 to 2.0
    value = np.linspace(0.5, 2.0, 30).reshape(5, 6)
    result = _model(scale=value.copy()).scale
    assert np.shape(result) == (5, 6)
    np.testing.assert_allclose(result, value)


def test_scale_callable_returned():
    def func(x, y):
        return np.ones_like(x, dtype=float) * 2.0

    assert _model(scale=func).scale is func


def test_scale_allowed_on_1d_ti():
    # only rotation is documented as forbidden on a 1-D TI
    result = _model((50,), scale=2.0).scale
    assert float(result) == 2.0


def test_scale_can_be_set_later():
    model = _model()
    model.scale = 2.0
    assert float(model.scale) == 2.0
    model.scale = [0.5, 3.0]
    np.testing.assert_allclose(model.scale, [0.5, 3.0])


def test_scale_can_be_set_to_callable_later():
    def func(x, y):
        return np.ones_like(x, dtype=float)

    model = _model(scale=2.0)
    model.scale = func
    assert model.scale is func


def test_scale_can_be_reset_to_none():
    model = _model(scale=2.0)
    model.scale = None
    assert model.scale is None


BAD_SCALES = [
    0.0,
    -1.0,
    np.nan,
    np.inf,
    -np.inf,
    [1.0, 0.0],
    [-2.0, 1.0],
    [1.0, np.nan],
    [np.inf, 1.0],
    np.array([[1.0, 1.0, 1.0], [1.0, -0.5, 1.0]]),
    np.array([[1.0, 1.0, 1.0], [1.0, 1.0, np.nan]]),
]


@pytest.mark.parametrize("bad", BAD_SCALES)
def test_scale_invalid_rejected_at_construction(bad):
    with pytest.raises(ValueError):
        _model(scale=bad)


@pytest.mark.parametrize("bad", BAD_SCALES)
def test_scale_failed_set_leaves_value_unchanged(bad):
    model = _model(scale=[2.0, 0.5])
    with pytest.raises(ValueError):
        model.scale = bad
    # the previous spec [2.0, 0.5] must survive
    np.testing.assert_allclose(model.scale, [2.0, 0.5])


def test_scale_failed_set_leaves_none_unchanged():
    model = _model()
    with pytest.raises(ValueError):
        model.scale = -1.0
    assert model.scale is None


def test_scale_survives_setting_other_parameters():
    model = _model(scale=1.5)
    model.scan_fraction = 0.5
    model.threshold = 0.1
    assert float(model.scale) == 1.5


def test_scale_setting_leaves_other_parameters():
    model = _model(scan_fraction=0.5, threshold=0.05)
    model.scale = 2.0
    assert model.scan_fraction == 0.5
    assert model.threshold == 0.05
    assert model.rotation is None


# NOT SETTLED: the order of the scale vector components is not stated; does component i stretch array axis i (index lags), or follow x, y, z in some other axis order?
# NOT SETTLED: the callable is f(x, [y, z, …]), but are these arguments node indices or physical grid coordinates?
