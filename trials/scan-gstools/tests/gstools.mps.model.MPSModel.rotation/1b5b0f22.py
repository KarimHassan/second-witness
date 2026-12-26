import numpy as np
import pytest

from gstools.mps import TrainingImage
from gstools.mps.model import MPSModel


def make_ti(ndim):
    shape = {1: (30,), 2: (20, 20), 3: (8, 8, 8)}[ndim]
    # sum of indices modulo 3 gives a small three-valued image
    return TrainingImage(np.indices(shape).sum(axis=0) % 3.0)


def assert_same_values(actual, expected):
    assert actual is not None
    assert np.shape(actual) == np.shape(expected)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_default_rotation_is_none(ndim):
    # documented default: None (stationary identity)
    assert MPSModel(make_ti(ndim)).rotation is None


def test_explicit_none_allowed_on_1d():
    model = MPSModel(make_ti(1), rotation=None)
    model.rotation = None
    assert model.rotation is None


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("angle", [0.0, 0.5, -1.25, 7.0])
def test_scalar_returned_as_given(ndim, angle):
    model = MPSModel(make_ti(ndim), rotation=angle)
    # as given: still a scalar, not padded to n_comp and not wrapped mod 2*pi
    assert np.ndim(model.rotation) == 0
    assert model.rotation == angle


@pytest.mark.parametrize(
    "ndim, angles",
    [
        (2, [0.3]),  # 2-D has 2*(2-1)/2 = 1 angle
        (3, [0.1, -0.2, 0.3]),  # 3-D has 3*(3-1)/2 = 3 angles
    ],
)
def test_vector_returned_as_given(ndim, angles):
    model = MPSModel(make_ti(ndim), rotation=angles)
    assert_same_values(model.rotation, angles)


def test_per_node_array_returned_as_given():
    # 5 * 7 = 35 nodes; the grid need not match the TI shape
    angles = np.linspace(-1.0, 1.0, 35).reshape(5, 7)
    expected = angles.copy()
    model = MPSModel(make_ti(2), rotation=angles)
    assert_same_values(model.rotation, expected)


def test_callable_returned_as_given_and_not_evaluated():
    calls = []

    def angle(x, y):
        calls.append((x, y))
        return 0.1 * x

    model = MPSModel(make_ti(2), rotation=angle)
    assert model.rotation is angle
    # resolved only when DirectSampling is called
    assert calls == []


@pytest.mark.parametrize("ndim", [2, 3])
def test_set_replace_and_reset(ndim):
    model = MPSModel(make_ti(ndim))
    model.rotation = 0.4
    assert model.rotation == 0.4
    model.rotation = -0.9
    assert model.rotation == -0.9
    model.rotation = None
    assert model.rotation is None


def test_set_callable_later():
    def angle(x, y):
        return x + y

    model = MPSModel(make_ti(2), rotation=0.2)
    model.rotation = angle
    assert model.rotation is angle


@pytest.mark.parametrize(
    "value",
    [0.5, [0.5], np.zeros(30), lambda x: 0.0],
    ids=["scalar", "vector", "array", "callable"],
)
def test_1d_rejects_rotation_at_construction(value):
    with pytest.raises(ValueError):
        MPSModel(make_ti(1), rotation=value)


def test_1d_rejects_rotation_on_set_and_stays_unchanged():
    model = MPSModel(make_ti(1))
    with pytest.raises(ValueError):
        model.rotation = 0.5
    assert model.rotation is None


NON_FINITE = [
    np.nan,
    np.inf,
    -np.inf,
    [np.nan],
    np.array([[0.0, 0.1], [np.inf, 0.2]]),
]


@pytest.mark.parametrize("value", NON_FINITE)
def test_non_finite_rejected_at_construction(value):
    with pytest.raises(ValueError):
        MPSModel(make_ti(2), rotation=value)


@pytest.mark.parametrize("value", NON_FINITE)
def test_failed_set_leaves_rotation_unchanged(value):
    model = MPSModel(make_ti(2), rotation=0.25)
    with pytest.raises(ValueError):
        model.rotation = value
    assert model.rotation == 0.25


def test_setting_other_parameter_keeps_rotation():
    model = MPSModel(make_ti(3), rotation=[0.1, 0.2, 0.3])
    model.scan_fraction = 0.5
    model.scale = 2.0
    assert_same_values(model.rotation, [0.1, 0.2, 0.3])


# NOT SETTLED: The positive direction of rotation on index lags is not stated here; from which array axis toward which does a positive angle turn the pattern, for each of the angles?
# NOT SETTLED: "As given" does not say whether an array or list is stored by reference or copied; should mutating it after assignment change `rotation` and bypass the finiteness check?
