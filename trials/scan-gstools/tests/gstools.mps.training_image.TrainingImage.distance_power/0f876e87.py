import numpy as np
import pytest

import gstools as gs
from gstools.mps.training_image import TrainingImage


def _data():
    # 10 x 10 field with values 0, 1, 2
    return (np.arange(100).reshape(10, 10) % 3).astype(float)


def test_default_is_zero():
    ti = TrainingImage(_data())
    # documented default: 0.0 (uniform weights)
    assert ti.distance_power == 0.0


def test_default_is_float():
    ti = TrainingImage(_data())
    # documented type: float
    assert isinstance(ti.distance_power, float)


@pytest.mark.parametrize("power", [0.0, 0.5, 1.0, 2.0, 3.7])
def test_bare_array_returns_given_value(power):
    ti = TrainingImage(_data(), distance_power=power)
    # the exponent is returned as given, with no transformation
    assert ti.distance_power == pytest.approx(power)


def test_integer_input_is_reported_as_float():
    ti = TrainingImage(_data(), distance_power=2)
    # 2 -> 2.0, documented type: float
    assert ti.distance_power == 2.0
    assert isinstance(ti.distance_power, float)


@pytest.mark.parametrize("distance", ["l1", "l2", "variation"])
def test_kept_for_continuous_distance_types(distance):
    ti = TrainingImage(
        _data(), categorical=False, distance=distance, distance_power=1.5
    )
    # "Applied to all distance types": 1.5 stays 1.5
    assert ti.distance_power == pytest.approx(1.5)


def test_kept_for_categorical():
    ti = TrainingImage(_data(), categorical=True, distance_power=1.5)
    # "Applied to all distance types": 1.5 stays 1.5
    assert ti.distance_power == pytest.approx(1.5)


def test_matches_sole_variable():
    ti = TrainingImage(_data(), distance_power=1.25)
    # univariate: the TI value is that of its only variable, 1.25
    assert ti.variable().distance_power == pytest.approx(1.25)
    assert ti.distance_power == pytest.approx(1.25)


def test_single_variable_input():
    var = gs.mps.Variable("a", _data(), distance_power=2.0)
    ti = TrainingImage(var)
    # univariate TI: value comes from the Variable, 2.0
    assert ti.distance_power == pytest.approx(2.0)


@pytest.mark.parametrize("container", [list, tuple])
def test_one_variable_collection_behaves_like_single_variable(container):
    var = gs.mps.Variable("a", _data(), distance_power=2.0)
    ti = TrainingImage(container([var]))
    # one-variable collection acts like the single Variable, 2.0
    assert ti.distance_power == pytest.approx(2.0)


def test_single_variable_default():
    ti = TrainingImage(gs.mps.Variable("a", _data()))
    # documented default: 0.0
    assert ti.distance_power == 0.0


def test_multivariate_values_are_per_variable():
    ti = TrainingImage(
        [
            gs.mps.Variable("a", _data(), distance_power=0.5),
            gs.mps.Variable("b", _data(), distance_power=2.0),
        ]
    )
    # each variable keeps its own exponent: a -> 0.5, b -> 2.0
    assert ti.variable("a").distance_power == pytest.approx(0.5)
    assert ti.variable("b").distance_power == pytest.approx(2.0)


def test_bare_argument_with_variable_input_is_rejected():
    var = gs.mps.Variable("a", _data())
    # documented: bare-array arguments with Variable input raise ValueError
    with pytest.raises(ValueError):
        TrainingImage(var, distance_power=1.0)


def test_window_view_keeps_value():
    ti = TrainingImage(_data(), distance_power=1.5)
    view = ti.window((slice(0, 5), slice(0, 5)))
    # a view of the same TI keeps its configuration, 1.5
    assert view.distance_power == pytest.approx(1.5)


def test_instances_are_independent():
    first = TrainingImage(_data(), distance_power=1.0)
    second = TrainingImage(_data())
    # first was given 1.0; second keeps the default 0.0
    assert first.distance_power == pytest.approx(1.0)
    assert second.distance_power == 0.0


# LOOKS WRONG: `multivariate` is "True for Variable-list TIs", but a one-variable list should report False, because it is said to behave like a single Variable.

# NOT SETTLED: `distance_power` is "univariate TIs only"; on a multivariate TI, should it raise, or return None as `data` does?
