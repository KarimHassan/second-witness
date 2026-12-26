import numpy as np
import pytest

from gstools.mps import Variable
from gstools.mps.training_image import TrainingImage


def _continuous():
    return np.linspace(0.0, 1.0, 100).reshape(10, 10)


def _categorical():
    return (np.arange(100).reshape(10, 10) % 2).astype(float)


def test_default_distance_type_is_l1():
    ti = TrainingImage(_categorical())
    # categorical defaults to True and distance defaults to "l1"
    assert ti.distance_type == "l1"


def test_continuous_default_distance_type_is_l1():
    ti = TrainingImage(_continuous(), categorical=False)
    # no distance given, so the documented default "l1" applies
    assert ti.distance_type == "l1"


def test_categorical_accepts_explicit_l1():
    ti = TrainingImage(_categorical(), categorical=True, distance="l1")
    # "l1" is the one metric that does not need categorical=False
    assert ti.distance_type == "l1"


@pytest.mark.parametrize(
    "distance",
    [
        "l1",  # listed metric
        "l2",  # listed metric
        "l3",  # "lp" with p = 3 > 0
        "variation",  # listed metric
        "variation2",  # "variation<p>" with p = 2
    ],
)
def test_distance_type_reports_requested_metric(distance):
    ti = TrainingImage(_continuous(), categorical=False, distance=distance)
    # the reported metric is the requested one
    assert ti.distance_type == distance


def test_distance_type_is_a_string():
    ti = TrainingImage(_continuous(), categorical=False, distance="l2")
    # documented type is str
    assert isinstance(ti.distance_type, str)


@pytest.mark.parametrize("shape", [(20,), (6, 7), (4, 5, 6)])
def test_distance_type_does_not_depend_on_dimension(shape):
    data = np.linspace(0.0, 1.0, int(np.prod(shape))).reshape(shape)
    ti = TrainingImage(data, categorical=False, distance="l2")
    # the metric is set by the argument, not by the number of dimensions
    assert ti.distance_type == "l2"


def test_distance_type_from_single_variable():
    var = Variable("a", _continuous(), categorical=False, distance="l2")
    ti = TrainingImage(var)
    # one variable is univariate, and its metric is "l2"
    assert ti.distance_type == "l2"


def test_distance_type_from_one_element_list():
    var = Variable("a", _continuous(), categorical=False, distance="l2")
    ti = TrainingImage([var])
    # a one-variable collection behaves like a single Variable: "l2"
    assert ti.distance_type == "l2"


def test_distance_type_is_kept_by_window():
    ti = TrainingImage(_continuous(), categorical=False, distance="l2")
    view = ti.window((slice(0, 5), slice(0, 5)))
    # a view on the same training image keeps its metric "l2"
    assert view.distance_type == "l2"


def test_distance_type_is_independent_between_instances():
    first = TrainingImage(_continuous(), categorical=False, distance="l2")
    second = TrainingImage(_continuous(), categorical=False, distance="l1")
    # each instance reports its own argument
    assert first.distance_type == "l2"
    assert second.distance_type == "l1"


# LOOKS WRONG: `multivariate` is stated as True for Variable-list TIs, I would expect False for a one-element list, because a one-variable collection is said to behave like a single Variable.

# NOT SETTLED: `distance_type` is for univariate TIs only; on a multivariate TI, should it raise or return None as `data` does?
