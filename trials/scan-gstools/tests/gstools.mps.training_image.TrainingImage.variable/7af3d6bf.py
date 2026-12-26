import numpy as np
import pytest

from gstools.mps import Variable
from gstools.mps.training_image import TrainingImage


def _data(offset=0):
    # 3 x 4 grid holding offset .. offset + 11
    return np.arange(12, dtype=float).reshape(3, 4) + offset


def _multivariate():
    return TrainingImage(
        [
            Variable("a", _data(0)),
            Variable("b", _data(100), categorical=False),
            Variable("c", _data(200)),
        ]
    )


def test_bare_array_no_argument_returns_variable_named_field():
    ti = TrainingImage(_data())
    var = ti.variable()
    assert isinstance(var, Variable)
    assert var.name == "field"  # documented name for a bare array
    np.testing.assert_array_equal(var.data, _data())


def test_bare_array_lookup_by_name_matches_no_argument():
    ti = TrainingImage(_data())
    assert ti.variable("field") is ti.variable()


def test_bare_array_returns_the_live_variable():
    ti = TrainingImage(_data())
    assert ti.variable() is ti.variable()
    assert ti.variable() is ti.variables[0]


def test_bare_array_settings_are_carried_by_variable():
    ti = TrainingImage(_data(), categorical=False, distance_power=1.5)
    var = ti.variable()
    assert not var.categorical  # passed categorical=False
    assert var.distance_power == 1.5  # passed distance_power=1.5


def test_single_variable_input_keeps_its_name():
    ti = TrainingImage(Variable("porosity", _data(5)))
    var = ti.variable()
    assert var.name == "porosity"
    assert ti.variable("porosity") is var
    np.testing.assert_array_equal(var.data, _data(5))


@pytest.mark.parametrize("container", [list, tuple])
def test_one_item_collection_behaves_like_single_variable(container):
    ti = TrainingImage(container([Variable("facies", _data())]))
    var = ti.variable()
    assert var.name == "facies"
    assert ti.variable("facies") is var


@pytest.mark.parametrize(
    "name, offset",
    [("a", 0), ("b", 100), ("c", 200)],
)
def test_multivariate_lookup_returns_matching_variable(name, offset):
    ti = _multivariate()
    var = ti.variable(name)
    assert var.name == name
    # offset + 0 .. offset + 11, as constructed for this name
    np.testing.assert_array_equal(var.data, _data(offset))


def test_multivariate_lookup_returns_live_objects_in_declaration_order():
    ti = _multivariate()
    for index, name in enumerate(["a", "b", "c"]):
        assert ti.variable(name) is ti.variables[index]
        assert ti.variable(name) is ti.variable(name)


def test_multivariate_no_argument_has_no_sole_variable():
    ti = _multivariate()
    with pytest.raises(Exception):
        ti.variable()


@pytest.mark.parametrize(
    "ti",
    [TrainingImage(_data()), _multivariate()],
    ids=["univariate", "multivariate"],
)
def test_unknown_name_does_not_return_a_variable(ti):
    with pytest.raises(Exception):
        ti.variable("missing")


# NOT SETTLED: whether the "live" Variable is the very object the caller passed in or one owned by the TrainingImage, should `TrainingImage(v).variable() is v` hold?
