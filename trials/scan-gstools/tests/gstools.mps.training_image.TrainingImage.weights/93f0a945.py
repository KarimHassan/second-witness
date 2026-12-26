import numpy as np
import pytest

import gstools as gs
from gstools.mps.training_image import TrainingImage

# The outline does not show the Variable signature. These tests assume that
# the per-variable weight is passed as the keyword ``weight``.


def make_variable(name, **kwargs):
    return gs.mps.Variable(name, np.zeros((6, 6)), **kwargs)


def test_bare_array_has_single_unit_weight():
    ti = TrainingImage(np.zeros((6, 6)))
    # one variable named "field": 1 / 1 = 1.0
    assert ti.weights == pytest.approx({"field": 1.0})


def test_result_is_dict():
    ti = TrainingImage(np.zeros((6, 6)))
    assert isinstance(ti.weights, dict)


def test_single_variable_keeps_its_name():
    ti = TrainingImage(make_variable("facies"))
    # one variable: 1 / 1 = 1.0
    assert ti.weights == pytest.approx({"facies": 1.0})


@pytest.mark.parametrize("container", [list, tuple])
def test_one_element_collection_behaves_like_single_variable(container):
    ti = TrainingImage(container([make_variable("a")]))
    # one variable: 1 / 1 = 1.0
    assert ti.weights == pytest.approx({"a": 1.0})


def test_single_variable_explicit_weight_is_normalized():
    ti = TrainingImage(make_variable("a", weight=5.0))
    # 5 / 5 = 1.0
    assert ti.weights == pytest.approx({"a": 1.0})


@pytest.mark.parametrize("count", [2, 3, 7])
def test_unset_weights_are_uniform(count):
    names = [f"v{i}" for i in range(count)]
    ti = TrainingImage([make_variable(name) for name in names])
    # each of the n variables gets 1 / n
    assert ti.weights == pytest.approx({name: 1.0 / count for name in names})


def test_explicit_weights_are_normalized():
    ti = TrainingImage(
        [
            make_variable("a", weight=1.0),
            make_variable("b", weight=3.0),
        ]
    )
    # a: 1 / (1 + 3) = 0.25, b: 3 / (1 + 3) = 0.75
    assert ti.weights == pytest.approx({"a": 0.25, "b": 0.75})


def test_three_unequal_weights_are_normalized():
    ti = TrainingImage(
        (
            make_variable("x", weight=2.0),
            make_variable("y", weight=3.0),
            make_variable("z", weight=5.0),
        )
    )
    # total = 2 + 3 + 5 = 10, so 2/10, 3/10, 5/10
    assert ti.weights == pytest.approx({"x": 0.2, "y": 0.3, "z": 0.5})


def test_weights_below_one_are_scaled_up_to_sum_to_one():
    ti = TrainingImage(
        [
            make_variable("a", weight=0.1),
            make_variable("b", weight=0.3),
        ]
    )
    # a: 0.1 / 0.4 = 0.25, b: 0.3 / 0.4 = 0.75
    assert ti.weights == pytest.approx({"a": 0.25, "b": 0.75})
    # 0.25 + 0.75 = 1.0
    assert sum(ti.weights.values()) == pytest.approx(1.0)


def test_keys_follow_declaration_order():
    ti = TrainingImage(
        [make_variable("zeta"), make_variable("alpha"), make_variable("mid")]
    )
    assert list(ti.weights) == ["zeta", "alpha", "mid"]


def test_window_view_keeps_weights():
    ti = TrainingImage(
        [
            make_variable("a", weight=1.0),
            make_variable("b", weight=4.0),
        ]
    )
    view = ti.window((slice(0, 3), slice(0, 3)))
    # a: 1 / 5 = 0.2, b: 4 / 5 = 0.8
    assert view.weights == pytest.approx({"a": 0.2, "b": 0.8})


def test_mixed_set_and_unset_weights_raise():
    with pytest.raises(ValueError):
        TrainingImage([make_variable("a", weight=1.0), make_variable("b")])


def test_weights_summing_to_zero_raise():
    with pytest.raises(ValueError):
        TrainingImage(
            [
                make_variable("a", weight=0.0),
                make_variable("b", weight=0.0),
            ]
        )
