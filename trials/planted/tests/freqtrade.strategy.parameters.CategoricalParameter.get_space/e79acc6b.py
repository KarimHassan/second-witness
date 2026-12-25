import numpy as np
import pytest
from optuna.distributions import CategoricalDistribution

from freqtrade.strategy.parameters import CategoricalParameter


def test_get_space_returns_optuna_categorical_distribution():
    param = CategoricalParameter(["a", "b", "c"], space="buy")
    space = param.get_space("buy_kind")
    # "Create optuna distribution space" for a categorical parameter
    assert isinstance(space, CategoricalDistribution)


@pytest.mark.parametrize(
    "categories",
    [
        ["a", "b", "c"],
        [30, 10, 20],
        [0.5, 1.5, 2.5],
        [True, False],
        [None, "x", 3],
    ],
)
def test_get_space_choices_are_the_categories(categories):
    param = CategoricalParameter(categories, space="buy")
    space = param.get_space("buy_kind")
    # categories are the optimization space: same items in the same order
    assert list(space.choices) == categories


def test_get_space_accepts_tuple_of_categories():
    param = CategoricalParameter(("up", "down"), space="sell")
    space = param.get_space("sell_direction")
    # ("up", "down") -> 2 choices: "up", "down"
    assert list(space.choices) == ["up", "down"]


def test_get_space_is_not_restricted_by_default():
    param = CategoricalParameter(["a", "b", "c"], default="c", space="buy")
    space = param.get_space("buy_kind")
    # default selects a value; the space stays [a, b, c]
    assert list(space.choices) == ["a", "b", "c"]


def test_get_space_is_not_restricted_by_current_value():
    param = CategoricalParameter([1, 2, 3], space="buy")
    param.value = 2
    space = param.get_space("buy_number")
    # current value 2 does not change the space [1, 2, 3]
    assert list(space.choices) == [1, 2, 3]


def test_get_space_allows_every_category():
    categories = ["x", "y", "z"]
    space = CategoricalParameter(categories, space="buy").get_space("buy_letter")
    internal = [space.to_internal_repr(c) for c in categories]
    external = [space.to_external_repr(i) for i in internal]
    # each of x, y, z round-trips through the distribution unchanged
    assert external == ["x", "y", "z"]


def test_get_space_handles_numpy_integer_count():
    categories = np.arange(1, 5).tolist()
    space = CategoricalParameter(categories, space="buy").get_space("buy_window")
    # arange(1, 5) -> 1, 2, 3, 4
    assert list(space.choices) == [1, 2, 3, 4]


def test_get_space_repeated_calls_give_same_choices():
    param = CategoricalParameter(["a", "b"], space="buy")
    first = param.get_space("buy_kind")
    second = param.get_space("buy_kind")
    # both calls describe the same space [a, b]
    assert list(first.choices) == ["a", "b"]
    assert list(second.choices) == ["a", "b"]
