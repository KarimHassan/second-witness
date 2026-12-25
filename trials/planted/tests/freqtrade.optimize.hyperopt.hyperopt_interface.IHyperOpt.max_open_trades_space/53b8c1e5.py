import pytest

from freqtrade.optimize.hyperopt import hyperopt_interface
from freqtrade.optimize.hyperopt.hyperopt_interface import IHyperOpt


class _DefaultHyperOpt(IHyperOpt):
    pass


@pytest.fixture
def hyperopt():
    return _DefaultHyperOpt({"timeframe": "5m"})


def test_max_open_trades_space_returns_list(hyperopt):
    result = hyperopt.max_open_trades_space()

    # Documented return type: list[Dimension]
    assert isinstance(result, list)


def test_max_open_trades_space_is_not_empty(hyperopt):
    result = hyperopt.max_open_trades_space()

    # "Create a max open trades space": a space needs at least 1 dimension, so len >= 1
    assert len(result) >= 1


def test_max_open_trades_space_contains_only_dimensions(hyperopt):
    result = hyperopt.max_open_trades_space()

    # list[Dimension]: the number of non-Dimension elements is 0
    non_dimensions = [d for d in result if not isinstance(d, hyperopt_interface.Dimension)]
    assert non_dimensions == []


def test_max_open_trades_space_can_be_overridden():
    # "You may override it": the subclass result replaces the default one
    custom_space = []

    class _CustomHyperOpt(IHyperOpt):
        def max_open_trades_space(self):
            return custom_space

    result = _CustomHyperOpt({"timeframe": "5m"}).max_open_trades_space()

    # Expected: the very object returned by the override
    assert result is custom_space


# NOT SETTLED: The bounds of the search space are not stated. What are the lowest and highest max open trades values, and is an "unlimited" value such as -1 included?
# NOT SETTLED: The dimension's name is not stated. What name must it have so that the optimized value can be read back from the parameters?
