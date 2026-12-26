# These tests check only what the docstring states: a dict of boundaries for
# arguments. It gives no argument names or bound values, so passing them does
# not show that the returned names or limits are correct.
import numpy as np
import pytest

import gstools as gs
from gstools.covmodel.sum_tools import sum_default_arg_bounds


def _two_models():
    return gs.Gaussian(dim=2) + gs.Exponential(dim=2)


def _with_optional_argument():
    # Stable has a shape argument in addition to the common model arguments
    return gs.Stable(dim=2) + gs.Gaussian(dim=2)


@pytest.fixture(params=[_two_models, _with_optional_argument])
def model(request):
    return request.param()


def test_returns_nonempty_dict(model):
    result = sum_default_arg_bounds(model)
    # "as dict"; a sum of two covariance models has arguments to bound
    assert isinstance(result, dict)
    assert len(result) > 0


def test_keys_are_argument_names(model):
    result = sum_default_arg_bounds(model)
    # arguments are identified by name
    assert all(isinstance(name, str) and name for name in result)


def test_each_entry_has_ordered_lower_and_upper_boundary(model):
    result = sum_default_arg_bounds(model)
    for name, bounds in result.items():
        # a boundary pair: lower limit first, upper limit second
        assert len(bounds) >= 2, name
        lower, upper = bounds[0], bounds[1]
        assert not np.isnan(lower), name
        assert not np.isnan(upper), name
        assert lower < upper, name


def test_repeated_calls_give_same_defaults(model):
    # "default" boundaries of an unchanged model do not vary between calls
    assert sum_default_arg_bounds(model) == sum_default_arg_bounds(model)


# NOT SETTLED: which arguments the dict covers; should the keys include the sum's totals (e.g. variance, length scale, nugget), each component's arguments, or both, and how are component arguments named?
# NOT SETTLED: the default limits and their format; what are the lower and upper values for each argument, and is each limit open or closed?
