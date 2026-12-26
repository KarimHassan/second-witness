import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class PlainModel(CovModel):
    """Model without optional arguments."""

    def cor(self, h):
        return np.exp(-np.abs(h))


class BoundedModel(CovModel):
    """Model with one optional argument and user-provided default bounds."""

    def default_opt_arg(self):
        return {"alpha": 1.5}

    def default_opt_arg_bounds(self):
        return {"alpha": [0.5, 3.0]}

    def cor(self, h):
        return np.exp(-np.abs(h) ** self.alpha)


def test_default_opt_arg_bounds_is_dict_without_optional_arguments():
    model = PlainModel()
    result = model.default_opt_arg_bounds()
    # opt_arg_bounds is documented as a dict of bounds for optional arguments
    assert isinstance(result, dict)


def test_default_opt_arg_bounds_has_no_entries_without_optional_arguments():
    model = PlainModel()
    # no optional arguments -> 0 arguments to bound -> 0 entries
    assert len(model.default_opt_arg_bounds()) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 1},
        {"dim": 2, "var": 2.5, "len_scale": 10.0},
        {"dim": 3, "nugget": 0.3, "anis": [0.5, 0.2]},
        {"latlon": True},
        {"temporal": True, "spatial_dim": 2},
    ],
)
def test_default_opt_arg_bounds_adds_none_for_any_plain_setup(kwargs):
    model = PlainModel(**kwargs)
    # the set of optional arguments stays empty for every setup -> 0 entries
    assert len(model.default_opt_arg_bounds()) == 0
    # hence the model also holds 0 optional argument bounds
    assert len(model.opt_arg_bounds) == 0


def test_user_default_bounds_are_used_as_opt_arg_bounds():
    model = BoundedModel()
    bounds = model.opt_arg_bounds
    # exactly the one optional argument that was given bounds: "alpha"
    assert set(bounds) == {"alpha"}
    # lower = 0.5 and upper = 3.0, as provided by the override
    assert list(bounds["alpha"][:2]) == [0.5, 3.0]


def test_user_default_bounds_are_part_of_arg_bounds():
    model = BoundedModel()
    # arg_bounds covers all parameters, so it includes "alpha": [0.5, 3.0]
    assert list(model.arg_bounds["alpha"][:2]) == [0.5, 3.0]


@pytest.mark.parametrize("alpha", [0.1, 5.0])
def test_user_default_bounds_are_enforced(alpha):
    # 0.1 < lower bound 0.5, and 5.0 > upper bound 3.0
    with pytest.raises(ValueError):
        BoundedModel(alpha=alpha)


@pytest.mark.parametrize("alpha", [0.6, 2.9])
def test_values_inside_user_default_bounds_are_accepted(alpha):
    # 0.5 < 0.6 < 3.0 and 0.5 < 2.9 < 3.0
    model = BoundedModel(alpha=alpha)
    assert model.alpha == pytest.approx(alpha)


# LOOKS WRONG: the `anis_bounds` property is documented as "Bounds for the nugget.", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.

# NOT SETTLED: a model declares optional arguments but does not override `default_opt_arg_bounds`; should the base method return an empty dict or an entry (e.g. unbounded) for each argument, and in what format are bounds given?
