import numpy as np
import pytest

from gstools.covmodel.base import CovModel

NAMES = ["var", "len_scale", "nugget", "anis"]


class Gaussian(CovModel):
    """Minimal concrete model, used because CovModel is a base class."""

    def cor(self, h):
        return np.exp(-(np.asarray(h, dtype=float) ** 2))


def test_returns_dictionary():
    # documented: "Given as a dictionary."
    assert isinstance(Gaussian().default_arg_bounds(), dict)


@pytest.mark.parametrize("name", NAMES)
def test_contains_standard_argument(name):
    # the class exposes var_bounds, len_scale_bounds, nugget_bounds, anis_bounds
    assert name in Gaussian().default_arg_bounds()


@pytest.mark.parametrize("name", NAMES)
def test_lower_boundary_below_upper_boundary(name):
    bounds = Gaussian().default_arg_bounds()[name]
    # a boundary pair needs a lower and an upper value: lower < upper
    assert len(bounds) >= 2
    assert bounds[0] < bounds[1]


@pytest.mark.parametrize("name", NAMES)
def test_lower_boundary_not_negative(name):
    # variances, length scales and anisotropy ratios cannot be negative
    assert Gaussian().default_arg_bounds()[name][0] >= 0.0


@pytest.mark.parametrize(
    "name, value",
    [
        ("var", 1.0),  # constructor default var=1.0
        ("len_scale", 1.0),  # constructor default len_scale=1.0
        ("nugget", 0.0),  # constructor default nugget=0.0
        ("anis", 1.0),  # constructor default anis=1.0
    ],
)
def test_constructor_default_lies_within_bounds(name, value):
    bounds = Gaussian().default_arg_bounds()[name]
    assert bounds[0] <= value <= bounds[1]


@pytest.mark.parametrize("name", NAMES)
def test_fresh_model_uses_default_bounds(name):
    model = Gaussian()
    expected = model.default_arg_bounds()[name]
    actual = getattr(model, name + "_bounds")
    # no bounds were set by the user, so current bounds = default bounds
    assert list(actual) == list(expected)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_default_model_passes_bound_check_in_each_dimension(dim):
    model = Gaussian(dim=dim)
    bounds = model.default_arg_bounds()
    assert bounds["var"][0] <= model.var <= bounds["var"][1]  # var = 1.0
    model.check_arg_bounds()


def test_user_bounds_do_not_change_defaults():
    model = Gaussian()
    before = list(model.default_arg_bounds()["var"])
    model.set_arg_bounds(var=[0.5, 2.0])  # var = 1.0 lies in [0.5, 2.0]
    # current bounds change, the *default* bounds do not
    assert list(model.var_bounds)[:2] == [0.5, 2.0]
    assert list(model.default_arg_bounds()["var"]) == before


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget.", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.

# NOT SETTLED: the default limits are not given, so their values were not tested; what lower and upper bound (and interval type) should `default_arg_bounds` return for each argument?
