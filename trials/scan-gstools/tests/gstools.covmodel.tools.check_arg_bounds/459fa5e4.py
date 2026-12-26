import numpy as np
import pytest

import gstools as gs
from gstools.covmodel.tools import check_arg_bounds


def make_model():
    return gs.Gaussian(dim=3, var=2.0, len_scale=5.0, nugget=1.0, anis=[0.5, 0.25])


def restrict(model, **bounds):
    # check_args=False changes the bounds without validating or resetting values
    model.set_arg_bounds(check_args=False, **bounds)
    return model


def test_valid_default_model_returns_none():
    # var=2, len_scale=5, nugget=1 and anis=(0.5, 0.25) are all valid
    assert check_arg_bounds(make_model()) is None


@pytest.mark.parametrize(
    "name, bounds",
    [
        ("var", [1.0, 3.0, "cc"]),  # 1 <= 2 <= 3
        ("len_scale", [4.0, 6.0, "cc"]),  # 4 <= 5 <= 6
        ("nugget", [0.5, 1.5, "cc"]),  # 0.5 <= 1 <= 1.5
        ("anis", [0.2, 0.6, "cc"]),  # 0.2 <= 0.25, 0.5 <= 0.6
    ],
)
def test_value_inside_bounds_passes(name, bounds):
    model = restrict(make_model(), **{name: bounds})
    assert check_arg_bounds(model) is None


@pytest.mark.parametrize(
    "name, bounds",
    [
        ("var", [3.0, 4.0, "cc"]),  # 2 < 3, below
        ("var", [0.5, 1.5, "cc"]),  # 2 > 1.5, above
        ("len_scale", [6.0, 7.0, "cc"]),  # 5 < 6, below
        ("len_scale", [1.0, 4.0, "cc"]),  # 5 > 4, above
        ("nugget", [2.0, 3.0, "cc"]),  # 1 < 2, below
        ("nugget", [0.0, 0.5, "cc"]),  # 1 > 0.5, above
    ],
)
def test_value_outside_bounds_raises(name, bounds):
    model = restrict(make_model(), **{name: bounds})
    with pytest.raises(ValueError):
        check_arg_bounds(model)


@pytest.mark.parametrize(
    "bounds",
    [
        [0.3, 1.0, "cc"],  # second ratio 0.25 < 0.3, first ratio 0.5 is valid
        [0.1, 0.4, "cc"],  # first ratio 0.5 > 0.4, second ratio 0.25 is valid
        [0.6, 1.0, "cc"],  # both 0.5 and 0.25 < 0.6
    ],
)
def test_any_anisotropy_ratio_outside_bounds_raises(bounds):
    model = restrict(make_model(), anis=bounds)
    with pytest.raises(ValueError):
        check_arg_bounds(model)


@pytest.mark.parametrize(
    "bounds",
    [
        [2.0, 3.0, "cc"],  # 2 <= 2 <= 3
        [1.0, 2.0, "cc"],  # 1 <= 2 <= 2
        [2.0, 3.0, "co"],  # 2 <= 2 < 3
        [1.0, 2.0, "oc"],  # 1 < 2 <= 2
    ],
)
def test_value_on_closed_bound_passes(bounds):
    model = restrict(make_model(), var=bounds)
    assert check_arg_bounds(model) is None


@pytest.mark.parametrize(
    "bounds",
    [
        [2.0, 3.0, "oo"],  # 2 < 2 is false
        [1.0, 2.0, "oo"],  # 2 < 2 is false
        [2.0, 3.0, "oc"],  # lower end open: 2 < 2 is false
        [1.0, 2.0, "co"],  # upper end open: 2 < 2 is false
    ],
)
def test_value_on_open_bound_raises(bounds):
    model = restrict(make_model(), var=bounds)
    with pytest.raises(ValueError):
        check_arg_bounds(model)


def test_optional_argument_inside_bounds_passes():
    model = gs.Stable(dim=2, alpha=1.5)
    restrict(model, alpha=[1.0, 2.0, "cc"])  # 1 <= 1.5 <= 2
    assert check_arg_bounds(model) is None


@pytest.mark.parametrize(
    "bounds",
    [
        [0.5, 1.0, "cc"],  # 1.5 > 1, above
        [1.75, 2.0, "cc"],  # 1.5 < 1.75, below
    ],
)
def test_optional_argument_outside_bounds_raises(bounds):
    model = gs.Stable(dim=2, alpha=1.5)
    restrict(model, alpha=bounds)
    with pytest.raises(ValueError):
        check_arg_bounds(model)


def test_one_invalid_argument_among_valid_ones_raises():
    model = restrict(
        make_model(),
        var=[1.0, 3.0, "cc"],  # 2 is inside
        len_scale=[4.0, 6.0, "cc"],  # 5 is inside
        nugget=[2.0, 3.0, "cc"],  # 1 is outside
    )
    with pytest.raises(ValueError):
        check_arg_bounds(model)


def test_check_does_not_change_valid_values():
    model = make_model()
    check_arg_bounds(model)
    assert np.isclose(model.var, 2.0)  # as constructed
    assert np.isclose(model.len_scale, 5.0)  # as constructed
    assert np.isclose(model.nugget, 1.0)  # as constructed
    np.testing.assert_allclose(model.anis, [0.5, 0.25])  # as constructed
