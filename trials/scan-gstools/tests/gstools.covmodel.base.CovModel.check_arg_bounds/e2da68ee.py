import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gauss(CovModel):
    """Minimal concrete model."""

    def cor(self, h):
        return np.exp(-(np.asarray(h, dtype=float) ** 2))


class WithOpt(CovModel):
    """Minimal concrete model with one optional argument."""

    def default_opt_arg(self):
        return {"alpha": 1.0}

    def default_opt_arg_bounds(self):
        return {"alpha": [0.5, 2.0]}

    def cor(self, h):
        return np.exp(-(np.abs(np.asarray(h, dtype=float)) ** self.alpha))


def make_model():
    return Gauss(dim=3, var=2.0, len_scale=3.0, nugget=0.5, anis=[0.5, 4.0])


def test_default_model_passes():
    model = Gauss()
    model.check_arg_bounds()


def test_values_inside_custom_bounds_pass():
    model = make_model()
    model.set_arg_bounds(
        check_args=False,
        var=[1.0, 3.0],  # 1 < 2.0 < 3
        len_scale=[2.0, 4.0],  # 2 < 3.0 < 4
        nugget=[0.1, 1.0],  # 0.1 < 0.5 < 1
        anis=[0.1, 5.0],  # 0.1 < 0.5, 4.0 < 5
    )
    model.check_arg_bounds()


@pytest.mark.parametrize(
    "name, bounds",
    [
        ("var", [3.0, 5.0]),  # var 2.0 < 3.0: below
        ("var", [0.5, 1.0]),  # var 2.0 > 1.0: above
        ("len_scale", [4.0, 6.0]),  # len_scale 3.0 < 4.0: below
        ("len_scale", [1.0, 2.0]),  # len_scale 3.0 > 2.0: above
        ("nugget", [1.0, 2.0]),  # nugget 0.5 < 1.0: below
        ("nugget", [0.0, 0.25]),  # nugget 0.5 > 0.25: above
        ("anis", [1.0, 5.0]),  # only first ratio 0.5 < 1.0
        ("anis", [0.1, 2.0]),  # only second ratio 4.0 > 2.0
    ],
)
def test_argument_outside_bounds_is_rejected(name, bounds):
    model = make_model()
    model.check_arg_bounds()  # valid before the bounds change
    model.set_arg_bounds(check_args=False, **{name: bounds})
    with pytest.raises(Exception):
        model.check_arg_bounds()


def test_optional_argument_inside_bounds_passes():
    model = WithOpt(alpha=1.5)  # 0.5 < 1.5 < 2.0
    model.check_arg_bounds()


@pytest.mark.parametrize(
    "bounds",
    [
        [1.6, 2.0],  # alpha 1.5 < 1.6: below
        [0.5, 1.4],  # alpha 1.5 > 1.4: above
    ],
)
def test_optional_argument_outside_bounds_is_rejected(bounds):
    model = WithOpt(alpha=1.5)
    model.check_arg_bounds()
    model.set_arg_bounds(check_args=False, alpha=bounds)
    with pytest.raises(Exception):
        model.check_arg_bounds()


def test_passes_again_after_bounds_are_widened():
    model = make_model()
    model.set_arg_bounds(check_args=False, var=[3.0, 5.0])  # 2.0 is outside
    with pytest.raises(Exception):
        model.check_arg_bounds()
    model.set_arg_bounds(check_args=False, var=[1.0, 5.0])  # 1 < 2.0 < 5
    model.check_arg_bounds()


def test_check_does_not_change_arguments():
    model = make_model()
    model.check_arg_bounds()
    assert model.var == pytest.approx(2.0)  # as constructed
    assert model.len_scale == pytest.approx(3.0)  # as constructed
    assert model.nugget == pytest.approx(0.5)  # as constructed
    np.testing.assert_allclose(model.anis, [0.5, 4.0])  # as constructed


def test_failed_check_does_not_clip_value():
    model = make_model()
    model.set_arg_bounds(check_args=False, var=[3.0, 5.0])
    with pytest.raises(Exception):
        model.check_arg_bounds()
    assert model.var == pytest.approx(2.0)  # a check must not move 2.0 into [3, 5]


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget.", I would expect "Bounds for the anisotropy ratios.", since `nugget_bounds` already covers the nugget.
