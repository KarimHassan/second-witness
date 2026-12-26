import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    """Exponential correlation model used to instantiate the base class."""

    def cor(self, h):
        return np.exp(-np.abs(h))


class Gau(CovModel):
    """Gaussian correlation model used to instantiate the base class."""

    def cor(self, h):
        return np.exp(-np.asarray(h) ** 2)


def check_vec(model, expected, rel=1e-5):
    result = np.asarray(model.integral_scale_vec, dtype=float)
    assert result.shape == (len(expected),)
    assert result == pytest.approx(np.array(expected, dtype=float), rel=rel)


@pytest.mark.parametrize("cls", [Exp, Gau])
def test_given_integral_scale_with_anisotropy_3d(cls):
    model = cls(dim=3, integral_scale=10.0, anis=[0.5, 0.2])
    # [I, I*e_y, I*e_z] = [10, 10*0.5, 10*0.2] = [10, 5, 2]
    check_vec(model, [10.0, 5.0, 2.0])


@pytest.mark.parametrize("cls", [Exp, Gau])
def test_matches_documented_formula_from_len_scale(cls):
    model = cls(dim=3, len_scale=7.0, anis=[0.3, 2.0])
    scale = model.integral_scale
    # [I, I*0.3, I*2.0], with I taken from the model itself
    check_vec(model, [scale, scale * 0.3, scale * 2.0])


def test_isotropic_3d():
    model = Exp(dim=3, integral_scale=4.0)
    # anis = [1, 1], so [4, 4*1, 4*1] = [4, 4, 4]
    check_vec(model, [4.0, 4.0, 4.0])


def test_2d_with_anisotropy():
    model = Exp(dim=2, integral_scale=8.0, anis=0.25)
    # [8, 8*0.25] = [8, 2]
    check_vec(model, [8.0, 2.0])


def test_1d_has_only_main_direction():
    model = Exp(dim=1, integral_scale=3.0)
    # one direction: [I] = [3]
    check_vec(model, [3.0])


def test_single_anis_value_in_3d_applies_to_z():
    model = Exp(dim=3, integral_scale=6.0, anis=0.5)
    # e_y = 1, e_z = 0.5: [6, 6*1, 6*0.5] = [6, 6, 3]
    check_vec(model, [6.0, 6.0, 3.0])


def test_len_scale_list_sets_anisotropy():
    model = Exp(dim=3, len_scale=[10.0, 5.0, 2.0])
    scale = model.integral_scale
    # anis = [5/10, 2/10] = [0.5, 0.2], so [I, 0.5*I, 0.2*I]
    check_vec(model, [scale, scale * 0.5, scale * 0.2])


def test_integral_scale_list():
    model = Exp(dim=3, integral_scale=[12.0, 6.0, 3.0])
    # anis = [6/12, 3/12]: [12, 12*0.5, 12*0.25] = [12, 6, 3]
    check_vec(model, [12.0, 6.0, 3.0])


def test_rotation_does_not_change_scales_along_main_axes():
    model = Exp(dim=3, integral_scale=10.0, anis=[0.5, 0.2], angles=[0.4, 0.7, 1.1])
    # rotation does not enter the formula: [10, 10*0.5, 10*0.2] = [10, 5, 2]
    check_vec(model, [10.0, 5.0, 2.0])


def test_variance_and_nugget_do_not_enter():
    model = Exp(dim=3, var=9.0, nugget=2.0, integral_scale=5.0, anis=[2.0, 3.0])
    # [5, 5*2, 5*3] = [5, 10, 15]
    check_vec(model, [5.0, 10.0, 15.0])


def test_given_integral_scale_with_rescale():
    model = Exp(dim=3, integral_scale=5.0, rescale=2.0, anis=[0.4, 0.6])
    # the given integral scale is matched: [5, 5*0.4, 5*0.6] = [5, 2, 3]
    check_vec(model, [5.0, 2.0, 3.0])


def test_latlon_disables_anisotropy():
    model = Exp(latlon=True, integral_scale=0.2, anis=[0.5, 0.1])
    # anisotropy disabled and dim = 3: [0.2, 0.2, 0.2]
    check_vec(model, [0.2, 0.2, 0.2])

# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", expected "Bounds for the anisotropy ratios", since it is named for `anis` and `nugget_bounds` already covers the nugget.
# NOT SETTLED: the `integral_scale_vec` formula stops at index 2, so for models with more than three dimensions, should each further entry be `integral_scale*anis[i-1]`?
