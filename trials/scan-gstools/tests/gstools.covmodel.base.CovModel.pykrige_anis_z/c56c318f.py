import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gau(CovModel):
    """Minimal concrete model, since CovModel is a base class."""

    def cor(self, h):
        return np.exp(-(h**2))


def ratio_z(**kwargs):
    kwargs.setdefault("dim", 3)
    return Gau(**kwargs).pykrige_anis_z


def test_returns_positive_finite_scalar():
    value = ratio_z(len_scale=10.0, anis=[0.5, 0.2])
    assert np.ndim(value) == 0
    assert np.isfinite(value)
    assert value > 0


def test_isotropic_default_model_has_ratio_one():
    # l_z = l_x = 1, so 1 / 1 = 1 in either orientation of the ratio
    assert ratio_z() == pytest.approx(1.0)


def test_isotropic_with_large_length_scale_has_ratio_one():
    # l_z = l_x = 250, so 250 / 250 = 1
    assert ratio_z(len_scale=250.0) == pytest.approx(1.0)


def test_anisotropy_only_in_y_leaves_z_ratio_one():
    # e_y = 0.25, e_z = 1, so l_z = l_x and the z ratio is 1
    assert ratio_z(len_scale=8.0, anis=[0.25, 1.0]) == pytest.approx(1.0)


@pytest.mark.parametrize("e_z", [0.2, 0.5, 3.0])
def test_anisotropy_in_z_gives_ratio_different_from_one(e_z):
    # l_z = e_z * l_x differs from l_x, so their ratio is not 1
    assert ratio_z(len_scale=10.0, anis=[1.0, e_z]) != pytest.approx(1.0)


def test_different_z_anisotropies_give_different_ratios():
    # e_z = 0.2 and e_z = 0.5 describe different z length scales
    first = ratio_z(anis=[1.0, 0.2])
    second = ratio_z(anis=[1.0, 0.5])
    assert first != pytest.approx(second)


def test_z_ratio_does_not_depend_on_y_anisotropy():
    # both models have e_z = l_z / l_x = 0.4
    first = ratio_z(anis=[1.0, 0.4])
    second = ratio_z(anis=[3.0, 0.4])
    assert first == pytest.approx(second)


def test_z_ratio_does_not_depend_on_main_length_scale():
    # e_z = 0.4 in both: l_z / l_x = 0.4 / 1 = 40 / 100
    first = ratio_z(len_scale=1.0, anis=[0.7, 0.4])
    second = ratio_z(len_scale=100.0, anis=[0.7, 0.4])
    assert first == pytest.approx(second)


def test_z_ratio_does_not_depend_on_var_or_nugget():
    first = ratio_z(anis=[0.7, 0.4])
    second = ratio_z(anis=[0.7, 0.4], var=5.0, nugget=2.0)
    assert first == pytest.approx(second)


def test_z_ratio_does_not_depend_on_rotation():
    first = ratio_z(anis=[0.7, 0.4])
    second = ratio_z(anis=[0.7, 0.4], angles=[0.3, 0.5, 0.7])
    assert first == pytest.approx(second)


def test_three_length_scales_match_equivalent_anis():
    # e_y = 5 / 10 = 0.5, e_z = 2 / 10 = 0.2
    first = ratio_z(len_scale=[10.0, 5.0, 2.0])
    second = ratio_z(len_scale=10.0, anis=[0.5, 0.2])
    assert first == pytest.approx(second)


def test_two_length_scales_use_latter_for_z():
    # l_y = l_z = 2, so e_y = e_z = 2 / 10 = 0.2
    first = ratio_z(len_scale=[10.0, 2.0])
    second = ratio_z(len_scale=10.0, anis=[0.2, 0.2])
    assert first == pytest.approx(second)


def test_single_anis_value_applies_to_z():
    # one value in 3D means e_y = 1 and e_z = 0.3
    first = ratio_z(anis=0.3)
    second = ratio_z(anis=[1.0, 0.3])
    assert first == pytest.approx(second)
    assert first != pytest.approx(1.0)


def test_latlon_model_has_ratio_one():
    # latlon disables anisotropy, so l_z = l_x and the ratio is 1
    assert Gau(latlon=True, anis=[0.5, 0.2]).pykrige_anis_z == pytest.approx(1.0)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already describes the nugget.

# NOT SETTLED: `pykrige_anis_z` has no formula; should it return e_z = l_z / l_x as `anis` does, or the inverse l_x / l_z (a stretching factor for PyKrige)?
# NOT SETTLED: the documentation calls this a 3D ratio; what should a 1D or 2D model return?
