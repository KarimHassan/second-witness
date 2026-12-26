import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gau(CovModel):
    """Minimal concrete model with a Gaussian correlation."""

    def cor(self, h):
        return np.exp(-(h**2))


def assert_anis(model, expected):
    assert isinstance(model.anis, np.ndarray)
    assert model.anis.shape == (len(expected),)
    np.testing.assert_allclose(model.anis, expected, rtol=1e-5)


@pytest.mark.parametrize(
    "dim, expected",
    [
        (2, [1.0]),  # default ratio 1 for the single transversal direction
        (3, [1.0, 1.0]),  # default ratio 1 for y and z
    ],
)
def test_default_is_isotropic(dim, expected):
    assert_anis(Gau(dim=dim), expected)


def test_one_dimension_has_no_transversal_ratios():
    # dim - 1 = 0 transversal directions
    assert_anis(Gau(dim=1), [])


def test_2d_scalar_anis():
    # e_y = 0.5 as given
    assert_anis(Gau(dim=2, anis=0.5), [0.5])


def test_3d_two_anis_values():
    # [e_y, e_z] = [0.5, 0.25] as given
    assert_anis(Gau(dim=3, anis=[0.5, 0.25]), [0.5, 0.25])


def test_3d_single_anis_value_sets_e_y_to_one():
    # one value in 3D: e_y = 1, e_z = 0.3
    assert_anis(Gau(dim=3, anis=0.3), [1.0, 0.3])


def test_3d_single_element_anis_list_sets_e_y_to_one():
    # one value in 3D: e_y = 1, e_z = 2.0
    assert_anis(Gau(dim=3, anis=[2.0]), [1.0, 2.0])


def test_anis_is_independent_of_scalar_len_scale():
    # anis holds ratios, so len_scale = 10 does not change [0.5, 0.25]
    assert_anis(Gau(dim=3, len_scale=10.0, anis=[0.5, 0.25]), [0.5, 0.25])


def test_2d_len_scale_list():
    # e_y = 5 / 10 = 0.5
    assert_anis(Gau(dim=2, len_scale=[10.0, 5.0]), [0.5])


def test_3d_len_scale_three_values():
    # e_y = 5 / 10 = 0.5, e_z = 2 / 10 = 0.2
    assert_anis(Gau(dim=3, len_scale=[10.0, 5.0, 2.0]), [0.5, 0.2])


def test_3d_len_scale_two_values_used_for_both_transversal():
    # e_y = e_z = 4 / 10 = 0.4
    assert_anis(Gau(dim=3, len_scale=[10.0, 4.0]), [0.4, 0.4])


def test_ratios_larger_than_one():
    # e_y = 6 / 2 = 3, e_z = 8 / 2 = 4
    assert_anis(Gau(dim=3, len_scale=[2.0, 6.0, 8.0]), [3.0, 4.0])


def test_multiple_len_scales_override_anis():
    # anis is ignored: e_y = 5 / 10 = 0.5, e_z = 2 / 10 = 0.2
    model = Gau(dim=3, len_scale=[10.0, 5.0, 2.0], anis=[7.0, 9.0])
    assert_anis(model, [0.5, 0.2])


def test_rescale_does_not_change_ratios():
    # common factor cancels: (5 / 3) / (10 / 3) = 0.5, (2 / 3) / (10 / 3) = 0.2
    model = Gau(dim=3, len_scale=[10.0, 5.0, 2.0], rescale=3.0)
    assert_anis(model, [0.5, 0.2])


def test_rotation_does_not_change_ratios():
    # ratios refer to the main axes: [0.5, 0.25] regardless of angles
    model = Gau(dim=3, anis=[0.5, 0.25], angles=[0.3, 0.2, 0.1])
    assert_anis(model, [0.5, 0.25])


def test_scalar_integral_scale_keeps_anis():
    # integral_scale replaces only the length scale, ratios stay [0.5, 0.25]
    model = Gau(dim=3, integral_scale=4.0, anis=[0.5, 0.25])
    assert_anis(model, [0.5, 0.25])


def test_integral_scale_list():
    # length scales are proportional to integral scales:
    # e_y = 5 / 10 = 0.5, e_z = 2 / 10 = 0.2
    model = Gau(dim=3, integral_scale=[10.0, 5.0, 2.0])
    assert_anis(model, [0.5, 0.2])


def test_latlon_disables_anis():
    # latlon: dim = 3 and no anisotropy, so [1, 1]
    assert_anis(Gau(latlon=True, anis=[0.5, 0.25]), [1.0, 1.0])


def test_latlon_disables_anis_from_len_scale_list():
    # latlon: anisotropy disabled, so [1, 1]
    assert_anis(Gau(latlon=True, len_scale=[10.0, 5.0, 2.0]), [1.0, 1.0])


def test_latlon_temporal_disables_spatial_anis():
    # dim = 3 + 1 = 4, so 3 ratios; the two spatial ones must be 1
    model = Gau(latlon=True, temporal=True, anis=[0.5, 0.25, 0.1])
    assert model.anis.shape == (3,)
    np.testing.assert_allclose(model.anis[:2], [1.0, 1.0])


def test_temporal_spatial_dim_len_scale_list():
    # dim = 2 + 1 = 3: e_y = 5 / 10 = 0.5, e_t = 2 / 10 = 0.2
    model = Gau(temporal=True, spatial_dim=2, len_scale=[10.0, 5.0, 2.0])
    assert_anis(model, [0.5, 0.2])


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", expected "Bounds for the anisotropy ratios", since it appears to be a copy of the `nugget_bounds` text.

# NOT SETTLED: With latlon=True and temporal=True, "anisotropy will be disabled" does not say whether the time-axis ratio is also reset to 1; should it be kept or reset?
