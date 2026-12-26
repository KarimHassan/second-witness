import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gau(CovModel):
    """Minimal concrete model: Gaussian correlation."""

    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float) ** 2)


def assert_isotropic(model, expected):
    result = model.is_isotropic
    assert isinstance(result, (bool, np.bool_))
    assert bool(result) is expected


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_default_model_is_isotropic(dim):
    # default anis = 1.0, so every direction has the same length scale
    assert_isotropic(Gau(dim=dim), True)


@pytest.mark.parametrize(
    "dim, len_scale",
    [
        (2, [3.0, 3.0]),  # e_y = 3/3 = 1
        (3, [3.0, 3.0, 3.0]),  # e_y = 3/3 = 1, e_z = 3/3 = 1
        (3, [2.5, 2.5]),  # latter used for both: e_y = e_z = 2.5/2.5 = 1
    ],
)
def test_equal_length_scales_are_isotropic(dim, len_scale):
    assert_isotropic(Gau(dim=dim, len_scale=len_scale), True)


@pytest.mark.parametrize(
    "dim, len_scale",
    [
        (2, [4.0, 2.0]),  # e_y = 2/4 = 0.5
        (3, [4.0, 2.0]),  # e_y = e_z = 2/4 = 0.5
        (3, [4.0, 4.0, 2.0]),  # e_y = 4/4 = 1, e_z = 2/4 = 0.5
        (3, [4.0, 2.0, 4.0]),  # e_y = 2/4 = 0.5, e_z = 4/4 = 1
        (3, [2.0, 4.0, 4.0]),  # e_y = e_z = 4/2 = 2
    ],
)
def test_different_length_scales_are_anisotropic(dim, len_scale):
    assert_isotropic(Gau(dim=dim, len_scale=len_scale), False)


@pytest.mark.parametrize(
    "dim, anis",
    [
        (2, 0.5),  # e_y = 0.5
        (2, 2.0),  # e_y = 2
        (3, 0.5),  # single value in 3D: e_y = 1, e_z = 0.5
        (3, [0.5, 1.0]),  # e_y = 0.5, e_z = 1
        (3, [2.0, 0.5]),  # mean is not 1 and product is 1, but neither ratio is 1
    ],
)
def test_non_unit_anisotropy_ratio_is_anisotropic(dim, anis):
    assert_isotropic(Gau(dim=dim, anis=anis), False)


def test_multiple_length_scales_override_anis():
    # anis is ignored: e_y = e_z = 2/2 = 1
    model = Gau(dim=3, len_scale=[2.0, 2.0, 2.0], anis=[0.5, 0.2])
    assert_isotropic(model, True)


@pytest.mark.parametrize("dim, angles", [(2, 0.7), (3, [0.3, 0.5, 0.9])])
def test_rotating_equal_length_scales_stays_isotropic(dim, angles):
    # all ratios are 1, so the correlation depends on distance only,
    # and rotation does not change distance
    assert_isotropic(Gau(dim=dim, angles=angles), True)


@pytest.mark.parametrize("dim, angles", [(2, 0.7), (3, [0.3, 0.5, 0.9])])
def test_rotated_anisotropic_model_is_anisotropic(dim, angles):
    # a ratio of 0.5 remains a directional difference after rotation
    assert_isotropic(Gau(dim=dim, anis=0.5, angles=angles), False)


def test_latlon_disables_anisotropy():
    # documented: with latlon=True anisotropy is disabled
    assert_isotropic(Gau(latlon=True, anis=[0.5, 0.2]), True)


def test_temporal_with_unit_ratios_is_isotropic():
    # spatial_dim 2 + time = dim 3, all ratios 1
    assert_isotropic(Gau(temporal=True, spatial_dim=2), True)


def test_temporal_with_different_time_scale_is_anisotropic():
    # metric model in (x, y, t): e_y = 4/4 = 1, e_t = 2/4 = 0.5
    model = Gau(temporal=True, spatial_dim=2, len_scale=[4.0, 4.0, 2.0])
    assert_isotropic(model, False)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget.", I would expect "Bounds for the anisotropy ratios", because `nugget_bounds` already covers the nugget.

# NOT SETTLED: With latlon=True and temporal=True, "anisotropy will be disabled" may or may not cover the time axis; should a time ratio other than 1 make `is_isotropic` False?
