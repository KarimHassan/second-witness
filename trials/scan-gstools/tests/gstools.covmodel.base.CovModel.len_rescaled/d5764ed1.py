import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Expo(CovModel):
    """Minimal user-defined model with an exponential correlation."""

    def cor(self, h):
        return np.exp(-np.abs(h))


class ExpoRescaled(Expo):
    """Model that sets its own default rescaling factor."""

    def default_rescale(self):
        return 4.0


def test_default_model_len_rescaled_equals_len_scale():
    model = Expo(len_scale=7.0)
    # no rescale given and no model-specific one, so 7 / 1 = 7
    assert model.len_rescaled == pytest.approx(7.0)


@pytest.mark.parametrize(
    "len_scale, rescale, expected",
    [
        (10.0, 2.0, 5.0),  # 10 / 2 = 5
        (3.0, 0.5, 6.0),  # 3 / 0.5 = 6
        (1.0, 8.0, 0.125),  # 1 / 8 = 0.125
        (2500.0, 1000.0, 2.5),  # 2500 / 1000 = 2.5
    ],
)
def test_len_rescaled_divides_len_scale_by_rescale(len_scale, rescale, expected):
    model = Expo(len_scale=len_scale, rescale=rescale)
    assert model.len_rescaled == pytest.approx(expected)


def test_rescale_does_not_change_len_scale():
    model = Expo(len_scale=10.0, rescale=2.0)
    # len_rescaled = 10 / 2 = 5, while len_scale stays 10
    assert model.len_rescaled == pytest.approx(5.0)
    assert model.len_scale == pytest.approx(10.0)


def test_model_specific_default_rescale_is_used():
    model = ExpoRescaled(len_scale=8.0)
    # 8 / 4 = 2
    assert model.len_rescaled == pytest.approx(2.0)


def test_explicit_rescale_replaces_model_default():
    model = ExpoRescaled(len_scale=8.0, rescale=2.0)
    # 8 / 2 = 4
    assert model.len_rescaled == pytest.approx(4.0)


def test_main_len_scale_is_used_for_multiple_len_scales():
    model = Expo(dim=3, len_scale=[12.0, 6.0, 3.0], rescale=3.0)
    # main length scale is 12, so 12 / 3 = 4
    assert model.len_rescaled == pytest.approx(4.0)


def test_anisotropy_does_not_affect_len_rescaled():
    model = Expo(dim=3, len_scale=9.0, anis=[0.5, 0.25], rescale=3.0)
    # main length scale is 9, so 9 / 3 = 3
    assert model.len_rescaled == pytest.approx(3.0)


def test_rotation_variance_and_nugget_do_not_affect_len_rescaled():
    model = Expo(
        dim=2, len_scale=6.0, angles=1.0, var=5.0, nugget=2.0, rescale=1.5
    )
    # 6 / 1.5 = 4
    assert model.len_rescaled == pytest.approx(4.0)


def test_len_rescaled_follows_updated_len_scale():
    model = Expo(len_scale=10.0, rescale=2.0)
    model.len_scale = 30.0
    # 30 / 2 = 15
    assert model.len_rescaled == pytest.approx(15.0)


def test_len_rescaled_with_integral_scale():
    model = Expo(integral_scale=5.0, rescale=2.0)
    # len_scale is recalculated from integral_scale, then divided by 2
    assert model.integral_scale == pytest.approx(5.0, rel=1e-3)
    assert model.len_rescaled == pytest.approx(model.len_scale / 2.0)


def test_len_rescaled_temporal_model():
    model = Expo(temporal=True, spatial_dim=2, len_scale=14.0, rescale=7.0)
    # 14 / 7 = 2
    assert model.len_rescaled == pytest.approx(2.0)


def test_len_rescaled_latlon_model():
    model = Expo(latlon=True, geo_scale=6371.0, len_scale=500.0, rescale=2.0)
    # 500 / 2 = 250, in the same unit as len_scale
    assert model.len_rescaled == pytest.approx(250.0)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.
