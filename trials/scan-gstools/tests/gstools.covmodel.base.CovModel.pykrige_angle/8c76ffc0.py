import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class ExpModel(CovModel):
    """Minimal concrete model: the base class needs a correlation function."""

    def cor(self, h):
        return np.exp(-np.abs(h))


def test_pykrige_angle_is_a_finite_real_scalar():
    value = ExpModel(dim=2, angles=0.3).pykrige_angle
    # a single 2D rotation angle: one real number, not a vector
    assert np.ndim(value) == 0
    assert np.isrealobj(value)
    assert np.isfinite(value)


def test_pykrige_angle_of_unrotated_model_is_zero():
    value = ExpModel(dim=2, angles=0.0).pykrige_angle
    # no rotation: 0 rad = 0 deg, and -0 = 0
    assert value == pytest.approx(0.0, abs=1e-12)


def test_pykrige_angle_default_angles_is_zero():
    value = ExpModel(dim=2).pykrige_angle
    # documented default angles = 0.0, so the rotation is 0
    assert value == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("angle", [0.2, 0.7, 1.2])
def test_pykrige_angle_of_rotated_model_is_not_zero(angle):
    value = ExpModel(dim=2, angles=angle).pykrige_angle
    # a rotated model must not report the same angle as an unrotated one
    unrotated = ExpModel(dim=2, angles=0.0).pykrige_angle
    assert not np.isclose(value, unrotated)


def test_pykrige_angle_distinguishes_different_rotations():
    first = ExpModel(dim=2, angles=0.2).pykrige_angle
    second = ExpModel(dim=2, angles=0.5).pykrige_angle
    # 0.2 rad and 0.5 rad are different rotations
    assert not np.isclose(first, second)


def test_pykrige_angle_scalar_and_list_input_agree():
    from_scalar = ExpModel(dim=2, angles=0.4).pykrige_angle
    from_list = ExpModel(dim=2, angles=[0.4]).pykrige_angle
    # 2D has one rotation angle, so 0.4 and [0.4] describe the same model
    assert from_list == pytest.approx(from_scalar)


def test_pykrige_angle_does_not_depend_on_variance_length_or_nugget():
    plain = ExpModel(dim=2, angles=0.6).pykrige_angle
    scaled = ExpModel(
        dim=2, angles=0.6, var=4.0, len_scale=25.0, nugget=1.5
    ).pykrige_angle
    # same rotation of 0.6 rad in both models
    assert scaled == pytest.approx(plain)


def test_pykrige_angle_access_leaves_model_angles_unchanged():
    model = ExpModel(dim=2, angles=0.3)
    first = model.pykrige_angle
    second = model.pykrige_angle
    assert second == pytest.approx(first)
    # model angles stay in radians as given: 0.3
    np.testing.assert_allclose(model.angles, [0.3])


# NOT SETTLED: "2D rotation angle for pykrige" gives no unit, sense or reference axis; should it be in degrees or radians, and counterclockwise from the x-axis (same sign as `angles`) or otherwise?
