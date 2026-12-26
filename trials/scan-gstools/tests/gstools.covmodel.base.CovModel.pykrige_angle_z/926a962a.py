import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gau(CovModel):
    def cor(self, h):
        return np.exp(-(h**2))


def angle_z(angles, **kwargs):
    return Gau(dim=3, angles=angles, **kwargs).pykrige_angle_z


def test_no_rotation_gives_zero():
    # yaw = 0, so the rotation around z is 0 in any unit or sign convention
    assert angle_z([0.0, 0.0, 0.0]) == pytest.approx(0.0)


def test_default_angles_give_zero():
    # default angles = 0.0, so the rotation around z is 0
    assert Gau(dim=3).pykrige_angle_z == pytest.approx(0.0)


def test_pitch_only_has_no_rotation_around_z():
    # pure pitch rotates around y only, so the z angle is 0
    assert angle_z([0.0, 0.4, 0.0]) == pytest.approx(0.0)


def test_roll_only_has_no_rotation_around_z():
    # pure roll rotates around x only, so the z angle is 0
    assert angle_z([0.0, 0.0, 0.4]) == pytest.approx(0.0)


def test_yaw_gives_nonzero_angle():
    # yaw = 0.3 rad is a rotation around z, so the magnitude is greater than 0
    assert abs(angle_z([0.3, 0.0, 0.0])) > 1e-8


def test_angle_scales_linearly_with_yaw():
    # 0.4 rad = 2 * 0.2 rad, and a unit or sign conversion keeps the factor 2
    single = angle_z([0.2, 0.0, 0.0])
    double = angle_z([0.4, 0.0, 0.0])
    assert double == pytest.approx(2 * single)


def test_angle_is_additive_in_yaw():
    # 0.5 rad = 0.2 rad + 0.3 rad
    total = angle_z([0.5, 0.0, 0.0])
    parts = angle_z([0.2, 0.0, 0.0]) + angle_z([0.3, 0.0, 0.0])
    assert total == pytest.approx(parts)


def test_angle_independent_of_non_rotation_parameters():
    # var, len_scale, nugget and anis do not change the yaw of 0.3 rad
    reference = angle_z([0.3, 0.0, 0.0])
    changed = angle_z(
        [0.3, 0.0, 0.0],
        var=2.5,
        len_scale=7.0,
        nugget=0.4,
        anis=[0.5, 0.25],
    )
    assert changed == pytest.approx(reference)


def test_angle_is_a_finite_scalar():
    # one angle around one axis is a single finite number
    value = angle_z([0.3, 0.0, 0.0])
    assert np.ndim(value) == 0
    assert np.isfinite(value)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget.", I would expect "Bounds for the anisotropy ratios", since it appears copied from `nugget_bounds`.

# NOT SETTLED: `pykrige_angle_z` states no unit or sign convention (`angles` are in radians), so should it return yaw in degrees or radians, and with the same or opposite rotation direction?
