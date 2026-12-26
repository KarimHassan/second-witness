import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    def cor(self, h):
        return np.exp(-np.abs(h))


ROLLS = [0.1, 0.5, 1.2, -0.3, -1.0]


def angle_x(yaw, pitch, roll, **kwargs):
    model = Exp(dim=3, angles=[yaw, pitch, roll], **kwargs)
    return model.pykrige_angle_x


def test_no_rotation_gives_zero():
    # roll = 0, and zero is zero in any unit and with either sign
    assert angle_x(0.0, 0.0, 0.0) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "yaw, pitch",
    [(0.7, 0.0), (0.0, 0.4), (0.7, 0.4), (-1.1, -0.2)],
)
def test_yaw_and_pitch_alone_give_no_x_rotation(yaw, pitch):
    # rotation around x is the roll, which is 0 here
    assert angle_x(yaw, pitch, 0.0) == pytest.approx(0.0)


@pytest.mark.parametrize("roll", ROLLS)
def test_magnitude_is_the_roll_angle(roll):
    value = angle_x(0.0, 0.0, roll)
    # the unit and sign are not documented, so accept
    # |roll| (radians) or |roll| * 180 / pi (degrees)
    radians = abs(roll)
    degrees = abs(roll) * 180.0 / np.pi
    assert abs(value) == pytest.approx(radians) or abs(value) == pytest.approx(
        degrees
    )


@pytest.mark.parametrize("roll", ROLLS)
def test_value_does_not_depend_on_yaw_or_pitch(roll):
    # the x angle belongs to the roll only
    assert angle_x(0.8, -0.4, roll) == pytest.approx(angle_x(0.0, 0.0, roll))


def test_opposite_rolls_give_opposite_angles():
    # f(-0.6) = -f(0.6) for either sign convention and either unit
    assert angle_x(0.0, 0.0, -0.6) == pytest.approx(-angle_x(0.0, 0.0, 0.6))


def test_angle_scales_with_roll():
    # 0.8 = 2 * 0.4, so the returned angle must double in either unit
    assert angle_x(0.0, 0.0, 0.8) == pytest.approx(
        2.0 * angle_x(0.0, 0.0, 0.4)
    )


def test_independent_of_scales_and_variance():
    # a rotation angle does not change with lengths, variance or nugget
    plain = angle_x(0.2, 0.3, 0.4)
    scaled = angle_x(
        0.2, 0.3, 0.4, var=3.0, len_scale=10.0, anis=[0.5, 0.2], nugget=1.0
    )
    assert scaled == pytest.approx(plain)


# NOT SETTLED: the docstring of pykrige_angle_x gives no unit, so is the angle returned in radians (like `angles`) or in degrees?
# NOT SETTLED: the sign and rotation convention relative to the GSTools roll angle is not stated, so should a positive roll give a positive or a negative PyKrige x angle?
