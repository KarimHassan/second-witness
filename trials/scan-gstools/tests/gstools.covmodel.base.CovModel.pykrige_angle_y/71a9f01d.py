import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gau(CovModel):
    """Minimal concrete covariance model."""

    def cor(self, h):
        return np.exp(-(h**2))


def circ_diff(a, b):
    """Smallest signed difference between two angles in degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


def test_default_angles_give_zero_angle_y():
    model = Gau(dim=3)
    # no rotation: 0 rad = 0 deg
    assert circ_diff(model.pykrige_angle_y, 0.0) == pytest.approx(0.0, abs=1e-10)


def test_yaw_only_gives_zero_angle_y():
    model = Gau(dim=3, angles=0.7)
    # a single value is the yaw, so pitch = 0
    assert circ_diff(model.pykrige_angle_y, 0.0) == pytest.approx(0.0, abs=1e-10)


def test_roll_only_gives_zero_angle_y():
    model = Gau(dim=3, angles=[0.0, 0.0, 0.6])
    # (yaw, pitch, roll) = (0, 0, 0.6), so pitch = 0
    assert circ_diff(model.pykrige_angle_y, 0.0) == pytest.approx(0.0, abs=1e-10)


def test_yaw_and_roll_without_pitch_give_zero_angle_y():
    model = Gau(dim=3, angles=[0.4, 0.0, 0.6])
    # pitch = 0
    assert circ_diff(model.pykrige_angle_y, 0.0) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize(
    "pitch, degrees",
    [
        (np.pi / 6, 30.0),  # (pi/6) * 180/pi = 30
        (np.pi / 4, 45.0),  # (pi/4) * 180/pi = 45
        (np.pi / 3, 60.0),  # (pi/3) * 180/pi = 60
        (0.2, 11.459155902616464),  # 0.2 * 180/pi = 36/pi
    ],
)
def test_pitch_magnitude_in_degrees(pitch, degrees):
    model = Gau(dim=3, angles=[0.0, pitch, 0.0])
    result = model.pykrige_angle_y
    # the sign is not documented, so either direction is accepted
    error = min(
        abs(circ_diff(result, degrees)), abs(circ_diff(result, -degrees))
    )
    assert error == pytest.approx(0.0, abs=1e-8)


def test_opposite_pitch_gives_opposite_angle():
    pos = Gau(dim=3, angles=[0.0, 0.3, 0.0]).pykrige_angle_y
    neg = Gau(dim=3, angles=[0.0, -0.3, 0.0]).pykrige_angle_y
    # a rotation by -p undoes a rotation by p: angle(p) + angle(-p) = 0
    assert circ_diff(pos + neg, 0.0) == pytest.approx(0.0, abs=1e-8)


def test_angle_y_uses_pitch_not_yaw_or_roll():
    model = Gau(dim=3, angles=[0.1, 0.5, 0.9])
    # pitch = 0.5 rad; 0.5 * 180/pi = 28.64788975654116
    expected = 28.64788975654116
    result = model.pykrige_angle_y
    error = min(
        abs(circ_diff(result, expected)), abs(circ_diff(result, -expected))
    )
    assert error == pytest.approx(0.0, abs=1e-8)


def test_two_angles_are_yaw_and_pitch():
    model = Gau(dim=3, angles=[0.8, np.pi / 6])
    # second value is the pitch: (pi/6) * 180/pi = 30
    result = model.pykrige_angle_y
    error = min(abs(circ_diff(result, 30.0)), abs(circ_diff(result, -30.0)))
    assert error == pytest.approx(0.0, abs=1e-8)


def test_angle_y_independent_of_scale_parameters():
    plain = Gau(dim=3, angles=[0.2, 0.4, 0.6])
    scaled = Gau(
        dim=3,
        angles=[0.2, 0.4, 0.6],
        var=3.0,
        len_scale=10.0,
        nugget=0.5,
        anis=[0.5, 0.25],
    )
    # the rotation angle does not depend on variance, lengths or nugget
    assert circ_diff(
        scaled.pykrige_angle_y, plain.pykrige_angle_y
    ) == pytest.approx(0.0, abs=1e-10)


# NOT SETTLED: the documentation of pykrige_angle_y gives no unit (degrees was assumed from PyKrige's API) and no sign convention; should a positive pitch give a positive or a negative PyKrige angle about y?
