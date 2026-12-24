import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69


def expected_radians(n):
    # Documented sine form (in degrees), converted to radians
    return np.deg2rad(23.45 * np.sin(2 * np.pi / 365 * (n + 284)))


@pytest.mark.parametrize(
    "day, degrees",
    [
        # 360*(1+284)/365 = 281.0959 deg; sin = -0.981306; *23.45 = -23.0116
        (1, -23.0116),
        # 360*(17+284)/365 = 296.8767 deg; sin = -0.891969; *23.45 = -20.917
        (17, -20.917),
        # 360*(47+284)/365 = 326.4658 deg; sin = -0.552450; *23.45 = -12.955
        (47, -12.955),
        # (162+284)-365 = 81; 360*81/365 = 79.8904 deg; sin = 0.984474; *23.45 = 23.086
        (162, 23.086),
        # (172+284)-365 = 91; 360*91/365 = 89.7534 deg; sin = 0.999991; *23.45 = 23.4498
        (172, 23.4498),
        # (355+284)-365 = 274; 360*274/365 = 270.2466 deg; sin = -0.999991; *23.45 = -23.4498
        (355, -23.4498),
    ],
)
def test_known_days(day, degrees):
    assert declination_cooper69(day) == pytest.approx(np.deg2rad(degrees), abs=2e-5)


def test_zero_crossing_day_81():
    # 81+284 = 365; sin(2*pi) = 0
    assert declination_cooper69(81) == pytest.approx(0.0, abs=1e-12)


def test_matches_sine_equation_for_every_day():
    days = np.arange(1, 366)
    # 23.45*sin(2*pi*(n+284)/365), then degrees * pi/180
    np.testing.assert_allclose(
        declination_cooper69(days), expected_radians(days), rtol=0, atol=1e-12
    )


def test_returns_radians_within_amplitude():
    result = declination_cooper69(np.arange(1, 366))
    # 23.45 * pi/180 = 0.409279 rad
    assert np.max(np.abs(result)) <= 23.45 * np.pi / 180 + 1e-12
    assert np.max(np.abs(result)) > 0.409


def test_period_is_365_days():
    days = np.array([1, 100, 200, 300])
    # sin((n+365+284)*2*pi/365) = sin((n+284)*2*pi/365 + 2*pi)
    np.testing.assert_allclose(
        declination_cooper69(days + 365),
        declination_cooper69(days),
        rtol=0,
        atol=1e-12,
    )


def test_array_input_preserves_shape():
    days = np.array([[1, 81], [172, 355]])
    result = declination_cooper69(days)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected_radians(days), rtol=0, atol=1e-12)


# LOOKS WRONG: the docstring equates 23.45 sin(2*pi/365*(n+284)) with -23.45 cos(2*pi/365*(n+10)), but they are not identical; the cosine form equals a sine with n+283.75, so it should use n+10.25 or be called approximate (they differ by up to about 0.1 degrees).
