import numpy as np
import pytest

from pvlib.solarposition import declination_cooper69


# Documented sine form (degrees), converted to radians as the warning requires:
#   delta = 23.45 * sin(2*pi/365 * (n + 284))


@pytest.mark.parametrize(
    "day, expected_deg",
    [
        # 360*(1+284)/365 = 281.0959 deg; 23.45*sin(281.0959) = -23.0116
        (1, 23.45 * np.sin(2 * np.pi * 285 / 365)),
        # 360*(81+284)/365 = 360 deg; 23.45*sin(360) = 0
        (81, 0.0),
        # 360*(172+284)/365 = 449.7534 deg; 23.45*cos(0.2466) = 23.4498
        (172, 23.45 * np.cos(2 * np.pi * 0.25 / 365)),
        # 360*(355+284)/365 = 630.2466 deg; -23.45*cos(0.2466) = -23.4498
        (355, -23.45 * np.cos(2 * np.pi * 0.25 / 365)),
        # 360*(365+284)/365 = 640.1096 deg; 23.45*sin(280.1096) = -23.0859
        (365, 23.45 * np.sin(2 * np.pi * 649 / 365)),
    ],
)
def test_declination_on_selected_days(day, expected_deg):
    expected = expected_deg * np.pi / 180
    assert declination_cooper69(day) == pytest.approx(expected, abs=1e-10)


def test_returns_radians_at_maximum():
    # n + 284 = 1.25*365 = 456.25, so n = 172.25 and sin = 1
    # 23.45 deg * pi/180 = 0.409280 rad
    expected = 23.45 * np.pi / 180
    assert declination_cooper69(172.25) == pytest.approx(expected, abs=1e-10)


def test_minimum():
    # n + 284 = 1.75*365 = 638.75, so n = 354.75 and sin = -1
    # -23.45 deg * pi/180 = -0.409280 rad
    expected = -23.45 * np.pi / 180
    assert declination_cooper69(354.75) == pytest.approx(expected, abs=1e-10)


def test_second_zero_crossing():
    # n + 284 = 1.5*365 = 547.5, so n = 263.5 and sin(3*pi) = 0
    assert declination_cooper69(263.5) == pytest.approx(0.0, abs=1e-10)


def test_period_is_365_days():
    days = np.array([1.0, 50.0, 100.0, 200.0, 300.0])
    # sin(2*pi/365*(n + 365 + 284)) = sin(2*pi/365*(n + 284) + 2*pi)
    np.testing.assert_allclose(
        declination_cooper69(days + 365),
        declination_cooper69(days),
        rtol=0,
        atol=1e-10,
    )


def test_array_input_matches_equation():
    days = np.arange(1, 367)
    # 23.45 * sin(2*pi*(n + 284)/365) degrees, times pi/180
    expected = 23.45 * np.sin(2 * np.pi * (days + 284) / 365) * np.pi / 180
    result = declination_cooper69(days)
    assert np.shape(result) == (366,)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-10)


def test_amplitude_within_documented_range():
    days = np.arange(1, 367)
    # |delta| <= 23.45 * pi/180 = 0.409280 rad
    assert np.all(np.abs(declination_cooper69(days)) <= 23.45 * np.pi / 180 + 1e-12)


# LOOKS WRONG: the docstring states that 23.45 sin(2π/365 (n+284)) equals -23.45 cos(2π/365 (n+10)), but the cosine form equals a sine with offset n+283.75, so they should not be presented as identical (at n=81 the sine form gives 0 and the cosine form about -0.10 degrees); these tests follow the sine form.
