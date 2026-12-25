import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide


def make_freq():
    return Frequency(75, 110, 11, unit="GHz")


def test_ky_is_zero_for_default_te10_mode():
    wg = RectangularWaveguide(make_freq(), a=2.54e-3)
    # default n = 0: ky = 0 * pi / 1.27e-3 = 0
    assert wg.ky == 0


def test_ky_with_default_width_and_height():
    wg = RectangularWaveguide(make_freq(), m=0, n=1)
    # a = 1, b = a/2 = 0.5: ky = 1 * pi / 0.5 = 2*pi = 6.283185...
    assert wg.ky == pytest.approx(6.283185307179586, rel=1e-12)


def test_ky_height_defaults_to_half_width():
    wg = RectangularWaveguide(make_freq(), a=2.54e-3, m=0, n=1)
    # b = 2.54e-3 / 2 = 1.27e-3: ky = pi / 1.27e-3 = 2473.695... rad/m
    assert wg.ky == pytest.approx(np.pi / 1.27e-3, rel=1e-12)


def test_ky_uses_explicit_height():
    wg = RectangularWaveguide(make_freq(), a=22.86e-3, b=10.16e-3, m=0, n=1)
    # ky = pi / 10.16e-3 = 309.2118... rad/m
    assert wg.ky == pytest.approx(np.pi / 10.16e-3, rel=1e-12)


@pytest.mark.parametrize(
    "n, expected",
    [
        (1, 1 * np.pi / 2e-3),  # 1 * pi / 2e-3 = 1570.796...
        (2, 2 * np.pi / 2e-3),  # 2 * pi / 2e-3 = 3141.592...
        (3, 3 * np.pi / 2e-3),  # 3 * pi / 2e-3 = 4712.388...
        (7, 7 * np.pi / 2e-3),  # 7 * pi / 2e-3 = 10995.574...
    ],
)
def test_ky_scales_linearly_with_n(n, expected):
    wg = RectangularWaveguide(make_freq(), a=5e-3, b=2e-3, m=0, n=n)
    assert wg.ky == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("mode_type", ["te", "tm"])
@pytest.mark.parametrize("m", [1, 2, 5])
def test_ky_independent_of_m_and_mode_type(mode_type, m):
    wg = RectangularWaveguide(
        make_freq(), a=4e-3, b=3e-3, mode_type=mode_type, m=m, n=2,
        model="marcuvitz",
    )
    # ky = 2 * pi / 3e-3 = 2094.395...
    assert wg.ky == pytest.approx(2 * np.pi / 3e-3, rel=1e-12)


def test_ky_height_larger_than_width():
    wg = RectangularWaveguide(make_freq(), a=1e-3, b=4e-3, m=0, n=1)
    # ky = pi / 4e-3 = 785.398...
    assert wg.ky == pytest.approx(np.pi / 4e-3, rel=1e-12)


def test_ky_independent_of_filling_and_walls():
    wg = RectangularWaveguide(
        make_freq(), a=4e-3, b=2e-3, m=0, n=1,
        ep_r=2.2 - 0.01j, mu_r=1.5, rho=None,
    )
    # geometry only: ky = pi / 2e-3 = 1570.796...
    assert wg.ky == pytest.approx(np.pi / 2e-3, rel=1e-12)


def test_ky_independent_of_frequency():
    low = Frequency(1, 2, 3, unit="GHz")
    high = Frequency(200, 300, 7, unit="GHz")
    wg_low = RectangularWaveguide(low, a=4e-3, b=2e-3, m=0, n=1)
    wg_high = RectangularWaveguide(high, a=4e-3, b=2e-3, m=0, n=1)
    # both: ky = pi / 2e-3 = 1570.796...
    assert wg_low.ky == pytest.approx(np.pi / 2e-3, rel=1e-12)
    assert wg_high.ky == pytest.approx(np.pi / 2e-3, rel=1e-12)


def test_ky_is_a_real_scalar():
    wg = RectangularWaveguide(make_freq(), a=4e-3, b=2e-3, m=0, n=1)
    assert np.ndim(wg.ky) == 0
    assert np.isrealobj(wg.ky)
