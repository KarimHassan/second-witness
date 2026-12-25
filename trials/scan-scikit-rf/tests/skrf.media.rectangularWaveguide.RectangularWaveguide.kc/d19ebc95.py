import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

A = 2.54e-3  # WR-10 width, 100 mil = 2.54 mm
B = 1.27e-3  # WR-10 height, 50 mil = 1.27 mm


def make_frequency():
    return Frequency(75, 110, 5, unit="ghz")


def test_kc_te10_wr10():
    wg = RectangularWaveguide(make_frequency(), a=A, b=B)
    # sqrt((1*pi/2.54e-3)^2 + 0) = pi/2.54e-3 ~= 1236.8475 rad/m
    assert wg.kc == pytest.approx(np.pi / 2.54e-3, rel=1e-12)
    assert wg.kc == pytest.approx(1236.8475, rel=1e-6)


def test_kc_default_dimensions_and_mode():
    wg = RectangularWaveguide(make_frequency())
    # a = 1, m = 1, n = 0: kc = pi/1 ~= 3.14159265 rad/m
    assert wg.kc == pytest.approx(np.pi, rel=1e-12)


def test_kc_default_height_is_half_width():
    wg = RectangularWaveguide(make_frequency(), a=A, m=0, n=1)
    # b = a/2 = 1.27e-3: kc = pi/1.27e-3 ~= 2473.6950 rad/m
    assert wg.kc == pytest.approx(np.pi / 1.27e-3, rel=1e-12)


def test_kc_te20():
    wg = RectangularWaveguide(make_frequency(), a=A, b=B, m=2, n=0)
    # 2*pi/2.54e-3 ~= 2473.6950 rad/m
    assert wg.kc == pytest.approx(2 * np.pi / 2.54e-3, rel=1e-12)


def test_kc_te01_explicit_height():
    wg = RectangularWaveguide(make_frequency(), a=A, b=1.0e-3, m=0, n=1)
    # pi/1.0e-3 ~= 3141.5927 rad/m
    assert wg.kc == pytest.approx(np.pi / 1.0e-3, rel=1e-12)


@pytest.mark.parametrize("mode_type", ["te", "tm"])
def test_kc_mode_11(mode_type):
    wg = RectangularWaveguide(
        make_frequency(), a=A, b=B, m=1, n=1, mode_type=mode_type, model="marcuvitz"
    )
    # sqrt(1236.8475^2 + 2473.6950^2) = 1236.8475*sqrt(5) ~= 2765.675 rad/m
    assert wg.kc == pytest.approx(np.sqrt(5) * np.pi / 2.54e-3, rel=1e-12)
    assert wg.kc == pytest.approx(2765.675, rel=1e-6)


def test_kc_pythagorean_mode():
    wg = RectangularWaveguide(
        make_frequency(), a=np.pi, b=np.pi, m=3, n=4, model="marcuvitz"
    )
    # sqrt((3*pi/pi)^2 + (4*pi/pi)^2) = sqrt(9 + 16) = 5
    assert wg.kc == pytest.approx(5.0, rel=1e-12)


def test_kc_height_larger_than_half_width():
    wg = RectangularWaveguide(
        make_frequency(), a=0.02, b=0.015, m=2, n=3, model="marcuvitz"
    )
    # kx = 2*pi/0.02 = 100*pi; ky = 3*pi/0.015 = 200*pi
    # kc = sqrt(100^2 + 200^2)*pi = 100*sqrt(5)*pi ~= 702.4815 rad/m
    assert wg.kc == pytest.approx(100 * np.sqrt(5) * np.pi, rel=1e-12)


def test_kc_is_root_sum_square_of_kx_and_ky():
    wg = RectangularWaveguide(
        make_frequency(), a=A, b=B, m=3, n=2, model="marcuvitz"
    )
    # kx = 3*pi/2.54e-3; ky = 2*pi/1.27e-3 = 4*pi/2.54e-3
    # kc = sqrt(3^2 + 4^2)*pi/2.54e-3 = 5*pi/2.54e-3 ~= 6184.2375 rad/m
    assert wg.kc == pytest.approx(5 * np.pi / 2.54e-3, rel=1e-12)
    assert wg.kc == pytest.approx(np.sqrt(wg.kx**2 + wg.ky**2), rel=1e-12)


def test_kc_is_a_number():
    wg = RectangularWaveguide(make_frequency(), a=A, b=B)
    # kc depends only on m, n, a and b, so it is a single value
    assert np.ndim(wg.kc) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ep_r": 2.1},
        {"mu_r": 3.0},
        {"ep_r": 2.1 - 0.01j},
        {"rho": 0},
        {"rho": None},
        {"roughness": 1e-6},
        {"model": "marcuvitz"},
        {"dielectric": {"ep_r": 4.0, "mu_r": 2.0}},
        {"wall_a": {"sigma": 16e6}, "wall_b": {"sigma": 41e6}},
    ],
)
def test_kc_independent_of_materials_and_loss_model(kwargs):
    wg = RectangularWaveguide(make_frequency(), a=A, b=B, **kwargs)
    # kc is purely geometric: pi/2.54e-3 ~= 1236.8475 rad/m
    assert wg.kc == pytest.approx(np.pi / 2.54e-3, rel=1e-12)


def test_kc_independent_of_frequency():
    low = RectangularWaveguide(Frequency(1, 2, 3, unit="ghz"), a=A, b=B)
    high = RectangularWaveguide(Frequency(200, 300, 7, unit="ghz"), a=A, b=B)
    # both equal pi/2.54e-3 ~= 1236.8475 rad/m, below or above cutoff
    assert low.kc == pytest.approx(np.pi / 2.54e-3, rel=1e-12)
    assert high.kc == pytest.approx(np.pi / 2.54e-3, rel=1e-12)
