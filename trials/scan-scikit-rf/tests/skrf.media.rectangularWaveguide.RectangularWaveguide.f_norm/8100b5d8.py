import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

C = 299792458.0  # speed of light in vacuum, m/s
A = 22.86e-3  # WR-90 width, m
B = 10.16e-3  # WR-90 height, m


def x_band():
    return Frequency(8, 12, 5, unit="GHz")


F_X = np.array([8e9, 9e9, 10e9, 11e9, 12e9])


def check(wg, expected):
    np.testing.assert_allclose(wg.f_norm, expected, rtol=1e-8, atol=0)


def test_te10_air_filled_values():
    wg = RectangularWaveguide(x_band(), a=A, b=B)
    # fc = c/(2a) = 299792458/0.04572 = 6.5571403762e9 Hz
    # f_norm = f/fc = about [1.2200, 1.3725, 1.5251, 1.6776, 1.8301]
    check(wg, F_X / (C / (2 * A)))


def test_one_entry_per_frequency_point():
    wg = RectangularWaveguide(x_band(), a=A, b=B)
    # 5 frequency points give 5 values
    assert np.shape(wg.f_norm) == (5,)


def test_default_width_is_one_metre():
    wg = RectangularWaveguide(Frequency(1, 2, 3, unit="GHz"))
    # a = 1 m: fc = c/2 = 149896229 Hz; f = [1, 1.5, 2] GHz
    check(wg, np.array([1e9, 1.5e9, 2e9]) / 149896229.0)


def test_te20():
    wg = RectangularWaveguide(x_band(), a=A, b=B, m=2, n=0)
    # fc = (c/2)*(2/a) = c/a = 13.114e9 Hz
    check(wg, F_X / (C / A))


def test_te01_explicit_height():
    wg = RectangularWaveguide(x_band(), a=A, b=B, m=0, n=1)
    # fc = c/(2b) = 299792458/0.02032 = 14.754e9 Hz
    check(wg, F_X / (C / (2 * B)))


def test_te01_default_height_is_half_width():
    wg = RectangularWaveguide(x_band(), a=A, m=0, n=1)
    # b = a/2: fc = c/(2b) = c/a
    check(wg, F_X / (C / A))


@pytest.mark.parametrize("mode_type", ["te", "tm"])
def test_mode_with_both_indices_nonzero(mode_type):
    wg = RectangularWaveguide(x_band(), a=A, b=B, mode_type=mode_type, m=1, n=1,
                              model="marcuvitz")
    # fc = (c/2)*sqrt((1/a)^2 + (1/b)^2) = 16.145e9 Hz
    check(wg, F_X / (C / 2 * np.sqrt((1 / A) ** 2 + (1 / B) ** 2)))


def test_dielectric_filling_through_ep_r():
    wg = RectangularWaveguide(x_band(), a=A, b=B, ep_r=2.25)
    # fc = c/(2a*sqrt(2.25)) = c/(3a), so f_norm is 1.5 times the air value
    check(wg, F_X / (C / (3 * A)))


def test_magnetic_filling_through_mu_r():
    wg = RectangularWaveguide(x_band(), a=A, b=B, mu_r=4)
    # fc = c/(2a*sqrt(4)) = c/(4a)
    check(wg, F_X / (C / (4 * A)))


def test_filling_through_dielectric_dict():
    wg = RectangularWaveguide(x_band(), a=A, b=B,
                              dielectric={"ep_r": 2.25, "mu_r": 4})
    # fc = c/(2a*sqrt(2.25*4)) = c/(6a)
    check(wg, F_X / (C / (6 * A)))


def test_equals_one_at_cutoff_and_two_at_twice_cutoff():
    fc = C / (2 * A)  # 6.5571403762e9 Hz
    wg = RectangularWaveguide(Frequency(fc, 2 * fc, 2, unit="Hz"), a=A, b=B)
    # f = [fc, 2fc], so f/fc = [1, 2]
    check(wg, np.array([1.0, 2.0]))


def test_below_cutoff_is_less_than_one():
    wg = RectangularWaveguide(Frequency(1, 5, 5, unit="GHz"), a=A, b=B)
    # fc = 6.557e9 Hz lies above all of [1, 2, 3, 4, 5] GHz
    check(wg, np.array([1e9, 2e9, 3e9, 4e9, 5e9]) / (C / (2 * A)))
    assert np.all(np.real(wg.f_norm) < 1)


def test_independent_of_frequency_unit():
    ghz = RectangularWaveguide(x_band(), a=A, b=B)
    hz = RectangularWaveguide(Frequency(8e9, 12e9, 5, unit="Hz"), a=A, b=B)
    # the same physical frequencies give the same ratio
    np.testing.assert_allclose(ghz.f_norm, hz.f_norm, rtol=1e-12)


def test_consistent_with_f_cutoff():
    wg = RectangularWaveguide(x_band(), a=A, b=B, ep_r=2.1)
    # by definition f_norm = f / f_cutoff
    np.testing.assert_allclose(wg.f_norm, F_X / wg.f_cutoff, rtol=1e-12)


# NOT SETTLED: f_norm with a complex ep_r or mu_r (lossy filling), should the cutoff it is normalized to be complex, its magnitude, or computed from only the real parts of the material constants?
