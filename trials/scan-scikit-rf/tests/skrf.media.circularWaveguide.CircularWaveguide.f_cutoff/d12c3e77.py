import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

C = 299792458.0  # speed of light in vacuum, m/s
# f_c = v / (2*pi) * u_mn / r, with v = 1/sqrt(ep*mu) = C / sqrt(ep_r*mu_r)
# C / (2*pi) = 4.7713452e7


def make_guide(**kwargs):
    return CircularWaveguide(Frequency(10, 20, 3, "ghz"), **kwargs)


def assert_cutoff(actual, expected):
    actual = np.asarray(actual)
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), rtol=1e-8)


@pytest.mark.parametrize(
    "mode_type, m, n, u",
    [
        ("te", 1, 1, 1.841183781340659),  # 4.7713452e7*1.8411838/0.01 = 8.784923e9 Hz
        ("te", 2, 1, 3.054236928227140),  # 4.7713452e7*3.0542369/0.01 = 1.4572819e10 Hz
        ("te", 0, 1, 3.831705970207512),  # 4.7713452e7*3.8317060/0.01 = 1.8282392e10 Hz
        ("te", 3, 1, 4.201188941210528),  # 4.7713452e7*4.2011889/0.01 = 2.0045323e10 Hz
        ("te", 1, 2, 5.331442773525033),  # 4.7713452e7*5.3314428/0.01 = 2.5438154e10 Hz
        ("te", 0, 2, 7.015586669815619),  # 4.7713452e7*7.0155867/0.01 = 3.3473786e10 Hz
        ("tm", 0, 1, 2.404825557695773),  # 4.7713452e7*2.4048256/0.01 = 1.1474253e10 Hz
        ("tm", 1, 1, 3.831705970207512),  # 4.7713452e7*3.8317060/0.01 = 1.8282392e10 Hz
        ("tm", 2, 1, 5.135622301840683),  # 4.7713452e7*5.1356223/0.01 = 2.4503827e10 Hz
        ("tm", 0, 2, 5.520078110286311),  # 4.7713452e7*5.5200781/0.01 = 2.6338198e10 Hz
        ("tm", 1, 2, 7.015586669815619),  # 4.7713452e7*7.0155867/0.01 = 3.3473786e10 Hz
    ],
)
def test_f_cutoff_vacuum_modes(mode_type, m, n, u):
    guide = make_guide(r=0.01, mode_type=mode_type, m=m, n=n)
    assert_cutoff(guide.f_cutoff, C / (2 * np.pi) * u / 0.01)


@pytest.mark.parametrize("r", [1.195e-3, 0.05, 1.0])
def test_f_cutoff_scales_inversely_with_radius(r):
    # TE11: 4.7713452e7*1.8411838/r
    # r=1.195e-3: 7.3514e10 Hz; r=0.05: 1.7569846e9 Hz; r=1: 8.784923e7 Hz
    guide = make_guide(r=r, mode_type="te", m=1, n=1)
    assert_cutoff(guide.f_cutoff, C / (2 * np.pi) * 1.841183781340659 / r)


@pytest.mark.parametrize(
    "ep_r, mu_r",
    [
        (2.25, 1),  # 8.784923e9/sqrt(2.25) = 5.856615e9 Hz
        (1, 4),  # 8.784923e9/sqrt(4) = 4.392462e9 Hz
        (2, 3),  # 8.784923e9/sqrt(6) = 3.586429e9 Hz
    ],
)
def test_f_cutoff_filled_guide(ep_r, mu_r):
    guide = make_guide(r=0.01, mode_type="te", m=1, n=1, ep_r=ep_r, mu_r=mu_r)
    expected = C / np.sqrt(ep_r * mu_r) / (2 * np.pi) * 1.841183781340659 / 0.01
    assert_cutoff(guide.f_cutoff, expected)


def test_f_cutoff_array_permittivity():
    ep_r = np.array([1.0, 4.0, 9.0])
    guide = make_guide(r=0.01, mode_type="tm", m=0, n=1, ep_r=ep_r)
    # 1.1474253e10 / [1, 2, 3] = [1.1474253e10, 5.737126e9, 3.824751e9] Hz
    expected = C / (2 * np.pi) * 2.404825557695773 / 0.01 / np.array([1.0, 2.0, 3.0])
    assert_cutoff(guide.f_cutoff, expected)


def test_f_cutoff_independent_of_wall_resistivity():
    guide = make_guide(r=0.01, mode_type="te", m=1, n=1, rho=1.7e-8)
    # wall resistivity is not in the formula: 8.784923e9 Hz
    assert_cutoff(guide.f_cutoff, C / (2 * np.pi) * 1.841183781340659 / 0.01)


# LOOKS WRONG: the rho property says "conductivity of sidewalls in ohm*m", I would expect "resistivity", because ohm*m is the unit of resistivity and the constructor calls rho resistivity.
# LOOKS WRONG: the class table lists transverse wave numbers k_x and k_y as attributes kx and ky, I would expect only kc for a circular guide, because these are Cartesian quantities of a rectangular guide and are not in the public outline.
