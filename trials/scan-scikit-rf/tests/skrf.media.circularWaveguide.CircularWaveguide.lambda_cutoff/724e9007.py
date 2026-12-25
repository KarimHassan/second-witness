import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

C0 = 299792458.0  # vacuum speed of light, m/s

# Cutoff of mode mn in a circular guide: kc = p / r, so
# lambda_c = v / f_c = 2*pi / kc = 2*pi*r / p
# p is the n-th positive zero of Jm' (TE) or of Jm (TM).
MODES = [
    ("te", 1, 1, 1.8411837813),  # 2*pi*0.01 / 1.8411837813 = 0.034126 m
    ("te", 2, 1, 3.0542369282),  # 2*pi*0.01 / 3.0542369282 = 0.020572 m
    ("te", 0, 1, 3.8317059702),  # 2*pi*0.01 / 3.8317059702 = 0.016398 m
    ("te", 3, 1, 4.2011889412),  # 2*pi*0.01 / 4.2011889412 = 0.014956 m
    ("te", 1, 2, 5.3314427735),  # 2*pi*0.01 / 5.3314427735 = 0.011785 m
    ("te", 0, 2, 7.0155866698),  # 2*pi*0.01 / 7.0155866698 = 0.008956 m
    ("tm", 0, 1, 2.4048255577),  # 2*pi*0.01 / 2.4048255577 = 0.026127 m
    ("tm", 1, 1, 3.8317059702),  # 2*pi*0.01 / 3.8317059702 = 0.016398 m
    ("tm", 2, 1, 5.1356223018),  # 2*pi*0.01 / 5.1356223018 = 0.012234 m
    ("tm", 0, 2, 5.5200781103),  # 2*pi*0.01 / 5.5200781103 = 0.011382 m
    ("tm", 3, 1, 6.3801618959),  # 2*pi*0.01 / 6.3801618959 = 0.009848 m
    ("tm", 1, 2, 7.0155866698),  # 2*pi*0.01 / 7.0155866698 = 0.008956 m
]


def make_guide(**kwargs):
    return CircularWaveguide(Frequency(10, 20, 11, "ghz"), **kwargs)


@pytest.mark.parametrize("mode_type, m, n, p", MODES)
def test_lambda_cutoff_matches_bessel_zero(mode_type, m, n, p):
    guide = make_guide(r=0.01, mode_type=mode_type, m=m, n=n)
    expected = 2 * np.pi * 0.01 / p  # values listed beside MODES
    np.testing.assert_allclose(guide.lambda_cutoff, expected, rtol=1e-7)


@pytest.mark.parametrize("ep_r, mu_r", [(1, 1), (2.1, 1), (1, 3), (4, 2.5)])
def test_lambda_cutoff_equals_phase_velocity_over_cutoff_frequency(ep_r, mu_r):
    guide = make_guide(r=0.01, ep_r=ep_r, mu_r=mu_r)
    v = C0 / np.sqrt(ep_r * mu_r)  # 1/sqrt(ep*mu) = c0/sqrt(ep_r*mu_r)
    expected = v / guide.f_cutoff  # lambda_c = v / f_c
    np.testing.assert_allclose(guide.lambda_cutoff, expected, rtol=1e-7)


@pytest.mark.parametrize("ep_r, mu_r", [(2.1, 1), (1, 3), (4, 2.5)])
def test_lambda_cutoff_is_independent_of_filling(ep_r, mu_r):
    guide = make_guide(r=0.01, ep_r=ep_r, mu_r=mu_r)
    # v and f_c both scale as 1/sqrt(ep_r*mu_r), so the ratio is unchanged:
    # 2*pi*0.01 / 1.8411837813 = 0.034126 m
    expected = 2 * np.pi * 0.01 / 1.8411837813
    np.testing.assert_allclose(guide.lambda_cutoff, expected, rtol=1e-7)


@pytest.mark.parametrize("r", [1e-4, 2.5e-3, 0.05, 1.0])
def test_lambda_cutoff_scales_with_radius(r):
    guide = make_guide(r=r)
    expected = 2 * np.pi * r / 1.8411837813  # = 3.412579 * r
    np.testing.assert_allclose(guide.lambda_cutoff, expected, rtol=1e-7)


def test_lambda_cutoff_documented_w_band_example():
    freq = Frequency(88, 110, 101, "ghz")
    guide = CircularWaveguide(freq, r=0.5 * 2.39e-3)
    # 2*pi*1.195e-3 / 1.8411837813 = 4.0780e-3 m
    expected = 2 * np.pi * 1.195e-3 / 1.8411837813
    np.testing.assert_allclose(guide.lambda_cutoff, expected, rtol=1e-7)


def test_lambda_cutoff_does_not_depend_on_frequency_band():
    low = CircularWaveguide(Frequency(1, 2, 3, "ghz"), r=0.01)
    high = CircularWaveguide(Frequency(100, 200, 7, "ghz"), r=0.01)
    expected = 2 * np.pi * 0.01 / 1.8411837813  # = 0.034126 m
    np.testing.assert_allclose(low.lambda_cutoff, expected, rtol=1e-7)
    np.testing.assert_allclose(high.lambda_cutoff, expected, rtol=1e-7)


def test_lambda_cutoff_does_not_depend_on_wall_resistivity():
    guide = make_guide(r=0.01, rho=1.7e-8)
    expected = 2 * np.pi * 0.01 / 1.8411837813  # = 0.034126 m
    np.testing.assert_allclose(guide.lambda_cutoff, expected, rtol=1e-7)


# LOOKS WRONG: the `rho` property says "conductivity of sidewalls in ohm*m", I would expect "resistivity", since ohm*m is the unit of resistivity and the `rho` parameter calls it that.
# LOOKS WRONG: the class table lists transverse wave numbers `kx` and `ky`, I would expect only the cut-off wave number `kc`, since x and y wave numbers belong to a rectangular guide.

# NOT SETTLED: for complex `ep_r` or `mu_r` (lossy filling), should `lambda_cutoff` be the real geometric value 2*pi/kc, or a complex v/f_c, and does `f_cutoff` use the complex values or only their real parts?
