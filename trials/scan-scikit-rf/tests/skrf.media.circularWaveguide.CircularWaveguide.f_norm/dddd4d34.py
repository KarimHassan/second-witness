import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

# Radius from the class docstring example: 2.39 mm diameter
R = 0.5 * 2.39e-3


def make_freq():
    # Band from the class docstring example: 88..110 GHz, 101 points
    return Frequency(88, 110, 101, "ghz")


@pytest.mark.parametrize(
    "mode_type, m, n",
    [("te", 1, 1), ("tm", 0, 1), ("tm", 1, 1), ("te", 0, 1), ("te", 2, 1)],
)
def test_f_norm_is_frequency_divided_by_cutoff(mode_type, m, n):
    freq = make_freq()
    wg = CircularWaveguide(freq, r=R, mode_type=mode_type, m=m, n=n)
    # "frequency vector normalized to cutoff": f_norm = f [Hz] / f_cutoff [Hz]
    expected = freq.f / wg.f_cutoff
    np.testing.assert_allclose(wg.f_norm, expected, rtol=1e-12)


def test_f_norm_is_a_vector_over_the_band():
    wg = CircularWaveguide(make_freq(), r=R)
    # one entry per frequency point: npoints = 101
    assert np.shape(wg.f_norm) == (101,)


def test_f_norm_is_proportional_to_frequency():
    wg = CircularWaveguide(make_freq(), r=R)
    f_norm = np.asarray(wg.f_norm)
    # a common normalisation cancels: f_norm[-1] / f_norm[0] = 110 / 88 = 1.25
    np.testing.assert_allclose(f_norm[-1] / f_norm[0], 1.25, rtol=1e-12)
    # the midpoint of a linear sweep is 99 GHz: 99 / 88 = 1.125
    np.testing.assert_allclose(f_norm[50] / f_norm[0], 1.125, rtol=1e-12)


def test_f_norm_is_one_at_cutoff_and_two_at_twice_cutoff():
    fc = float(np.real(CircularWaveguide(make_freq(), r=R).f_cutoff))
    freq = Frequency(fc, 2 * fc, 2, "hz")
    wg = CircularWaveguide(freq, r=R)
    # fc / fc = 1, 2*fc / fc = 2
    np.testing.assert_allclose(wg.f_norm, [1.0, 2.0], rtol=1e-12)


def test_f_norm_does_not_depend_on_frequency_unit():
    wg_ghz = CircularWaveguide(Frequency(88, 110, 3, "ghz"), r=R)
    # 88 GHz = 88e9 Hz, 110 GHz = 110e9 Hz
    wg_hz = CircularWaveguide(Frequency(88e9, 110e9, 3, "hz"), r=R)
    np.testing.assert_allclose(wg_ghz.f_norm, wg_hz.f_norm, rtol=1e-12)


def test_f_norm_above_one_for_documented_operating_example():
    wg = CircularWaveguide(make_freq(), r=R)
    # the example operates TE11 over this band, so f / fc > 1 at every point
    assert np.all(np.real(wg.f_norm) > 1)


def test_f_norm_with_frequency_dependent_filling():
    freq = Frequency(88, 110, 5, "ghz")
    ep_r = np.linspace(2.0, 2.4, 5)
    wg = CircularWaveguide(freq, r=R, ep_r=ep_r)
    # elementwise f / f_cutoff at each of the 5 points
    expected = freq.f / wg.f_cutoff
    np.testing.assert_allclose(wg.f_norm, expected, rtol=1e-12)


# LOOKS WRONG: the `rho` property says "conductivity of sidewalls in ohm*m", I would expect "resistivity", because ohm*m is a resistivity and the `rho` parameter is documented as one.
# LOOKS WRONG: the table gives transverse wave numbers k_x (a) and k_y (b) as `kx` and `ky`, I would expect only k_c for this class, because a circular guide has a radius and no a/b sides (these rows look copied from a rectangular waveguide).
# LOOKS WRONG: the table equates the longitudinal wave number k_z with `gamma`, I would expect gamma = j*k_z, because `gamma` is also documented as the propagation constant, which conventionally differs from k_z by a factor of j.

# NOT SETTLED: no formula is given for `kc` or `f_cutoff` (which Bessel-function zero for TE and TM, and how `ep_r` and `mu_r` enter), so which expression should the cutoff that normalizes `f_norm` follow?
# NOT SETTLED: for complex (lossy) `ep_r` or `mu_r`, should the cutoff and hence `f_norm` be complex, or use only the real part or the magnitude?
