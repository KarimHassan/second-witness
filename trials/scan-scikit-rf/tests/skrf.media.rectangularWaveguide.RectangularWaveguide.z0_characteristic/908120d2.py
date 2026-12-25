import warnings

import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

# WR-10: a = 100 mil = 2.54 mm, b = a/2 = 1.27 mm
A = 2.54e-3
B = 1.27e-3


def single_mode_band():
    # TE10 cutoff = c/(2a) = 299792458/(2*2.54e-3) = 59.01 GHz, so 75-110 GHz propagates
    return Frequency(75, 110, 8, unit="ghz")


def higher_mode_band():
    # TE11/TM11 cutoff = 59.01 GHz * sqrt(1 + (a/b)^2) = 59.01*sqrt(5) = 131.96 GHz
    return Frequency(150, 200, 6, unit="ghz")


def z0_of(freq, **kw):
    kw.setdefault("a", A)
    with warnings.catch_warnings():
        # TM and m,n != 0 modes are documented to warn under the default model
        warnings.simplefilter("ignore")
        return RectangularWaveguide(freq, **kw).z0_characteristic


@pytest.mark.parametrize("mode_type, m, n", [("te", 1, 0), ("te", 1, 1), ("tm", 1, 1)])
def test_returns_finite_nonzero_array_with_one_value_per_frequency(mode_type, m, n):
    z0 = z0_of(higher_mode_band(), mode_type=mode_type, m=m, n=n)
    assert isinstance(z0, np.ndarray)
    assert z0.shape == (6,)  # npoints = 6
    assert np.all(np.isfinite(z0))
    assert np.all(np.abs(z0) > 0)


def test_te_and_tm_modes_of_same_indices_have_different_impedance():
    # same m, n and therefore same cutoff; only the mode type differs
    te = z0_of(higher_mode_band(), mode_type="te", m=1, n=1, rho=None)
    tm = z0_of(higher_mode_band(), mode_type="tm", m=1, n=1, rho=None)
    assert not np.any(np.isclose(te, tm))


def test_default_mode_is_te10():
    # documented defaults: mode_type='te', m=1, n=0
    freq = single_mode_band()
    np.testing.assert_allclose(z0_of(freq), z0_of(freq, mode_type="te", m=1, n=0))


def test_default_height_is_half_the_width():
    # b=None -> a/2 = 2.54e-3/2 = 1.27e-3
    freq = single_mode_band()
    np.testing.assert_allclose(z0_of(freq), z0_of(freq, b=B))


def test_z0_port_does_not_change_characteristic_impedance():
    # z0_port only renormalizes generated networks away from the media's z0
    freq = single_mode_band()
    np.testing.assert_allclose(z0_of(freq, z0_port=50), z0_of(freq))


@pytest.mark.parametrize("mode_type, m, n", [("te", 1, 0), ("tm", 1, 1)])
def test_dielectric_dict_matches_ep_r_and_mu_r(mode_type, m, n):
    freq = higher_mode_band()
    kw = dict(mode_type=mode_type, m=m, n=n)
    by_args = z0_of(freq, ep_r=2.2, mu_r=1.5, **kw)
    by_dict = z0_of(freq, dielectric={"ep_r": 2.2, "mu_r": 1.5}, **kw)
    np.testing.assert_allclose(by_dict, by_args)


def test_empty_dielectric_dict_is_unit_filling():
    # both keys default to 1
    freq = single_mode_band()
    np.testing.assert_allclose(z0_of(freq, dielectric={}), z0_of(freq, ep_r=1, mu_r=1))


def test_rho_zero_and_none_are_both_perfect_conductors():
    freq = single_mode_band()
    np.testing.assert_allclose(z0_of(freq, rho=0), z0_of(freq, rho=None))


def test_bulk_wall_dicts_match_equivalent_rho():
    # sigma = 58e6 S/m <=> rho = 1/58e6 ohm*m
    freq = single_mode_band()
    wall = {"sigma": 58e6}
    np.testing.assert_allclose(
        z0_of(freq, wall_a=wall, wall_b=wall), z0_of(freq, rho=1 / 58e6)
    )


@pytest.mark.parametrize("mode_type, m, n", [("te", 1, 1), ("tm", 1, 1)])
def test_uncovered_modes_under_lomakin_follow_marcuvitz(mode_type, m, n):
    freq = higher_mode_band()
    kw = dict(mode_type=mode_type, m=m, n=n)
    np.testing.assert_allclose(
        z0_of(freq, model="lomakin", **kw), z0_of(freq, model="marcuvitz", **kw)
    )


def test_from_z0_reproduces_requested_impedance_at_given_frequency():
    # points: 80, 90, 100, 110, 120 GHz, so index 2 is f = 100 GHz
    freq = Frequency(80, 120, 5, unit="ghz")
    media = RectangularWaveguide.from_z0(freq, z0=500, f=100e9, rho=None)
    # requested impedance: 500 ohm
    np.testing.assert_allclose(media.z0_characteristic[2], 500, rtol=1e-6)


# NOT SETTLED: no formula or impedance definition is given for z0_characteristic, so its values are untested; is it the wave impedance or a power-voltage or power-current impedance, and does wall loss enter it?
# NOT SETTLED: z0_override is said to override the media's characteristic impedance; should z0_characteristic return the override or still the impedance computed from the mode?
