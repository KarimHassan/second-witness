import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide


def make_guide(**kwargs):
    freq = Frequency(88, 110, 3, "ghz")
    # r = 2.39 mm / 2 = 1.195e-3 m
    return CircularWaveguide(freq, r=1.195e-3, **kwargs)


def test_ep_default_is_unity():
    # default ep_r = 1, so the documented return value is 1
    np.testing.assert_allclose(make_guide().ep, 1.0, rtol=1e-12)


@pytest.mark.parametrize(
    "ep_r",
    [
        1.0006,  # expected 1.0006 (the input relative permittivity)
        2.1,     # expected 2.1
        9.8,     # expected 9.8
    ],
)
def test_ep_returns_real_relative_permittivity(ep_r):
    np.testing.assert_allclose(make_guide(ep_r=ep_r).ep, ep_r, rtol=1e-12)


def test_ep_preserves_complex_relative_permittivity():
    # lossy filling: expected 2.2 - 0.01j, unchanged from the input
    np.testing.assert_allclose(
        make_guide(ep_r=2.2 - 0.01j).ep, 2.2 - 0.01j, rtol=1e-12
    )


def test_ep_preserves_frequency_dependent_values():
    # one value per frequency point: expected [2.0, 2.5, 3.0]
    ep_r = np.array([2.0, 2.5, 3.0])
    np.testing.assert_allclose(
        make_guide(ep_r=ep_r).ep, [2.0, 2.5, 3.0], rtol=1e-12
    )


@pytest.mark.parametrize("mode_type, m, n", [("te", 1, 1), ("tm", 0, 1)])
def test_ep_does_not_depend_on_mode(mode_type, m, n):
    # a material property: expected 4.0 for every mode
    guide = make_guide(ep_r=4.0, mode_type=mode_type, m=m, n=n)
    np.testing.assert_allclose(guide.ep, 4.0, rtol=1e-12)


def test_ep_is_independent_of_permeability():
    # mu_r = 3 must not enter the permittivity: expected 2.5
    np.testing.assert_allclose(
        make_guide(ep_r=2.5, mu_r=3.0).ep, 2.5, rtol=1e-12
    )


# LOOKS WRONG: `ep` is documented to return the relative permittivity, I would expect the name and summary "permittivity of the filling material" might mean the absolute value ep_r*epsilon_0 (F/m), because `ep_r` is the name used for the relative one; the tests follow the explicit "Returns" section.
