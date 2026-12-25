import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

# The "Returns" section states that mu is the filling material's RELATIVE
# permeability, so the expected value is mu_r itself, with no factor of mu_0.

R = 0.5 * 2.39e-3  # radius from the class example, in meters


def make_frequency(npoints=5):
    return Frequency(88, 110, npoints, "ghz")


def make_guide(**kwargs):
    kwargs.setdefault("r", R)
    return CircularWaveguide(make_frequency(), **kwargs)


def test_mu_default_is_unity():
    guide = make_guide()
    # default mu_r = 1, so the relative permeability is 1
    np.testing.assert_allclose(guide.mu, 1.0, rtol=1e-12, atol=0)


@pytest.mark.parametrize("mu_r", [1, 2, 2.5, 100.0])
def test_mu_returns_scalar_relative_permeability(mu_r):
    guide = make_guide(mu_r=mu_r)
    # relative permeability of the filling = the supplied mu_r
    np.testing.assert_allclose(guide.mu, mu_r, rtol=1e-12, atol=0)


def test_mu_returns_complex_relative_permeability():
    guide = make_guide(mu_r=2 - 0.1j)
    # lossy filling: relative permeability = 2 - 0.1j, imaginary part retained
    np.testing.assert_allclose(guide.mu, 2 - 0.1j, rtol=1e-12, atol=0)


def test_mu_returns_frequency_dependent_array():
    mu_r = np.array([1.0, 1.5, 2.0, 2.5, 3.0])  # one value per frequency point
    guide = make_guide(mu_r=mu_r)
    # element-wise relative permeability = [1, 1.5, 2, 2.5, 3]
    assert np.shape(guide.mu) == (5,)
    np.testing.assert_allclose(guide.mu, [1.0, 1.5, 2.0, 2.5, 3.0], rtol=1e-12, atol=0)


def test_mu_is_independent_of_permittivity():
    guide = make_guide(mu_r=3.0, ep_r=9.0)
    # permeability depends on mu_r = 3 only, not on ep_r = 9
    np.testing.assert_allclose(guide.mu, 3.0, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "mode_type, m, n",
    [("te", 1, 1), ("tm", 0, 1), ("te", 0, 1), ("tm", 1, 1)],
)
def test_mu_is_independent_of_mode(mode_type, m, n):
    guide = make_guide(mu_r=4.0, mode_type=mode_type, m=m, n=n)
    # a material property: mu_r = 4 for every mode
    np.testing.assert_allclose(guide.mu, 4.0, rtol=1e-12, atol=0)


@pytest.mark.parametrize("radius", [R, 0.01, 1.0])
def test_mu_is_independent_of_radius(radius):
    guide = make_guide(mu_r=4.0, r=radius)
    # a material property: mu_r = 4 for every radius
    np.testing.assert_allclose(guide.mu, 4.0, rtol=1e-12, atol=0)


# LOOKS WRONG: `mu` is summarised as "The permeability of the filling material" but "Returns" says relative permeability, I would expect one definition (absolute mu_r*mu_0 in H/m, or relative mu_r), and these tests follow "Returns".
# LOOKS WRONG: the `rho` property is described as "conductivity of sidewalls in ohm*m", I would expect "resistivity", because ohm*m is the unit of resistivity and the class parameter calls it that.
# LOOKS WRONG: the class table lists transverse wave numbers `kx` and `ky`, I would expect only the radial cut-off wave number `kc`, because kx and ky describe rectangular-waveguide modes and the outline shows no such members.
