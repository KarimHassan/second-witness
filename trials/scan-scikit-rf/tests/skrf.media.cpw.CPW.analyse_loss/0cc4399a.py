import warnings

import numpy as np
import pytest
from scipy.special import ellipk

from skrf.frequency import Frequency
from skrf.media.cpw import CPW

RHO_CU = 1.68e-8
W = 3e-3
S = 0.3e-3
F = np.array([1e9, 4e9, 9e9])


def losses(ep_r=4.5, ep_reff=2.7, tand=0.02, rho=RHO_CU, mu_r=1.0,
           f=F, w=W, t=35e-6, s=S):
    cpw = CPW(frequency=Frequency(1, 9, 3, "GHz"), w=w, s=s)
    k1 = w / (w + 2 * s)  # 3 / 3.6 = 0.83333 for the default geometry
    kk1 = ellipk(k1**2)  # scipy takes the parameter m = k^2
    kpk1 = ellipk(1 - k1**2)
    a_c, a_d = cpw.analyse_loss(
        ep_r, ep_reff, tand, rho, mu_r, f, w, t, s, k1, kk1, kpk1
    )
    return np.asarray(a_c), np.asarray(a_d)


def test_returns_finite_positive_losses_per_frequency():
    a_c, a_d = losses()
    assert a_c.shape == F.shape
    assert a_d.shape == F.shape
    assert np.all(np.isfinite(a_c))
    assert np.all(np.isfinite(a_d))
    assert np.all(a_c > 0)
    assert np.all(a_d > 0)


def test_lossless_dielectric_gives_zero_dielectric_loss():
    _, a_d = losses(tand=0.0)
    np.testing.assert_allclose(a_d, 0.0, atol=1e-15)


def test_dielectric_loss_is_proportional_to_tand():
    _, a1 = losses(tand=0.01)
    _, a3 = losses(tand=0.03)
    np.testing.assert_allclose(a3, 3 * a1, rtol=1e-10)  # 0.03 / 0.01 = 3


def test_dielectric_loss_is_proportional_to_frequency():
    _, a_d = losses()
    # f / 1 GHz = 1, 4, 9 at fixed ep_r, ep_reff and tand
    np.testing.assert_allclose(a_d / a_d[0], [1, 4, 9], rtol=1e-10)


def test_field_entirely_in_air_has_no_dielectric_loss():
    # ep_reff = 1 means a substrate filling factor of (1 - 1) / (4.5 - 1) = 0
    _, a_d = losses(ep_reff=1.0)
    np.testing.assert_allclose(a_d, 0.0, atol=1e-15)


def test_dielectric_loss_follows_substrate_filling_factor():
    _, a_low = losses(ep_reff=2.0)
    _, a_high = losses(ep_reff=3.0)
    # alpha_d ~ ep_r * q * tand / sqrt(ep_reff), q = (ep_reff - 1) / (ep_r - 1)
    # ratio = ((3 - 1) / sqrt(3)) / ((2 - 1) / sqrt(2)) = 2 * sqrt(2 / 3)
    np.testing.assert_allclose(a_high / a_low, 2 * np.sqrt(2 / 3), rtol=1e-10)


def test_dielectric_loss_does_not_depend_on_conductor():
    _, a1 = losses(rho=RHO_CU)
    _, a2 = losses(rho=4 * RHO_CU)
    np.testing.assert_allclose(a2, a1, rtol=1e-12)


def test_conductor_loss_does_not_depend_on_tand():
    a1, _ = losses(tand=0.0)
    a2, _ = losses(tand=0.05)
    np.testing.assert_allclose(a2, a1, rtol=1e-12)


def test_conductor_loss_scales_with_sqrt_frequency():
    a_c, _ = losses()
    # Wheeler: alpha_c ~ Rs ~ sqrt(f); sqrt(1, 4, 9) = 1, 2, 3
    np.testing.assert_allclose(a_c / a_c[0], [1, 2, 3], rtol=1e-10)


def test_conductor_loss_scales_with_sqrt_resistivity():
    a1, _ = losses(rho=RHO_CU)
    a4, _ = losses(rho=4 * RHO_CU)
    np.testing.assert_allclose(a4, 2 * a1, rtol=1e-10)  # sqrt(4) = 2


def test_conductor_loss_scales_with_sqrt_permeability():
    a1, _ = losses(mu_r=1.0)
    a4, _ = losses(mu_r=4.0)
    np.testing.assert_allclose(a4, 2 * a1, rtol=1e-10)  # Rs ~ sqrt(mu_r), sqrt(4) = 2


def test_conductor_loss_scales_with_sqrt_effective_permittivity():
    a1, _ = losses(ep_reff=1.5)
    a2, _ = losses(ep_reff=3.0)
    # alpha_c = R / (2 Z0), Z0 = Z0_air / sqrt(ep_reff); sqrt(3 / 1.5) = sqrt(2)
    np.testing.assert_allclose(a2 / a1, np.sqrt(2), rtol=1e-10)


def test_conductor_loss_scales_inversely_with_cross_section_size():
    a1, _ = losses(w=W, s=S, t=35e-6)
    a2, _ = losses(w=2 * W, s=2 * S, t=70e-6)
    # incremental inductance at fixed shape: dL/dn ~ 1 / size, so ratio = 1 / 2
    np.testing.assert_allclose(a2 / a1, 0.5, rtol=1e-10)


def test_thin_strip_warns():
    # skin depth at 1 GHz = sqrt(1.68e-8 / (pi * 1e9 * 4e-7 * pi)) = 2.06 um
    # 3 skin depths = 6.19 um, and t = 1 um is below that
    with pytest.warns(Warning):
        losses(t=1e-6, f=np.array([1e9, 1e9, 1e9]))


def test_thick_strip_does_not_warn():
    # t = 35 um is above 3 skin depths = 6.19 um at 1 GHz (smaller at higher f)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        losses(t=35e-6)
    relevant = [w for w in record if issubclass(w.category, (UserWarning, RuntimeWarning))]
    assert not relevant


# LOOKS WRONG: `rho` is given in "ohm / m", I would expect ohm·m, because it is a resistivity and 1.68e-8 is copper's value in ohm·m.
# LOOKS WRONG: the dielectric model is said to improve the modelling of "broadband microstrip", I would expect coplanar waveguide, because this class models CPW.

# NOT SETTLED: the units of a_conductor and a_dielectric are not stated; are they in Np/m or dB/m?
# NOT SETTLED: no closed-form loss expressions or thickness treatment are given, so absolute values are untested; which exact formulas (including for t=None) should analyse_loss follow?
