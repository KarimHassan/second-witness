import warnings

import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.mline import MLine

# Skin depth of the default copper, delta = sqrt(rho / (pi * f * mu0)):
#   1 GHz:   sqrt(1.68e-8 / (pi * 1e9 * 4e-7 * pi)) = 2.06e-6 m
#   100 MHz: sqrt(1.68e-8 / (pi * 1e8 * 4e-7 * pi)) = 6.52e-6 m
# With t = 35e-6 m and f >= 1 GHz the strip is thicker than 3 * delta = 6.19e-6 m.
# D is taken to be the conductor roughness; D = 0 means a smooth conductor.


def make_line():
    return MLine(
        frequency=Frequency(1, 9, 3, unit="GHz"),
        w=3e-3,
        h=1.6e-3,
        t=35e-6,
    )


def losses(f, tand=0.02, rho=1.68e-8):
    f = np.asarray(f, dtype=float)
    ones = np.ones_like(f)
    a_c, a_d = make_line().analyse_loss(
        ep_r=4.5,
        ep_reff=3.4 * ones,
        tand=tand * ones,
        rho=rho,
        mu_r=1.0,
        zl_eff_f1=50.0 * ones,
        zl_eff_f2=50.0 * ones,
        f=f,
        w=3e-3,
        t=35e-6,
        D=0.0,
    )
    return np.asarray(a_c), np.asarray(a_d)


F = np.array([1e9, 4e9, 9e9])


def test_returns_real_finite_arrays_matching_frequency():
    a_c, a_d = losses(F)
    for a in (a_c, a_d):
        assert a.shape == F.shape
        assert np.isrealobj(a)
        assert np.all(np.isfinite(a))


def test_lossy_line_has_positive_losses():
    # A passive line with rho > 0 and tand > 0 dissipates power in both.
    a_c, a_d = losses(F)
    assert np.all(a_c > 0)
    assert np.all(a_d > 0)


def test_lossless_dielectric_has_no_dielectric_loss():
    _, a_d = losses(F, tand=0.0)
    # tand = 0 -> no dielectric dissipation
    np.testing.assert_allclose(a_d, np.zeros(3), atol=1e-15)


def test_dielectric_loss_proportional_to_loss_tangent():
    _, a_1 = losses(F, tand=0.01)
    _, a_2 = losses(F, tand=0.02)
    # 0.02 / 0.01 = 2
    np.testing.assert_allclose(a_2, 2.0 * a_1, rtol=1e-9)


def test_dielectric_loss_proportional_to_frequency():
    # Constant permittivity and tand: loss per wavelength is constant.
    _, a_d = losses(F)
    # 1e9/1e9 = 1, 4e9/1e9 = 4, 9e9/1e9 = 9
    np.testing.assert_allclose(a_d / a_d[0], [1.0, 4.0, 9.0], rtol=1e-9)


def test_conductor_loss_follows_skin_effect_with_frequency():
    # Surface resistance Rs = sqrt(pi * f * mu * rho), smooth thick conductor.
    a_c, _ = losses(F)
    # sqrt(1) = 1, sqrt(4) = 2, sqrt(9) = 3
    np.testing.assert_allclose(a_c / a_c[0], [1.0, 2.0, 3.0], rtol=1e-9)


def test_conductor_loss_follows_skin_effect_with_resistivity():
    a_1, _ = losses(F, rho=1.68e-8)
    a_4, _ = losses(F, rho=6.72e-8)
    # sqrt(6.72e-8 / 1.68e-8) = sqrt(4) = 2
    np.testing.assert_allclose(a_4, 2.0 * a_1, rtol=1e-9)


def test_conductor_loss_independent_of_loss_tangent():
    a_1, _ = losses(F, tand=0.0)
    a_2, _ = losses(F, tand=0.05)
    np.testing.assert_allclose(a_1, a_2, rtol=1e-12)


def test_dielectric_loss_independent_of_resistivity():
    _, a_1 = losses(F, rho=1.68e-8)
    _, a_2 = losses(F, rho=6.72e-8)
    np.testing.assert_allclose(a_1, a_2, rtol=1e-12)


def test_thin_strip_issues_warning():
    # t = 1e-6 m < 3 * delta(100 MHz) = 19.6e-6 m, and thinner still than
    # required at 200 MHz: 3 * 6.52e-6 / sqrt(2) = 13.8e-6 m
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        line = MLine(
            frequency=Frequency(100, 200, 3, unit="MHz"),
            w=3e-3,
            h=1.6e-3,
            t=1e-6,
        )
        line.gamma
    assert any("skin" in str(item.message).lower() for item in record)


# LOOKS WRONG: rho is stated as "resistivity of conductor, ohm / m", I would expect ohm * m (ohm meter), since that is the unit of resistivity and matches the default 1.68e-8 for copper.
# LOOKS WRONG: the Note says "QUCS mode is the default", but compatibility_mode is documented as "str or None (default)" with 'qucs' as an opt-in value, so these contradict each other.
# LOOKS WRONG: the Kirschning and Jansen reference gives Electronics Letters "vol. 8" (1982), I would expect vol. 18, which is the 1982 volume.
# NOT SETTLED: the units of a_conductor and a_dielectric are not stated (Np/m or dB/m); which one does analyse_loss return?
# NOT SETTLED: analyse_loss does not define D, zl_eff_f1 or zl_eff_f2; is D the RMS roughness in m, and at which frequencies or permittivities are the two impedances evaluated?
