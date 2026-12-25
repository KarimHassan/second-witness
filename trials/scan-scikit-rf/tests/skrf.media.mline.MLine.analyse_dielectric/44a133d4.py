import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.mline import MLine

EP_R = 4.5
TAND = 0.02
F_LOW = 1e3
F_HIGH = 1e12
F_REF = 1e9


@pytest.fixture
def line():
    return MLine(frequency=Frequency(1, 10, 3, unit="GHz"))


def run(line, f, diel="djordjevicsvensson", ep_r=EP_R, tand=TAND,
        f_low=F_LOW, f_high=F_HIGH, f_ref=F_REF):
    f = np.asarray(f, dtype=float)
    ep, td = line.analyse_dielectric(ep_r, tand, f_low, f_high, f_ref, f, diel)
    return np.broadcast_to(ep, f.shape), np.broadcast_to(td, f.shape)


def test_frequency_invariant_returns_inputs_at_all_frequencies(line):
    f = np.array([1.0, 1e3, 1e6, 1e9, 1e11, 1e13])
    ep, td = run(line, f, diel="frequencyinvariant")
    # frequency invariant: ep_r(f) = 4.5 and tand(f) = 0.02 for every f
    np.testing.assert_allclose(ep, 4.5, rtol=1e-12)
    np.testing.assert_allclose(td, 0.02, rtol=1e-12)


@pytest.mark.parametrize("f_ref", [1e6, 1e9, 1e10])
def test_wideband_debye_reproduces_measurement_point(line, f_ref):
    ep, td = run(line, [f_ref], f_ref=f_ref)
    # ep_r and tand are specified at f_epr_tand, so expected 4.5 and 0.02
    np.testing.assert_allclose(ep, 4.5, rtol=1e-9)
    np.testing.assert_allclose(td, 0.02, rtol=1e-9)


def test_wideband_debye_lossless_has_no_dispersion(line):
    ep, td = run(line, [1.0, 1e6, 1e9, 1e13], tand=0.0)
    # Debye relaxation: zero loss means zero relaxation strength,
    # so ep_r stays 4.5 and tand stays 0
    np.testing.assert_allclose(ep, 4.5, rtol=1e-12)
    np.testing.assert_allclose(td, 0.0, atol=1e-12)


def test_wideband_debye_is_passive_and_permittivity_falls(line):
    ep, td = run(line, np.logspace(1, 14, 40))
    # Debye relaxation: eps'' >= 0 and eps' never increases with frequency
    assert np.all(td >= 0)
    assert np.all(np.diff(ep) <= 1e-12)
    assert ep[0] > 4.5 > ep[-1]


def test_wideband_debye_loss_vanishes_far_outside_band(line):
    _, td = run(line, [1.0, 1e15])
    # both points are 1000 times outside [1e3, 1e12] Hz, so the loss
    # is far below the in-band value: less than 0.02 / 100 = 2e-4
    assert np.all(td < 2e-4)


def test_wideband_debye_permittivity_flattens_outside_band(line):
    ep, _ = run(line, [0.1, 1.0, 1e15, 1e16])
    # no relaxation far outside the band, so eps' is constant on each side
    np.testing.assert_allclose(ep[0], ep[1], rtol=1e-6)
    np.testing.assert_allclose(ep[2], ep[3], rtol=1e-6)


def test_wideband_debye_satisfies_causal_log_slope(line):
    ep, td = run(line, [1e8, 1e9])
    # Kramers-Kronig, nearly flat loss: d(eps')/d(ln f) = -(2/pi) eps''
    # eps'' = 4.5 * 0.02 = 0.09
    # one decade drop = 0.09 * (2/pi) * ln(10) = 0.13193
    np.testing.assert_allclose(ep[0] - ep[1], 0.13193, rtol=5e-3)
    np.testing.assert_allclose(ep[0] * td[0], 0.09, rtol=5e-3)


def test_wideband_debye_scales_with_permittivity(line):
    f = np.array([1e5, 1e8, 1e9, 1e11])
    ep1, td1 = run(line, f, ep_r=2.0)
    ep2, td2 = run(line, f, ep_r=6.0)
    # the model is linear in complex permittivity: 6.0 / 2.0 = 3 times eps',
    # and the same loss tangent
    np.testing.assert_allclose(ep2, 3.0 * ep1, rtol=1e-10)
    np.testing.assert_allclose(td2, td1, rtol=1e-10)


def test_wideband_debye_depends_only_on_frequency_ratios(line):
    f = np.array([1e5, 1e8, 1e9, 1e11])
    ep1, td1 = run(line, f)
    ep2, td2 = run(line, 10 * f, f_low=10 * F_LOW, f_high=10 * F_HIGH,
                   f_ref=10 * F_REF)
    # relaxation depends on f / f_relax, so scaling all by 10 changes nothing
    np.testing.assert_allclose(ep2, ep1, rtol=1e-10)
    np.testing.assert_allclose(td2, td1, rtol=1e-10)


def test_array_evaluation_matches_pointwise(line):
    f = [1e6, 1e9, 2e10]
    ep, td = run(line, f)
    # each frequency is independent of the others in the vector
    for i, fi in enumerate(f):
        ep_i, td_i = run(line, [fi])
        np.testing.assert_allclose(ep[i], ep_i[0], rtol=1e-12)
        np.testing.assert_allclose(td[i], td_i[0], rtol=1e-12)


# LOOKS WRONG: `rho` is stated as resistivity in "ohm / m", I would expect ohm·m, because that is the unit of resistivity and the default 1.68e-8 is copper in ohm·m.
# LOOKS WRONG: the Note states "QUCS mode is the default", I would expect the default not to be QUCS mode, because `compatibility_mode` is documented as None by default and QUCS behaviour applies only when set to 'qucs'.
# LOOKS WRONG: the defaults w=3 and h=1.6 are documented in metres, I would expect 3e-3 and 1.6e-3, because these values are typical of millimetre dimensions for a microstrip.
# LOOKS WRONG: the Kirschning and Jansen reference states Electronics Letters "vol. 8" (1982), I would expect vol. 18, because volume 8 dates from 1972.

# NOT SETTLED: no formula is given for 'djordjevicsvensson' between the measurement point and other frequencies; which exact expression, including how f_low and f_high enter, is intended?
