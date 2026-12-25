import numpy as np
import pytest

from skrf.media.mline import kirsching_er

# The expected behaviour is that of the Kirschning-Jansen (1982) model:
#   er(f) = ep_r - (ep_r - ep_reff) / (1 + P(f))
#   P = P1 * P2 * ((0.1844 + P3 * P4) * F) ** 1.5763
# The unit of fn is not documented, so no test depends on it.

SMALL_FN = 1e-4  # low-frequency limit: P3 ~ 0 and P1 ~ independent of fn


def _p(u, fn, ep_r, ep_reff):
    # Invert er = ep_r - (ep_r - ep_reff) / (1 + P)
    er = kirsching_er(u, fn, ep_r, ep_reff)
    return (ep_r - ep_reff) / (ep_r - er) - 1.0


@pytest.mark.parametrize("u", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("fn", [0.5, 5.0, 20.0])
@pytest.mark.parametrize("ep_r, ep_reff", [(2.2, 1.8), (4.4, 3.2), (10.2, 6.8)])
def test_result_lies_between_static_value_and_substrate_value(u, fn, ep_r, ep_reff):
    er = kirsching_er(u, fn, ep_r, ep_reff)
    # P > 0, so ep_reff < er < ep_r
    assert ep_reff < er < ep_r


def test_result_increases_with_frequency():
    fn = np.linspace(0.1, 30.0, 100)
    er = kirsching_er(1.0, fn, 9.8, 6.6)
    assert np.all(np.diff(er) > 0)


def test_low_frequency_limit_is_static_value():
    # P(1e-4) is about 1e-8 to 1e-6, so er - ep_reff is below 1e-5
    er = kirsching_er(1.0, SMALL_FN, 9.8, 6.6)
    assert er == pytest.approx(6.6, abs=1e-4)


def test_high_frequency_limit_is_substrate_value():
    # P grows without bound, so er -> ep_r
    er = kirsching_er(1.0, 1e6, 9.8, 6.6)
    assert er == pytest.approx(9.8, abs=1e-4)


@pytest.mark.parametrize("fn", [0.5, 5.0, 20.0])
def test_no_dispersion_when_static_value_equals_substrate_value(fn):
    # ep_r - (ep_r - ep_r) / (1 + P) = ep_r
    assert kirsching_er(1.0, fn, 4.4, 4.4) == pytest.approx(4.4, rel=1e-12)


@pytest.mark.parametrize("fn", [0.5, 5.0, 20.0])
def test_dispersion_fraction_does_not_depend_on_static_value(fn):
    # (ep_r - er) / (ep_r - ep_reff) = 1 / (1 + P), and P has no ep_reff term
    a = (9.8 - kirsching_er(1.0, fn, 9.8, 6.0)) / (9.8 - 6.0)
    b = (9.8 - kirsching_er(1.0, fn, 9.8, 7.5)) / (9.8 - 7.5)
    assert a == pytest.approx(b, rel=1e-10)


def test_low_frequency_power_law_exponent():
    # P is proportional to F**1.5763 at low F
    # P(2F) / P(F) = 2**1.5763 = 2.982
    ratio = _p(1.0, 2 * SMALL_FN, 9.8, 6.6) / _p(1.0, SMALL_FN, 9.8, 6.6)
    assert ratio == pytest.approx(2**1.5763, rel=1e-3)


def test_low_frequency_substrate_permittivity_factor():
    # P2 = 0.33622 * (1 - exp(-0.03442 * ep_r))
    # (1 - exp(-0.3442)) / (1 - exp(-0.075724)) = 0.29121 / 0.07293 = 3.993
    expected = (1 - np.exp(-0.03442 * 10.0)) / (1 - np.exp(-0.03442 * 2.2))
    ratio = _p(1.0, SMALL_FN, 10.0, 1.8) / _p(1.0, SMALL_FN, 2.2, 1.8)
    assert ratio == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("u", [0.1, 2.0])
def test_low_frequency_width_factor(u):
    # P1 = 0.27488 + (0.6315 + 0.525) * u - 0.065683 * exp(-8.7513 * u)
    # P1(0.1) = 0.27488 + 0.11565 - 0.02738 = 0.36315
    # P1(1.0) = 0.27488 + 1.1565 - 0.00001 = 1.43137
    # P1(2.0) = 0.27488 + 2.3130 - 0.00000 = 2.58788
    def p1(x):
        return 0.27488 + (0.6315 + 0.525) * x - 0.065683 * np.exp(-8.7513 * x)

    ratio = _p(u, SMALL_FN, 9.8, 6.6) / _p(1.0, SMALL_FN, 9.8, 6.6)
    assert ratio == pytest.approx(p1(u) / p1(1.0), rel=1e-3)


def test_array_frequency_matches_scalar_calls():
    fn = np.array([0.5, 2.0, 10.0, 25.0])
    result = kirsching_er(1.0, fn, 4.4, 3.2)
    expected = [kirsching_er(1.0, f, 4.4, 3.2) for f in fn]
    assert result.shape == fn.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12)


# LOOKS WRONG: the function is named "kirsching_er", I would expect "kirschning_er", because the documentation spells the author's name "Kirschning".
# LOOKS WRONG: the documentation says "relative permittivity dispersion", I would expect "effective relative permittivity dispersion", because the model disperses ep_reff towards the substrate's ep_r.
# NOT SETTLED: the unit of fn (frequency times substrate height) is not stated; is it in GHz·mm, GHz·cm or another unit?
