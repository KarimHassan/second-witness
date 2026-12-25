import numpy as np
import pytest

from skrf.media.mline import kirsching_zl


def _impedance(result):
    # The documentation does not state the return layout. Accept either Z alone
    # or a tuple whose first item is Z.
    return result[0] if isinstance(result, tuple) else result


def _reference(u, fn, ep_r, ep_reff, ep_reff_f, zl_eff):
    # Kirschning & Jansen (1982) impedance dispersion, equations R1 to R17.
    # fn = f*h in GHz*mm; ep_reff and zl_eff are the quasi-static values.
    r1 = 0.03891 * ep_r**1.4
    r2 = 0.267 * u**7
    r3 = 4.766 * np.exp(-3.228 * u**0.641)
    r4 = 0.016 + (0.0514 * ep_r) ** 4.524
    r5 = (fn / 28.843) ** 12
    r6 = 22.20 * u**1.92
    r7 = 1.206 - 0.3144 * np.exp(-r1) * (1 - np.exp(-r2))
    r8 = 1 + 1.275 * (
        1 - np.exp(-0.004625 * r3 * ep_r**1.674 * (fn / 18.365) ** 2.745)
    )
    r9 = (
        5.086 * r4 * r5 / (0.3838 + 0.386 * r4)
        * np.exp(-r6) / (1 + 1.2992 * r5)
        * (ep_r - 1) ** 6 / (1 + 10 * (ep_r - 1) ** 6)
    )
    r10 = 0.00044 * ep_r**2.136 + 0.0184
    r11 = (fn / 19.47) ** 6 / (1 + 0.0962 * (fn / 19.47) ** 6)
    r12 = 1 / (1 + 0.00245 * u**2)
    r13 = 0.9408 * ep_reff_f**r8 - 0.9603
    r14 = (0.9408 - r9) * ep_reff**r8 - 0.9603
    r15 = 0.707 * r10 * (fn / 12.3) ** 1.097
    r16 = 1 + 0.0503 * ep_r**2 * r11 * (1 - np.exp(-((u / 15) ** 6)))
    r17 = r7 * (1 - 1.1241 * r12 / r16 * np.exp(-0.026 * fn**1.15656 - r15))
    return zl_eff * (r13 / r14) ** r17


@pytest.mark.parametrize("u", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("ep_r", [2.2, 9.8])
def test_zero_frequency_returns_static_impedance(u, ep_r):
    ep_reff = (ep_r + 1) / 2
    z = _impedance(kirsching_zl(u, 0.0, ep_r, ep_reff, ep_reff, 50.0))
    # fn=0: R8=1, R5=0 so R9=0, hence R13=R14 and Z = 50*1**R17 = 50
    assert z == pytest.approx(50.0, rel=1e-12)


@pytest.mark.parametrize("fn", [1.0, 10.0, 25.0])
def test_air_line_has_no_dispersion(fn):
    z = _impedance(kirsching_zl(1.0, fn, 1.0, 1.0, 1.0, 126.5))
    # ep_r=1: (ep_r-1)**6=0 so R9=0; R13 = R14 = 0.9408-0.9603 = -0.0195
    # ratio = 1, so Z = 126.5*1**R17 = 126.5
    assert z == pytest.approx(126.5, rel=1e-12)


@pytest.mark.parametrize(
    "u, fn, ep_r, ep_reff, ep_reff_f, zl_eff",
    [
        (1.0, 1.0, 9.8, 6.6, 6.65, 49.0),
        (1.0, 10.0, 9.8, 6.6, 7.4, 49.0),
        (0.2, 5.0, 4.4, 2.9, 3.05, 110.0),
        (3.0, 8.0, 2.2, 1.91, 1.97, 33.0),
        (10.0, 20.0, 10.2, 8.5, 9.6, 9.5),
        (0.5, 25.0, 12.9, 8.2, 10.4, 62.0),
    ],
)
def test_matches_published_equations(u, fn, ep_r, ep_reff, ep_reff_f, zl_eff):
    z = _impedance(kirsching_zl(u, fn, ep_r, ep_reff, ep_reff_f, zl_eff))
    # Z = zl_eff*(R13/R14)**R17, with R1..R17 written out in _reference
    expected = _reference(u, fn, ep_r, ep_reff, ep_reff_f, zl_eff)
    assert z == pytest.approx(expected, rel=1e-9)


def test_impedance_scales_linearly_with_static_impedance():
    z1 = _impedance(kirsching_zl(1.0, 10.0, 9.8, 6.6, 7.4, 25.0))
    z2 = _impedance(kirsching_zl(1.0, 10.0, 9.8, 6.6, 7.4, 75.0))
    # Z = zl_eff*(R13/R14)**R17 and no R term uses zl_eff: 75/25 = 3
    assert z2 == pytest.approx(3 * z1, rel=1e-12)


def test_array_frequency_is_evaluated_elementwise():
    fn = np.array([0.0, 2.0, 10.0, 20.0])
    ep_reff_f = np.array([6.6, 6.7, 7.4, 8.3])
    z = _impedance(kirsching_zl(1.0, fn, 9.8, 6.6, ep_reff_f, 49.0))
    # each element is 49*(R13/R14)**R17 at its own (fn, ep_reff_f)
    expected = _reference(1.0, fn, 9.8, 6.6, ep_reff_f, 49.0)
    np.testing.assert_allclose(z, expected, rtol=1e-9)


# LOOKS WRONG: the function is named "kirsching_zl" but the documentation says "Kirschning"; I would expect "kirschning_zl", the spelling of the author's name.

# NOT SETTLED: the unit of fn is not stated (these tests assume GHz*mm, as in the source paper); is that the intended unit?
# NOT SETTLED: the return value is not described (these tests take Z alone or the first item of a tuple); what does the function return, and in what order?
