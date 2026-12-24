import numpy as np
import pytest

from fluids.two_phase_voidage import Harms


def expected_harms(x, rhol, rhog, mul, mug, m, D):
    # G = m / (pi D^2 / 4)
    G = m / (np.pi * D**2 / 4.0)
    # Re_l = G (1 - x) D / mu_l
    Rel = G * (1.0 - x) * D / mul
    # Lockhart-Martinelli turbulent-turbulent parameter
    Xtt = ((1.0 - x) / x) ** 0.9 * (rhog / rhol) ** 0.5 * (mul / mug) ** 0.1
    term = (
        10.06
        * Rel ** -0.875
        * (1.74 + 0.104 * Rel ** 0.5) ** 2
        * (1.376 + 7.242 / Xtt ** 1.655) ** -0.5
    )
    return (1.0 - term) ** 2


def test_documented_example_hand_calculation():
    # G = 1/(pi*0.3^2/4) = 14.147106
    # Re_l = 14.147106*0.6*0.3/1e-3 = 2546.479
    # Xtt = 1.5^0.9 * (2.5/800)^0.5 * 100^0.1 = 1.440398*0.0559017*1.584893 = 0.127617
    # 7.242/Xtt^1.655 = 7.242/0.033134 = 218.57
    # (1.376 + 218.57)^-0.5 = 0.067429
    # (1.74 + 0.104*2546.479^0.5)^2 = 6.98811^2 = 48.8337
    # term = 10.06*0.00104669*48.8337*0.067429 = 0.034672
    # alpha = (1 - 0.034672)^2 = 0.931858
    result = Harms(0.4, 800.0, 2.5, 1e-3, 1e-5, m=1.0, D=0.3)
    assert result == pytest.approx(0.931858, rel=2e-5)


def test_second_hand_calculation():
    # G = 0.1/(pi*0.02^2/4) = 318.30989
    # Re_l = 318.30989*0.5*0.02/1e-3 = 3183.0989
    # Xtt = 1^0.9 * (10/1000)^0.5 * 100^0.1 = 10^-0.8 = 0.1584893
    # Xtt^1.655 = 10^-1.324 = 0.0474242
    # (1.376 + 7.242/0.0474242)^-0.5 = 154.0829^-0.5 = 0.080561
    # (1.74 + 0.104*3183.0989^0.5)^2 = 7.607572^2 = 57.87515
    # term = 10.06*0.000861006*57.87515*0.080561 = 0.040385
    # alpha = (1 - 0.040385)^2 = 0.920861
    result = Harms(0.5, 1000.0, 10.0, 1e-3, 1e-5, m=0.1, D=0.02)
    assert result == pytest.approx(0.920861, rel=2e-5)


@pytest.mark.parametrize(
    "x, rhol, rhog, mul, mug, m, D",
    [
        # Each expected value is the documented equation evaluated in expected_harms
        (0.1, 800.0, 2.5, 1e-3, 1e-5, 1.0, 0.3),
        (0.9, 800.0, 2.5, 1e-3, 1e-5, 1.0, 0.3),
        (0.3, 1200.0, 30.0, 2e-4, 1.2e-5, 0.05, 0.01),
        (0.7, 1100.0, 60.0, 1.5e-4, 1.4e-5, 0.02, 0.008),
        (0.5, 958.0, 0.6, 2.8e-4, 1.2e-5, 0.5, 0.05),
        (0.2, 600.0, 100.0, 1e-4, 2e-5, 2.0, 0.1),
    ],
)
def test_matches_documented_equation(x, rhol, rhog, mul, mug, m, D):
    expected = expected_harms(x, rhol, rhog, mul, mug, m, D)
    result = Harms(x, rhol, rhog, mul, mug, m, D)
    assert result == pytest.approx(expected, rel=1e-10)


def test_keyword_arguments_match_positional():
    # Same inputs passed by the documented names must give the same value
    positional = Harms(0.5, 1000.0, 10.0, 1e-3, 1e-5, 0.1, 0.02)
    keyword = Harms(x=0.5, rhol=1000.0, rhog=10.0, mul=1e-3, mug=1e-5, m=0.1, D=0.02)
    assert keyword == pytest.approx(positional, rel=1e-14)


def test_void_fraction_increases_with_quality():
    # Raising x lowers Xtt, which raises 7.242/Xtt^1.655 and shrinks the subtracted term
    # (for these turbulent liquid conditions), so alpha rises and stays within (0, 1)
    values = np.array(
        [Harms(x, 800.0, 2.5, 1e-3, 1e-5, 1.0, 0.3) for x in (0.1, 0.3, 0.5, 0.7, 0.9)]
    )
    assert np.all(np.diff(values) > 0)
    assert np.all((values > 0) & (values < 1))


# LOOKS WRONG: reference [1] for Harms is Tandon, Varma and Gupta (1985), which the Notes call reviewed, I would expect Harms, Li, Groll and Braun (2003), Int. J. Heat Mass Transfer 46, because the 1985 paper has different authors and is the source of the Tandon void fraction model.
