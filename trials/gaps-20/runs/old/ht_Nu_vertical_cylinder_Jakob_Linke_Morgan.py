import numpy as np
import pytest

from ht.conv_free_immersed import Nu_vertical_cylinder_Jakob_Linke_Morgan

RTOL = 1e-10


def test_laminar_ra_1e5():
    # Ra = 1*1e5 = 1e5; 1e5**0.25 = 17.782794100389228; *0.555 = 9.869450725716022
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(1.0, 1e5)
    assert result == pytest.approx(9.869450725716022, rel=RTOL)


def test_laminar_uses_product_of_pr_and_gr():
    # Ra = 0.5*2e6 = 1e6; 1e6**0.25 = 31.622776601683793; *0.555 = 17.550641013942005
    expected = 0.555 * 31.622776601683793
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(0.5, 2e6)
    assert result == pytest.approx(expected, rel=RTOL)


def test_turbulent_ra_1e9():
    # Ra = 10*1e8 = 1e9; 1e9**(1/3) = 1000; *0.129 = 129
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(10.0, 1e8)
    assert result == pytest.approx(129.0, rel=RTOL)


def test_turbulent_ra_1e10():
    # Ra = 5*2e9 = 1e10; 1e10**(1/3) = 2154.4346900318838; *0.129 = 277.9220750141130
    expected = 0.129 * 2154.4346900318838
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(5.0, 2e9)
    assert result == pytest.approx(expected, rel=RTOL)


def test_documented_example():
    # Ra = 0.7*2e10 = 1.4e10; 1.4e10**(1/3) ~ 2410.14; *0.129 ~ 310.908
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(0.7, 2e10)
    assert result == pytest.approx(310.90835207860454, rel=RTOL)


def test_just_below_transition_is_laminar():
    # Ra = 9.9e7 < 1e8; 0.555*(9.9e7)**0.25 ~ 0.555*99.7491 ~ 55.361
    expected = 0.555 * 9.9e7**0.25
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(1.0, 9.9e7)
    assert result == pytest.approx(expected, rel=RTOL)


def test_just_above_transition_is_turbulent():
    # Ra = 1.01e8 > 1e8; 0.129*(1.01e8)**(1/3) ~ 0.129*465.701 ~ 60.075
    expected = 0.129 * 1.01e8 ** (1.0 / 3.0)
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(1.0, 1.01e8)
    assert result == pytest.approx(expected, rel=RTOL)


def test_forced_laminar_at_high_ra():
    # Ra = 1e10; 1e10**0.25 = 316.22776601683796; *0.555 = 175.50641013942
    expected = 0.555 * 316.22776601683796
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(1.0, 1e10, turbulent=False)
    assert result == pytest.approx(expected, rel=RTOL)


def test_forced_turbulent_at_low_ra():
    # Ra = 1e6; 1e6**(1/3) = 100; *0.129 = 12.9
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(1.0, 1e6, turbulent=True)
    assert result == pytest.approx(12.9, rel=RTOL)


def test_below_range_returns_laminar_extrapolation():
    # Ra = 1e2; 1e2**0.25 = 3.1622776601683795; *0.555 = 1.7550641013942
    expected = 0.555 * 3.1622776601683795
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(1.0, 1e2)
    assert result == pytest.approx(expected, rel=RTOL)


def test_above_range_returns_turbulent_extrapolation():
    # Ra = 1e13; 1e13**(1/3) = 21544.346900318838; *0.129 = 2779.22075014113
    expected = 0.129 * 21544.346900318838
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(1.0, 1e13)
    assert result == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize("Pr, Gr, turbulent", [(0.7, 1e6, False), (0.7, 2e10, True)])
def test_forcing_matching_regime_equals_automatic(Pr, Gr, turbulent):
    # Ra = 7e5 is laminar and Ra = 1.4e10 is turbulent, so forcing changes nothing
    automatic = Nu_vertical_cylinder_Jakob_Linke_Morgan(Pr, Gr)
    forced = Nu_vertical_cylinder_Jakob_Linke_Morgan(Pr, Gr, turbulent=turbulent)
    assert np.isclose(forced, automatic, rtol=RTOL, atol=0.0)

# NOT SETTLED: Both documented ranges exclude Ra = 1e8 exactly, where the laminar form gives 55.5 and the turbulent form about 59.88; which should automatic selection return there?
