import numpy as np
import pytest

from ht.conv_free_immersed import Nu_vertical_cylinder_Jakob_Linke_Morgan


def test_docstring_example():
    # Ra = 0.7 * 2e10 = 1.4e10 (turbulent)
    # Nu = 0.129 * (1.4e10)^(1/3) = 0.129 * 2410.14 = 310.908...
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(0.7, 2e10)
    assert result == pytest.approx(310.90835207860454, rel=1e-10)


def test_laminar_exact_fourth_root():
    # Ra = 0.8 * 2e5 = 1.6e5 = 20^4; Nu = 0.555 * 20 = 11.1
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(0.8, 2e5)
    assert result == pytest.approx(11.1, rel=1e-10)


def test_laminar_ra_1e6():
    # Ra = 1 * 1e6; Nu = 0.555 * 31.622776601683793 = 17.550641013934505
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(1.0, 1e6)
    assert result == pytest.approx(17.550641013934505, rel=1e-10)


def test_turbulent_exact_cube_root():
    # Ra = 5 * 2e8 = 1e9 = 1000^3; Nu = 0.129 * 1000 = 129
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(5.0, 2e8)
    assert result == pytest.approx(129.0, rel=1e-10)


def test_turbulent_second_exact_cube_root():
    # Ra = 0.9 * 3e10 = 2.7e10 = 3000^3; Nu = 0.129 * 3000 = 387
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(0.9, 3e10)
    assert result == pytest.approx(387.0, rel=1e-10)


def test_automatic_selection_below_transition():
    # Ra = 0.5 * 1e8 = 5e7 < 1e8, so laminar
    # Nu = 0.555 * (5e7)^0.25 = 0.555 * 84.08964152537146 = 46.66975104658116
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(0.5, 1e8)
    assert result == pytest.approx(46.66975104658116, rel=1e-10)


def test_automatic_selection_above_transition():
    # Ra = 2 * 1e8 = 2e8 > 1e8, so turbulent
    # Nu = 0.129 * (2e8)^(1/3) = 0.129 * 584.8035476425733 = 75.43965764589196
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(2.0, 1e8)
    assert result == pytest.approx(75.43965764589196, rel=1e-10)


def test_forced_turbulent_in_laminar_range():
    # Ra = 1 * 1e6; Nu = 0.129 * (1e6)^(1/3) = 0.129 * 100 = 12.9
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(1.0, 1e6, turbulent=True)
    assert result == pytest.approx(12.9, rel=1e-10)


def test_forced_laminar_in_turbulent_range():
    # Ra = 1 * 1e12; Nu = 0.555 * (1e12)^0.25 = 0.555 * 1000 = 555
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(1.0, 1e12, turbulent=False)
    assert result == pytest.approx(555.0, rel=1e-10)


@pytest.mark.parametrize("Pr, Gr", [(0.1, 1e7), (1.0, 1e6), (10.0, 1e5)])
def test_depends_on_product_of_pr_and_gr(Pr, Gr):
    # Ra = Pr * Gr = 1e6 in every case; Nu = 0.555 * (1e6)^0.25 = 17.550641013934505
    result = Nu_vertical_cylinder_Jakob_Linke_Morgan(Pr, Gr)
    assert np.isclose(result, 17.550641013934505, rtol=1e-10, atol=0.0)


# LOOKS WRONG: reference [1] title says "senkrechten und waagerechten Flaschen" (bottles), I would expect "Flächen" (surfaces), since vertical and horizontal surfaces is the sensible subject of a heat transfer paper.
