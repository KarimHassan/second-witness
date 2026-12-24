import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate


def test_documented_example():
    # D/L = 0.5/5 = 0.1; 0.1*100000*1.1 = 11000
    # 1.86 * 11000^(1/3) = 1.86 * 22.23980 = 41.36603
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-12)


def test_exact_cube_without_viscosity_correction():
    # D/L = 0.125; 0.125*2000*4 = 1000; 1000^(1/3) = 10; 1.86*10 = 18.6
    result = laminar_entry_Seider_Tate(Re=2000, Pr=4, L=1, Di=0.125)
    assert result == pytest.approx(18.6, rel=1e-12)


def test_typical_laminar_case():
    # D/L = 0.02/2 = 0.01; 0.01*1000*5 = 50
    # 1.86 * 50^(1/3) = 1.86 * 3.6840315 = 6.8522986
    result = laminar_entry_Seider_Tate(Re=1000, Pr=5, L=2, Di=0.02)
    assert result == pytest.approx(1.86 * np.cbrt(50.0), rel=1e-12)


def test_heating_viscosity_correction():
    # Base = 18.6; mu/mu_w = 1e-3/5e-4 = 2
    # 18.6 * 2^0.14 = 18.6 * 1.1019051 = 20.49544
    result = laminar_entry_Seider_Tate(
        Re=2000, Pr=4, L=1, Di=0.125, mu=1e-3, mu_w=5e-4
    )
    assert result == pytest.approx(18.6 * 2.0**0.14, rel=1e-12)


def test_cooling_viscosity_correction():
    # Base = 18.6; mu/mu_w = 5e-4/1e-3 = 0.5
    # 18.6 * 0.5^0.14 = 18.6 / 1.1019051 = 16.87986
    result = laminar_entry_Seider_Tate(
        Re=2000, Pr=4, L=1, Di=0.125, mu=5e-4, mu_w=1e-3
    )
    assert result == pytest.approx(18.6 * 0.5**0.14, rel=1e-12)


def test_equal_viscosities_give_no_correction():
    # (2e-3/2e-3)^0.14 = 1, so Nu = 18.6
    result = laminar_entry_Seider_Tate(
        Re=2000, Pr=4, L=1, Di=0.125, mu=2e-3, mu_w=2e-3
    )
    assert result == pytest.approx(18.6, rel=1e-12)


def test_high_prandtl_oil():
    # D/L = 0.01/1 = 0.01; 0.01*100*1000 = 1000; 1.86*10 = 18.6
    result = laminar_entry_Seider_Tate(Re=100, Pr=1000, L=1, Di=0.01)
    assert result == pytest.approx(18.6, rel=1e-12)


@pytest.mark.parametrize(
    "Re, Pr, L, Di",
    [
        (500.0, 0.7, 3.0, 0.05),
        (1500.0, 50.0, 10.0, 0.025),
        (2200.0, 16000.0, 4.0, 0.1),
    ],
)
def test_matches_documented_equation(Re, Pr, L, Di):
    # Nu = 1.86 * (Di/L * Re * Pr)^(1/3), evaluated directly from the docstring
    expected = 1.86 * np.cbrt(Di / L * Re * Pr)
    result = laminar_entry_Seider_Tate(Re=Re, Pr=Pr, L=L, Di=Di)
    assert result == pytest.approx(expected, rel=1e-12)


def test_length_scaling():
    # Nu is proportional to L^(-1/3), so 8 times the length halves Nu
    short = laminar_entry_Seider_Tate(Re=1000, Pr=5, L=1, Di=0.02)
    long = laminar_entry_Seider_Tate(Re=1000, Pr=5, L=8, Di=0.02)
    assert long == pytest.approx(short / 2, rel=1e-12)


# LOOKS WRONG: the Notes allow Re < 10000 for a laminar correlation, I would expect a limit of about 2300 (pipe diameter basis), because flow above that is generally no longer laminar.
# LOOKS WRONG: the example uses Re=100000, I would expect a laminar value, because it breaks both the stated limit of 10000 and the laminar regime.
# LOOKS WRONG: Pr is bounded by "no less than air and no more than liquid metals", I would expect the upper end to be described as viscous oils, because liquid metals have very low Pr (of order 0.01), far below air.
# NOT SETTLED: supplying only one of mu or mu_w has no documented meaning; should the viscosity correction be silently omitted, or should the call be rejected?
