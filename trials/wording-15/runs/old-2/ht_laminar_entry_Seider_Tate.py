import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate


def test_documented_example():
    # Re*Pr*Di/L = 100000*1.1*0.5/5 = 11000
    # 1.86*11000**(1/3) = 1.86*22.2398 = 41.366
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-12)


@pytest.mark.parametrize(
    "Re, Pr, L, Di, expected",
    [
        # 1000*10*0.1/1 = 1000; 1.86*1000**(1/3) = 1.86*10 = 18.6
        (1000.0, 10.0, 1.0, 0.1, 18.6),
        # 2000*4*0.02/20 = 8; 1.86*8**(1/3) = 1.86*2 = 3.72
        (2000.0, 4.0, 20.0, 0.02, 3.72),
        # 500*5.4*0.05/5 = 27; 1.86*27**(1/3) = 1.86*3 = 5.58
        (500.0, 5.4, 5.0, 0.05, 5.58),
        # 1600*100*0.01/25 = 64; 1.86*64**(1/3) = 1.86*4 = 7.44
        (1600.0, 100.0, 25.0, 0.01, 7.44),
    ],
)
def test_without_viscosity_correction(Re, Pr, L, Di, expected):
    assert laminar_entry_Seider_Tate(Re=Re, Pr=Pr, L=L, Di=Di) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "mu, mu_w, expected",
    [
        # mu/mu_w = 2; 18.6*2**0.14 = 18.6*1.101905 = 20.4954
        (2e-3, 1e-3, 18.6 * 2.0**0.14),
        # mu/mu_w = 0.5; 18.6*0.5**0.14 = 18.6/1.101905 = 16.8799
        (1e-3, 2e-3, 18.6 * 0.5**0.14),
        # mu/mu_w = 10; 18.6*10**0.14 = 18.6*1.380384 = 25.6751
        (1e-2, 1e-3, 18.6 * 10.0**0.14),
        # mu/mu_w = 1; 18.6*1**0.14 = 18.6
        (5e-4, 5e-4, 18.6),
    ],
)
def test_with_viscosity_correction(mu, mu_w, expected):
    result = laminar_entry_Seider_Tate(Re=1000.0, Pr=10.0, L=1.0, Di=0.1, mu=mu, mu_w=mu_w)
    assert result == pytest.approx(expected, rel=1e-12)


def test_depends_on_diameter_to_length_ratio():
    # Di/L = 0.1 in both cases, so both give 1.86*(1000*10*0.1)**(1/3) = 18.6
    small = laminar_entry_Seider_Tate(Re=1000.0, Pr=10.0, L=1.0, Di=0.1)
    large = laminar_entry_Seider_Tate(Re=1000.0, Pr=10.0, L=30.0, Di=3.0)
    assert np.allclose([small, large], [18.6, 18.6], rtol=1e-12, atol=0.0)


def test_length_scaling():
    # L multiplied by 8 multiplies Nu by 8**(-1/3) = 0.5; 18.6*0.5 = 9.3
    result = laminar_entry_Seider_Tate(Re=1000.0, Pr=10.0, L=8.0, Di=0.1)
    assert result == pytest.approx(9.3, rel=1e-12)


# LOOKS WRONG: "Reynolds number should be less than 10000" for a laminar correlation, I would expect a limit near 2300, since pipe flow above that is transitional or turbulent.
# LOOKS WRONG: the example uses Re=100000, I would expect a laminar value, since this is above both the stated limit of 10000 and the laminar range.
# LOOKS WRONG: Pr is to be "no more than liquid metals" yet below 16700, I would expect that phrase to be removed or replaced with viscous oils, since liquid metals have very low Pr (well below 0.7).
# NOT SETTLED: only one of mu and mu_w is supplied; should the viscosity correction be silently omitted, or the call rejected as incomplete?
