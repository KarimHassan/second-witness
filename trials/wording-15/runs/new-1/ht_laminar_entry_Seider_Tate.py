import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate

# Equation under test: Nu = 1.86 * (Di/L * Re * Pr)**(1/3) * (mu/mu_w)**0.14


@pytest.mark.parametrize(
    "Re, Pr, L, Di, expected",
    [
        # (0.02/0.02)*1000*8 = 8000; 8000^(1/3) = 20; 1.86*20 = 37.2
        (1000.0, 8.0, 0.02, 0.02, 37.2),
        # (0.002/2)*1000*27 = 27; 27^(1/3) = 3; 1.86*3 = 5.58
        (1000.0, 27.0, 2.0, 0.002, 5.58),
        # (0.05/0.5)*2000*5 = 1000; 1000^(1/3) = 10; 1.86*10 = 18.6
        (2000.0, 5.0, 0.5, 0.05, 18.6),
        # (0.01/1)*1600*4000 = 64000; 64000^(1/3) = 40; 1.86*40 = 74.4
        (1600.0, 4000.0, 1.0, 0.01, 74.4),
    ],
)
def test_without_viscosity_correction(Re, Pr, L, Di, expected):
    assert laminar_entry_Seider_Tate(Re=Re, Pr=Pr, L=L, Di=Di) == pytest.approx(expected, rel=1e-12)


def test_documented_example():
    # (0.5/5)*100000*1.1 = 11000; 11000^(1/3) = 22.23980; 1.86*22.23980 = 41.36603
    # Re is outside the laminar range; this checks only the arithmetic of the example.
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-12)


@pytest.mark.parametrize(
    "mu, mu_w, expected",
    [
        # ratio 2; 2^0.14 = 1.1019051; 37.2*1.1019051 = 40.99087
        (2e-3, 1e-3, 37.2 * np.exp(0.14 * np.log(2.0))),
        # ratio 0.5; 0.5^0.14 = 0.9075192; 37.2*0.9075192 = 33.75971
        (1e-3, 2e-3, 37.2 * np.exp(-0.14 * np.log(2.0))),
        # ratio 1; correction = 1; Nu = 37.2
        (1e-3, 1e-3, 37.2),
    ],
)
def test_with_viscosity_correction(mu, mu_w, expected):
    result = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=0.02, Di=0.02, mu=mu, mu_w=mu_w)
    assert result == pytest.approx(expected, rel=1e-12)


def test_length_scaling():
    # L multiplied by 8 multiplies Nu by 8^(-1/3) = 0.5; 37.2*0.5 = 18.6
    result = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=0.16, Di=0.02)
    assert result == pytest.approx(18.6, rel=1e-12)


def test_only_ratio_of_diameter_to_length_matters():
    # Di/L = 1 as in the 0.02/0.02 case, so Nu = 1.86*8000^(1/3) = 37.2
    result = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=3.0, Di=3.0)
    assert result == pytest.approx(37.2, rel=1e-12)


# LOOKS WRONG: "Reynolds number should be less than 10000", I would expect a laminar limit of about 2100-2300, because flows from there up to 10000 are transitional and this laminar correlation would give wrong Nu.
# LOOKS WRONG: The example uses Re=100000, I would expect a laminar Re such as 1000, because this input is turbulent and exceeds even the documented limit of 10000.
# LOOKS WRONG: No lower limit is given on (Re*Pr*Di/L)^(1/3)*(mu/mu_w)^0.14, I would expect the usual condition that it be at least about 2, because for long pipes the formula falls below the fully developed value (3.66 at constant wall temperature).

# NOT SETTLED: Only one of mu and mu_w is supplied; should the function silently omit the viscosity correction or reject the input?

# WORDING: "no less than air and no more than liquid metals" should refer to viscous liquids such as oils at the upper end, since liquid metals have very low Pr.
# WORDING: "this equation is provides very false results" should be "this equation provides very false results".
