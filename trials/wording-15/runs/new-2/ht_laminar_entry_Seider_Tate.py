import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate


@pytest.mark.parametrize(
    "Re, Pr, L, Di, expected",
    [
        # (1/8)*1000*8 = 1000; 1000^(1/3) = 10; 1.86*10 = 18.6
        (1000.0, 8.0, 8.0, 1.0, 18.6),
        # (0.02/5)*500*4 = 8; 8^(1/3) = 2; 1.86*2 = 3.72
        (500.0, 4.0, 5.0, 0.02, 3.72),
        # (0.05/50)*2000*13.5 = 27; 27^(1/3) = 3; 1.86*3 = 5.58
        (2000.0, 13.5, 50.0, 0.05, 5.58),
        # (0.01/1)*100*1000 = 1000; 1000^(1/3) = 10; 1.86*10 = 18.6
        (100.0, 1000.0, 1.0, 0.01, 18.6),
    ],
)
def test_without_viscosity_correction(Re, Pr, L, Di, expected):
    assert laminar_entry_Seider_Tate(Re=Re, Pr=Pr, L=L, Di=Di) == pytest.approx(expected, rel=1e-12)


def test_documented_example():
    # (0.5/5)*100000*1.1 = 11000; 11000^(1/3) = 22.2398; 1.86*22.2398 = 41.3660
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-12)


@pytest.mark.parametrize(
    "mu, mu_w, expected",
    [
        # 18.6*(2e-3/1e-3)^0.14 = 18.6*2^0.14 = 18.6*1.101905 = 20.4954
        (2e-3, 1e-3, 18.6 * 2.0**0.14),
        # 18.6*(1e-3/2e-3)^0.14 = 18.6*0.5^0.14 = 18.6/1.101905 = 16.8799
        (1e-3, 2e-3, 18.6 * 0.5**0.14),
        # 18.6*(1e-3/1e-3)^0.14 = 18.6*1 = 18.6
        (1e-3, 1e-3, 18.6),
    ],
)
def test_viscosity_correction(mu, mu_w, expected):
    result = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=8.0, Di=1.0, mu=mu, mu_w=mu_w)
    assert result == pytest.approx(expected, rel=1e-12)


def test_viscosity_correction_depends_only_on_ratio():
    # both pairs have mu/mu_w = 4, so Nu = 18.6*4^0.14 = 22.5838
    first = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=8.0, Di=1.0, mu=4e-3, mu_w=1e-3)
    second = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=8.0, Di=1.0, mu=0.8, mu_w=0.2)
    np.testing.assert_allclose([first, second], 18.6 * 4.0**0.14, rtol=1e-12)


def test_length_scaling():
    # L from 8 to 64 m: (1/64)*1000*8 = 125; 125^(1/3) = 5; 1.86*5 = 9.3
    result = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=64.0, Di=1.0)
    assert result == pytest.approx(9.3, rel=1e-12)


def test_depends_on_diameter_to_length_ratio():
    # Di/L = 1/8 in both cases, so both give 18.6
    small = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=0.08, Di=0.01)
    large = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=80.0, Di=10.0)
    np.testing.assert_allclose([small, large], 18.6, rtol=1e-12)


# LOOKS WRONG: "Reynolds number should be less than 10000" for a laminar correlation; expected a limit of about 2100-2300, because pipe flow above this is no longer laminar.
# LOOKS WRONG: The example uses Re=100000 for this laminar method; expected a laminar value such as Re=1000, because the documented input is turbulent and exceeds even the stated limit of 10000.
# LOOKS WRONG: No lower limit on the entry-length group is stated; expected a condition such as (Re*Pr*D/L)^(1/3)*(mu/mu_w)^0.14 >= 2, because for long pipes the formula falls toward zero instead of the fully developed Nu (about 3.66 at constant wall temperature).
# LOOKS WRONG: "no less than air and no more than liquid metals; 0.7 < Pr < 16700" is stated; expected the upper end to refer to viscous liquids such as oils, because liquid metals have Pr far below 1 and are outside this range.

# NOT SETTLED: The temperature difference behind the average Nu is not stated. Should h from this Nu be used with the arithmetic-mean or the log-mean temperature difference?
# NOT SETTLED: The result when only one of mu and mu_w is given is not stated. Should the correction be silently omitted, or should the call be rejected?

# WORDING: "Seider_Tate" in the function name (and "Prandlt" in the Notes) are misspelled; they should be "Sieder_Tate" and "Prandtl".
# WORDING: "this equation is provides very false results" should be "this equation provides very false results".
