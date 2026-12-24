import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate

# Equation under test:
#   Nu = 1.86 * (Di/L * Re * Pr)**(1/3) * (mu/mu_w)**0.14


def test_docstring_example():
    # Di/L*Re*Pr = 0.5/5 * 100000 * 1.1 = 11000
    # 11000**(1/3) = 22.2398...; 1.86 * 22.2398 = 41.3660...
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-9)


@pytest.mark.parametrize(
    "Re, Pr, L, Di, expected",
    [
        # 0.125/1 * 1000 * 8 = 1000; cube root = 10; 1.86*10 = 18.6
        (1000.0, 8.0, 1.0, 0.125, 18.6),
        # 0.001/1 * 2000 * 4 = 8; cube root = 2; 1.86*2 = 3.72
        (2000.0, 4.0, 1.0, 0.001, 3.72),
        # 0.02/2 * 1350 * 2 = 27; cube root = 3; 1.86*3 = 5.58
        (1350.0, 2.0, 2.0, 0.02, 5.58),
        # 0.05/4 * 1024 * 5 = 64; cube root = 4; 1.86*4 = 7.44
        (1024.0, 5.0, 4.0, 0.05, 7.44),
    ],
)
def test_without_viscosity_correction(Re, Pr, L, Di, expected):
    result = laminar_entry_Seider_Tate(Re=Re, Pr=Pr, L=L, Di=Di)
    assert result == pytest.approx(expected, rel=1e-9)


def test_viscosity_correction_bulk_greater_than_wall():
    # Base: 1.86 * (0.125*1000*8)**(1/3) = 18.6
    # (2e-3/1e-3)**0.14 = 2**0.14 = 1.1019051...
    # 18.6 * 1.1019051 = 20.49544 (approximately)
    result = laminar_entry_Seider_Tate(
        Re=1000.0, Pr=8.0, L=1.0, Di=0.125, mu=2e-3, mu_w=1e-3
    )
    assert result == pytest.approx(18.6 * 2.0**0.14, rel=1e-9)
    assert result == pytest.approx(20.49544, rel=1e-6)


def test_viscosity_correction_bulk_less_than_wall():
    # (1e-3/2e-3)**0.14 = 0.5**0.14 = 0.9075192...
    # 18.6 * 0.9075192 = 16.87986 (approximately)
    result = laminar_entry_Seider_Tate(
        Re=1000.0, Pr=8.0, L=1.0, Di=0.125, mu=1e-3, mu_w=2e-3
    )
    assert result == pytest.approx(18.6 * 0.5**0.14, rel=1e-9)
    assert result == pytest.approx(16.87986, rel=1e-6)


def test_equal_viscosities_give_no_correction():
    # (1e-3/1e-3)**0.14 = 1, so Nu = 18.6
    result = laminar_entry_Seider_Tate(
        Re=1000.0, Pr=8.0, L=1.0, Di=0.125, mu=1e-3, mu_w=1e-3
    )
    assert result == pytest.approx(18.6, rel=1e-9)


def test_depends_only_on_diameter_to_length_ratio():
    # Di/L = 0.125 in both cases, so both give 18.6
    small = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=1.0, Di=0.125)
    large = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=10.0, Di=1.25)
    assert small == pytest.approx(18.6, rel=1e-9)
    assert large == pytest.approx(18.6, rel=1e-9)


def test_length_scaling():
    # L multiplied by 8 scales Nu by 8**(-1/3) = 0.5; 18.6 * 0.5 = 9.3
    result = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=8.0, Di=0.125)
    assert result == pytest.approx(9.3, rel=1e-9)


def test_numpy_scalar_inputs():
    # Same case as above: 1.86 * 1000**(1/3) = 18.6
    result = laminar_entry_Seider_Tate(
        Re=np.float64(1000.0),
        Pr=np.float64(8.0),
        L=np.float64(1.0),
        Di=np.float64(0.125),
    )
    np.testing.assert_allclose(result, 18.6, rtol=1e-9)


# LOOKS WRONG: "Reynolds number should be less than 10000" for a laminar correlation; I would expect a limit near 2100-2300, because flow at Re near 10000 is not laminar.
# LOOKS WRONG: the example uses Re=100000; I would expect a laminar Re, because this contradicts the stated limit of 10000 and is well into turbulent flow.
# LOOKS WRONG: Pr is bounded as "no more than liquid metals" at 16700; I would expect this to refer to viscous oils, because liquid metals have Pr far below 1.
# LOOKS WRONG: the lower limit is given as Pr > 0.7; I would expect about 0.48 for the laminar Sieder-Tate form, as 0.7 is the limit usually quoted for the turbulent one.
# LOOKS WRONG: no lower limit on (Re*Pr*Di/L)^(1/3)*(mu/mu_w)^0.14 is stated; I would expect about 2, because for long pipes the equation falls below the fully developed Nu of 3.66.
# NOT SETTLED: only one of mu and mu_w supplied; should the function omit the viscosity correction or reject the input?
