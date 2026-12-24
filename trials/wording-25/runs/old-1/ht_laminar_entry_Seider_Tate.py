import numpy as np
import pytest

from ht.conv_internal import laminar_entry_Seider_Tate


def test_documented_example():
    # (D/L)*Re*Pr = (0.5/5)*100000*1.1 = 11000
    # 11000**(1/3) = 22.239801; 1.86*22.239801 = 41.366030
    result = laminar_entry_Seider_Tate(Re=100000, Pr=1.1, L=5, Di=0.5)
    assert result == pytest.approx(41.366029684589265, rel=1e-12)


@pytest.mark.parametrize(
    "Re, Pr, L, Di, expected",
    [
        # (1/8)*1000*8 = 1000; cube root = 10; 1.86*10 = 18.6
        (1000.0, 8.0, 8.0, 1.0, 18.6),
        # (0.01/1)*500*5.4 = 27; cube root = 3; 1.86*3 = 5.58
        (500.0, 5.4, 1.0, 0.01, 5.58),
        # (0.02/2)*1600*4 = 64; cube root = 4; 1.86*4 = 7.44
        (1600.0, 4.0, 2.0, 0.02, 7.44),
        # (0.05/4)*2000*5 = 125; cube root = 5; 1.86*5 = 9.3
        (2000.0, 5.0, 4.0, 0.05, 9.3),
    ],
)
def test_no_viscosity_correction(Re, Pr, L, Di, expected):
    result = laminar_entry_Seider_Tate(Re=Re, Pr=Pr, L=L, Di=Di)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "mu, mu_w, expected",
    [
        # 18.6*(1e-3/5e-4)**0.14 = 18.6*2**0.14 = 18.6*1.101905 = 20.49543
        (1e-3, 5e-4, 18.6 * 2.0**0.14),
        # 18.6*(5e-4/1e-3)**0.14 = 18.6*0.5**0.14 = 18.6/1.101905 = 16.87986
        (5e-4, 1e-3, 18.6 * 0.5**0.14),
        # equal viscosities: 18.6*1**0.14 = 18.6
        (2e-3, 2e-3, 18.6),
    ],
)
def test_viscosity_correction(mu, mu_w, expected):
    # (1/8)*1000*8 = 1000; 1.86*1000**(1/3) = 18.6 before correction
    result = laminar_entry_Seider_Tate(Re=1000.0, Pr=8.0, L=8.0, Di=1.0,
                                       mu=mu, mu_w=mu_w)
    assert result == pytest.approx(expected, rel=1e-12)


def test_depends_on_diameter_to_length_ratio():
    # D/L = 0.01 in both cases; 0.01*1600*4 = 64; 1.86*4 = 7.44
    small = laminar_entry_Seider_Tate(Re=1600.0, Pr=4.0, L=1.0, Di=0.01)
    large = laminar_entry_Seider_Tate(Re=1600.0, Pr=4.0, L=100.0, Di=1.0)
    assert small == pytest.approx(7.44, rel=1e-12)
    assert large == pytest.approx(7.44, rel=1e-12)


def test_cube_root_scaling_with_length():
    # L = 2: (0.02/2)*1600*4 = 64; Nu = 7.44
    # L = 16: (0.02/16)*1600*4 = 8; Nu = 1.86*2 = 3.72
    short = laminar_entry_Seider_Tate(Re=1600.0, Pr=4.0, L=2.0, Di=0.02)
    long = laminar_entry_Seider_Tate(Re=1600.0, Pr=4.0, L=16.0, Di=0.02)
    assert np.allclose([short, long], [7.44, 3.72], rtol=1e-12, atol=0.0)


# LOOKS WRONG: the example uses Re=100000 for a laminar correlation, I would expect a laminar Re such as 1000, because it is turbulent and breaks the stated Re < 10000 limit.
# LOOKS WRONG: "Reynolds number should be less than 10000" is stated, I would expect a limit of about 2100-2300, because pipe flow is not laminar up to 10000.
# LOOKS WRONG: Pr is bounded by "no less than air and no more than liquid metals", I would expect the upper end to be described as viscous oils, because liquid metals have very low Pr (about 0.01), far below 16700.
# NOT SETTLED: only one of mu and mu_w may be supplied, so should the function then omit the viscosity correction or reject the input?
