import numpy as np
import pytest

from fluids.core import Power_number


def test_documented_example():
    # 800 * 2.5**3 * 0.01**5 = 800 * 15.625 * 1e-10 = 1.25e-6; 180 / 1.25e-6 = 1.44e8
    assert Power_number(P=180, L=0.01, N=2.5, rho=800.0) == pytest.approx(1.44e8, rel=1e-12)


def test_all_unit_inputs():
    # 1 / (1 * 1**3 * 1**5) = 1
    assert Power_number(P=1.0, L=1.0, N=1.0, rho=1.0) == pytest.approx(1.0, rel=1e-12)


def test_water_like_case():
    # 1000 * 2**3 * 0.5**5 = 1000 * 8 * 0.03125 = 250; 1000 / 250 = 4
    assert Power_number(P=1000.0, L=0.5, N=2.0, rho=1000.0) == pytest.approx(4.0, rel=1e-12)


def test_turbine_sized_case():
    # 1000 * 3**3 * 0.3**5 = 1000 * 27 * 0.00243 = 65.61; 328.05 / 65.61 = 5
    assert Power_number(P=328.05, L=0.3, N=3.0, rho=1000.0) == pytest.approx(5.0, rel=1e-12)


def test_large_diameter_slow_speed():
    # 1200 * 0.5**3 * 2**5 = 1200 * 0.125 * 32 = 4800; 75 / 4800 = 0.015625
    assert Power_number(P=75.0, L=2.0, N=0.5, rho=1200.0) == pytest.approx(0.015625, rel=1e-12)


def test_positional_argument_order_is_P_L_N_rho():
    # 500 * 4**3 * 0.5**5 = 500 * 64 * 0.03125 = 1000; 3000 / 1000 = 3
    assert Power_number(3000.0, 0.5, 4.0, 500.0) == pytest.approx(3.0, rel=1e-12)


def test_integer_inputs_use_true_division():
    # 1 * 1**3 * 2**5 = 32; 1 / 32 = 0.03125
    assert Power_number(P=1, L=2, N=1, rho=1) == pytest.approx(0.03125, rel=1e-12)


def test_linear_in_power():
    # base case is 4; tripling P gives 3 * 4 = 12
    assert Power_number(P=3000.0, L=0.5, N=2.0, rho=1000.0) == pytest.approx(12.0, rel=1e-12)


def test_inverse_in_density():
    # base case is 4; doubling rho gives 4 / 2 = 2
    assert Power_number(P=1000.0, L=0.5, N=2.0, rho=2000.0) == pytest.approx(2.0, rel=1e-12)


def test_inverse_cube_in_speed():
    # base case is 4; doubling N gives 4 / 2**3 = 0.5
    assert Power_number(P=1000.0, L=0.5, N=4.0, rho=1000.0) == pytest.approx(0.5, rel=1e-12)


def test_inverse_fifth_power_in_length():
    # base case is 4; doubling L gives 4 / 2**5 = 0.125
    assert Power_number(P=1000.0, L=1.0, N=2.0, rho=1000.0) == pytest.approx(0.125, rel=1e-12)


@pytest.mark.parametrize("Po, L, N, rho", [
    (0.3, 0.1, 10.0, 998.0),
    (5.0, 1.5, 1.2, 1350.0),
    (70.0, 0.05, 0.8, 1.2),
])
def test_recovers_power_number_from_computed_power(Po, L, N, rho):
    # rearranged definition: P = Po * rho * N**3 * L**5
    P = Po * rho * np.power(N, 3) * np.power(L, 5)
    assert Power_number(P=P, L=L, N=N, rho=rho) == pytest.approx(Po, rel=1e-12)


# WORDING: the Notes describe Po as power divided by "rotational inertia", which is not the denominator rho*N^3*D^5 (units of W); it should say "characteristic inertial power".
# WORDING: the equation uses D while the signature and parameter list use L; write the equation with L or state that D = L.
