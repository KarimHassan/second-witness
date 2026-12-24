import numpy as np
import pytest

from fluids.core import Power_number


def test_documented_example():
    # rho*N^3*L^5 = 800 * 15.625 * 1e-10 = 1.25e-6; 180 / 1.25e-6 = 1.44e8
    assert Power_number(P=180, L=0.01, N=2.5, rho=800.0) == pytest.approx(1.44e8, rel=1e-12)


def test_all_unit_inputs():
    # 1 / (1 * 1^3 * 1^5) = 1
    assert Power_number(P=1.0, L=1.0, N=1.0, rho=1.0) == pytest.approx(1.0, rel=1e-12)


def test_distinct_values():
    # L^5 = 0.5^5 = 0.03125; N^3 = 8; 1000 * 8 * 0.03125 = 250; 500 / 250 = 2
    assert Power_number(P=500.0, L=0.5, N=2.0, rho=1000.0) == pytest.approx(2.0, rel=1e-12)


def test_length_greater_than_one():
    # L^5 = 32; N^3 = 27; 2 * 27 * 32 = 1728; 8640 / 1728 = 5
    assert Power_number(P=8640.0, L=2.0, N=3.0, rho=2.0) == pytest.approx(5.0, rel=1e-12)


def test_integer_inputs():
    # L^5 = 32; N^3 = 8; 1 * 8 * 32 = 256; 64 / 256 = 0.25
    assert Power_number(P=64, L=2, N=2, rho=1) == pytest.approx(0.25, rel=1e-12)


def test_positional_argument_order():
    # order is (P, L, N, rho): 7776 / (4 * 3^3 * 2^5) = 7776 / 3456 = 2.25
    assert Power_number(7776.0, 2.0, 3.0, 4.0) == pytest.approx(2.25, rel=1e-12)


def test_speed_is_used_in_revolutions_per_second():
    # N = 10 rev/s, no 2*pi factor: 1e5 / (1000 * 1000 * 0.1^5) = 1e5 / 10 = 1e4
    assert Power_number(P=1.0e5, L=0.1, N=10.0, rho=1000.0) == pytest.approx(1.0e4, rel=1e-12)


def test_linear_in_power():
    # base = 500 / 250 = 2; tripling P gives 6
    assert Power_number(P=1500.0, L=0.5, N=2.0, rho=1000.0) == pytest.approx(6.0, rel=1e-12)


def test_inverse_in_density():
    # base = 2; doubling rho gives 1
    assert Power_number(P=500.0, L=0.5, N=2.0, rho=2000.0) == pytest.approx(1.0, rel=1e-12)


def test_inverse_cube_in_speed():
    # base = 2; doubling N gives 2 / 2^3 = 0.25
    assert Power_number(P=500.0, L=0.5, N=4.0, rho=1000.0) == pytest.approx(0.25, rel=1e-12)


def test_inverse_fifth_power_in_length():
    # base = 2; doubling L gives 2 / 2^5 = 0.0625
    assert Power_number(P=500.0, L=1.0, N=2.0, rho=1000.0) == pytest.approx(0.0625, rel=1e-12)


@pytest.mark.parametrize("Po", [0.3, 1.0, 5.0, 70.0])
def test_round_trip_from_power(Po):
    rho, N, L = 998.0, 1.7, 0.35
    # P = Po * rho * N^3 * L^5, so the function must recover Po
    P = Po * rho * np.power(N, 3) * np.power(L, 5)
    assert Power_number(P=P, L=L, N=N, rho=rho) == pytest.approx(Po, rel=1e-12)


# LOOKS WRONG: the Notes state Po = Power / Rotational inertia, I would expect power divided by the characteristic inertial power rho*N^3*D^5 (or drag force over inertial force), because rotational inertia has units kg*m^2 and that ratio is not dimensionless.
