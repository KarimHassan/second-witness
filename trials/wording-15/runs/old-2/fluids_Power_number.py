import numpy as np
import pytest

from fluids.core import Power_number


def test_docstring_example():
    # rho*N^3*L^5 = 800 * 2.5^3 * 0.01^5 = 800 * 15.625 * 1e-10 = 1.25e-6
    # Po = 180 / 1.25e-6 = 1.44e8
    assert Power_number(P=180, L=0.01, N=2.5, rho=800.0) == pytest.approx(1.44e8, rel=1e-12)


def test_all_unit_inputs():
    # 1 / (1 * 1^3 * 1^5) = 1
    assert Power_number(P=1.0, L=1.0, N=1.0, rho=1.0) == pytest.approx(1.0, rel=1e-12)


def test_water_like_case():
    # 1000 * 2^3 * 0.5^5 = 1000 * 8 * 0.03125 = 250
    # Po = 1000 / 250 = 4
    assert Power_number(P=1000.0, L=0.5, N=2.0, rho=1000.0) == pytest.approx(4.0, rel=1e-12)


def test_non_round_values():
    # 998.2 * 1.5^3 * 0.3^5 = 998.2 * 3.375 * 0.00243 = 8.18648775
    # Po = 500 / 8.18648775
    assert Power_number(P=500.0, L=0.3, N=1.5, rho=998.2) == pytest.approx(500.0 / 8.18648775, rel=1e-12)


def test_speed_below_one_revolution_per_second():
    # 80 * 0.5^3 * 1^5 = 80 * 0.125 = 10
    # Po = 10 / 10 = 1
    assert Power_number(P=10.0, L=1.0, N=0.5, rho=80.0) == pytest.approx(1.0, rel=1e-12)


def test_positional_argument_order():
    # Order is (P, L, N, rho)
    # 5 * 3^3 * 2^5 = 5 * 27 * 32 = 4320
    # Po = 8640 / 4320 = 2
    assert Power_number(8640.0, 2.0, 3.0, 5.0) == pytest.approx(2.0, rel=1e-12)


def test_integer_inputs_do_not_truncate():
    # 1 * 1^3 * 2^5 = 32
    # Po = 16 / 32 = 0.5
    assert Power_number(P=16, L=2, N=1, rho=1) == pytest.approx(0.5, rel=1e-12)


def test_recovers_known_power_number():
    # P = Po * rho * N^3 * L^5 = 5 * 1000 * 8 * 0.00032 = 12.8
    assert Power_number(P=12.8, L=0.2, N=2.0, rho=1000.0) == pytest.approx(5.0, rel=1e-12)


@pytest.mark.parametrize(
    "P_factor, L_factor, N_factor, rho_factor, Po_factor",
    [
        (3.0, 1.0, 1.0, 1.0, 3.0),       # Po ~ P^1
        (1.0, 2.0, 1.0, 1.0, 1.0 / 32),  # Po ~ L^-5, 2^-5 = 1/32
        (1.0, 1.0, 2.0, 1.0, 1.0 / 8),   # Po ~ N^-3, 2^-3 = 1/8
        (1.0, 1.0, 1.0, 4.0, 1.0 / 4),   # Po ~ rho^-1
    ],
)
def test_scaling_with_each_input(P_factor, L_factor, N_factor, rho_factor, Po_factor):
    # Base: 900 * 3^3 * 0.4^5 = 900 * 27 * 0.01024 = 248.832
    # Po = 750 / 248.832
    base = 750.0 / 248.832
    result = Power_number(
        P=750.0 * P_factor,
        L=0.4 * L_factor,
        N=3.0 * N_factor,
        rho=900.0 * rho_factor,
    )
    assert result == pytest.approx(base * Po_factor, rel=1e-12)


def test_dynamic_similarity():
    # Doubling L at fixed N and rho needs 2^5 = 32 times the power for the same Po
    # Base: 1000 * 1^3 * 0.1^5 = 0.01, Po = 0.05 / 0.01 = 5
    small = Power_number(P=0.05, L=0.1, N=1.0, rho=1000.0)
    large = Power_number(P=0.05 * 32, L=0.2, N=1.0, rho=1000.0)
    assert np.allclose([small, large], [5.0, 5.0], rtol=1e-12, atol=0.0)


# LOOKS WRONG: Notes state Po = Power / "Rotational inertia", I would expect Power / (rho*N^3*D^5), or a ratio of resistance force to inertial force, because rotational inertia (kg*m^2) divided into power does not give a dimensionless number.
