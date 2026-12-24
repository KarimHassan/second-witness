import numpy as np
import pytest

from fluids.core import Power_number


def test_documented_example():
    # rho*N^3 = 800 * 2.5^3 = 800 * 15.625 = 12500
    # D^5 = 0.01^5 = 1e-10
    # Po = 180 / (12500 * 1e-10) = 180 / 1.25e-6 = 1.44e8
    result = Power_number(P=180, L=0.01, N=2.5, rho=800.0)
    assert result == pytest.approx(1.44e8, rel=1e-12)


def test_all_unity_inputs():
    # Po = 1 / (1 * 1^3 * 1^5) = 1
    assert Power_number(P=1.0, L=1.0, N=1.0, rho=1.0) == pytest.approx(1.0, rel=1e-12)


def test_water_agitator():
    # 1000 * 2^3 * 0.5^5 = 1000 * 8 * 0.03125 = 250
    # Po = 1000 / 250 = 4
    result = Power_number(P=1000.0, L=0.5, N=2.0, rho=1000.0)
    assert result == pytest.approx(4.0, rel=1e-12)


def test_non_power_of_two_inputs():
    # 900 * 3^3 * 0.3^5 = 900 * 27 * 0.00243 = 59.049
    # Po = 295.245 / 59.049 = 5
    result = Power_number(P=295.245, L=0.3, N=3.0, rho=900.0)
    assert result == pytest.approx(5.0, rel=1e-12)


def test_gas_with_slow_large_impeller():
    # 1.2 * 0.5^3 * 2^5 = 1.2 * 0.125 * 32 = 4.8
    # Po = 12 / 4.8 = 2.5
    result = Power_number(P=12.0, L=2.0, N=0.5, rho=1.2)
    assert result == pytest.approx(2.5, rel=1e-12)


def test_positional_argument_order():
    # Order is (P, L, N, rho)
    # 7 * 5^3 * 2^5 = 7 * 125 * 32 = 28000
    # Po = 56000 / 28000 = 2
    assert Power_number(56000.0, 2.0, 5.0, 7.0) == pytest.approx(2.0, rel=1e-12)


def test_integer_inputs_use_true_division():
    # 1 * 1^3 * 2^5 = 32
    # Po = 1 / 32 = 0.03125
    assert Power_number(P=1, L=2, N=1, rho=1) == pytest.approx(0.03125, rel=1e-12)


@pytest.mark.parametrize(
    "kwargs, factor",
    [
        ({"P": 2000.0}, 2.0),       # Po ~ P^1: 2^1 = 2
        ({"L": 1.0}, 1.0 / 32.0),   # Po ~ L^-5: 2^-5 = 1/32
        ({"N": 4.0}, 1.0 / 8.0),    # Po ~ N^-3: 2^-3 = 1/8
        ({"rho": 2000.0}, 0.5),     # Po ~ rho^-1: 2^-1 = 1/2
    ],
)
def test_scaling_with_each_variable(kwargs, factor):
    inputs = {"P": 1000.0, "L": 0.5, "N": 2.0, "rho": 1000.0}
    inputs.update(kwargs)
    # Base Po = 1000 / (1000 * 8 * 0.03125) = 4
    assert Power_number(**inputs) == pytest.approx(4.0 * factor, rel=1e-12)


@pytest.mark.parametrize(
    "P, L, N, rho",
    [
        (0.5, 0.05, 20.0, 998.0),
        (250.0, 0.2, 4.0, 1260.0),
        (75000.0, 1.8, 1.5, 1450.0),
    ],
)
def test_matches_documented_equation(P, L, N, rho):
    # Po = P / (rho * N^3 * D^5), with D = L
    expected = P / (rho * np.power(N, 3) * np.power(L, 5))
    assert Power_number(P, L, N, rho) == pytest.approx(expected, rel=1e-12)


# WORDING: the Notes describe Po as power divided by "rotational inertia", but rho*N^3*D^5 has units of power, so it should read as the ratio of applied power to the characteristic inertial power.
# WORDING: the equation uses D while the signature and parameter list use L, so it should state that D = L or use one symbol.
