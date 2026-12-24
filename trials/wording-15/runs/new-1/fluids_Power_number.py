import numpy as np
import pytest

from fluids.core import Power_number


def test_docstring_example():
    # 180 / (800 * 2.5^3 * 0.01^5) = 180 / (800 * 15.625 * 1e-10)
    # = 180 / 1.25e-6 = 1.44e8
    assert Power_number(P=180, L=0.01, N=2.5, rho=800.0) == pytest.approx(1.44e8, rel=1e-12)


def test_unit_power_number():
    # 1000 / (1000 * 1^3 * 1^5) = 1
    assert Power_number(P=1000.0, L=1.0, N=1.0, rho=1000.0) == pytest.approx(1.0, rel=1e-12)


def test_hand_computed_half_metre_agitator():
    # 5000 / (1000 * 2^3 * 0.5^5) = 5000 / (1000 * 8 * 0.03125) = 5000 / 250 = 20
    assert Power_number(P=5000.0, L=0.5, N=2.0, rho=1000.0) == pytest.approx(20.0, rel=1e-12)


def test_hand_computed_small_impeller():
    # 97.2 / (1000 * 2^3 * 0.3^5) = 97.2 / (1000 * 8 * 0.00243) = 97.2 / 19.44 = 5
    assert Power_number(P=97.2, L=0.3, N=2.0, rho=1000.0) == pytest.approx(5.0, rel=1e-12)


def test_positional_argument_order():
    # order is (P, L, N, rho): 12960 / (5 * 3^3 * 2^5) = 12960 / (5 * 27 * 32)
    # = 12960 / 4320 = 3
    assert Power_number(12960.0, 2.0, 3.0, 5.0) == pytest.approx(3.0, rel=1e-12)


def test_integer_inputs_use_true_division():
    # 1 / (1 * 1^3 * 2^5) = 1 / 32 = 0.03125
    assert Power_number(P=1, L=2, N=1, rho=1) == pytest.approx(0.03125, rel=1e-12)


@pytest.mark.parametrize(
    "kwargs, factor",
    [
        ({"P": 2.0}, 2.0),  # Po is proportional to P^1: 2
        ({"L": 2.0}, 1.0 / 32.0),  # L^-5: 2^-5 = 1/32
        ({"N": 2.0}, 1.0 / 8.0),  # N^-3: 2^-3 = 1/8
        ({"rho": 2.0}, 1.0 / 2.0),  # rho^-1: 1/2
    ],
)
def test_scaling_exponents(kwargs, factor):
    base = {"P": 350.0, "L": 0.4, "N": 3.0, "rho": 950.0}
    scaled = {key: value * kwargs.get(key, 1.0) for key, value in base.items()}
    assert Power_number(**scaled) == pytest.approx(Power_number(**base) * factor, rel=1e-12)


def test_recovers_power_number_over_a_range():
    # P is built as Po * rho * N^3 * L^5, so the function must return Po
    for Po in np.logspace(-1, 3, 9):
        rho, N, L = 1200.0, 1.7, 0.25
        P = Po * rho * N**3 * L**5
        assert Power_number(P=P, L=L, N=N, rho=rho) == pytest.approx(Po, rel=1e-12)


# WORDING: the Notes describe Po as "Power / Rotational inertia", and rotational inertia has units of kg*m^2; it should read as power divided by the characteristic inertial power, rho*N^3*D^5.
# WORDING: the equation uses D while the signature and parameter list use L; state that D = L or write the equation with L.
