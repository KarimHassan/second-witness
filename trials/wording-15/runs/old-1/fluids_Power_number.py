import numpy as np
import pytest

from fluids.core import Power_number


def test_documented_example():
    # 180 / (800 * 2.5**3 * 0.01**5) = 180 / (800 * 15.625 * 1e-10)
    # = 180 / 1.25e-6 = 1.44e8
    result = Power_number(P=180, L=0.01, N=2.5, rho=800.0)
    assert result == pytest.approx(1.44e8, rel=1e-12)


def test_all_unit_inputs():
    # 1 / (1 * 1**3 * 1**5) = 1; no 2*pi factor, since N is in rev/s
    result = Power_number(P=1.0, L=1.0, N=1.0, rho=1.0)
    assert result == pytest.approx(1.0, rel=1e-12)


def test_water_like_case():
    # 1000 / (1000 * 2**3 * 0.5**5) = 1000 / (1000 * 8 * 0.03125)
    # = 1000 / 250 = 4
    result = Power_number(P=1000.0, L=0.5, N=2.0, rho=1000.0)
    assert result == pytest.approx(4.0, rel=1e-12)


def test_large_impeller_small_power_number():
    # 5000 / (1250 * 5**3 * 2**5) = 5000 / (1250 * 125 * 32)
    # = 5000 / 5e6 = 0.001
    result = Power_number(P=5000.0, L=2.0, N=5.0, rho=1250.0)
    assert result == pytest.approx(0.001, rel=1e-12, abs=0)


def test_positional_argument_order_is_P_L_N_rho():
    # 7776 / (4 * 3**3 * 2**5) = 7776 / (4 * 27 * 32) = 7776 / 3456 = 2.25
    result = Power_number(7776.0, 2.0, 3.0, 4.0)
    assert result == pytest.approx(2.25, rel=1e-12)


def test_integer_inputs_use_true_division():
    # 1 / (1 * 1**3 * 2**5) = 1/32 = 0.03125
    result = Power_number(P=1, L=2, N=1, rho=1)
    assert result == pytest.approx(0.03125, rel=1e-12)


def test_linear_in_power():
    # base: 1000 / (1000 * 8 * 0.03125) = 4; tripled power gives 3 * 4 = 12
    result = Power_number(P=3000.0, L=0.5, N=2.0, rho=1000.0)
    assert result == pytest.approx(12.0, rel=1e-12)


def test_inverse_in_density():
    # base = 4; doubled density gives 4 / 2 = 2
    result = Power_number(P=1000.0, L=0.5, N=2.0, rho=2000.0)
    assert result == pytest.approx(2.0, rel=1e-12)


def test_inverse_cube_in_speed():
    # base = 4; doubled speed gives 4 / 2**3 = 0.5
    result = Power_number(P=1000.0, L=0.5, N=4.0, rho=1000.0)
    assert result == pytest.approx(0.5, rel=1e-12)


def test_inverse_fifth_power_in_length():
    # base = 4; doubled length gives 4 / 2**5 = 0.125
    result = Power_number(P=1000.0, L=1.0, N=2.0, rho=1000.0)
    assert result == pytest.approx(0.125, rel=1e-12)


@pytest.mark.parametrize(
    "P, L, N, rho, expected",
    [
        # 1e-3 / (1 * 0.1**3 * 0.1**5) = 1e-3 / 1e-8 = 1e5
        (1e-3, 0.1, 0.1, 1.0, 1e5),
        # 1e6 / (1000 * 10**3 * 10**5) = 1e6 / 1e11 = 1e-5
        (1e6, 10.0, 10.0, 1000.0, 1e-5),
        # 13600 / (13600 * 10**3 * 0.1**5) = 13600 / 136 = 100
        (13600.0, 0.1, 10.0, 13600.0, 100.0),
    ],
)
def test_wide_range_of_magnitudes(P, L, N, rho, expected):
    result = Power_number(P=P, L=L, N=N, rho=rho)
    assert result == pytest.approx(expected, rel=1e-12, abs=0)


def test_dimensionless_under_change_of_units():
    # Scale mass by 2, length by 3, time by 5:
    # P [kg m^2 s^-3] factor = 2 * 9 / 125
    # L [m] factor = 3
    # N [s^-1] factor = 1/5
    # rho [kg m^-3] factor = 2 / 27
    # Po must remain 4
    result = Power_number(
        P=1000.0 * 2 * 9 / 125,
        L=0.5 * 3,
        N=2.0 / 5,
        rho=1000.0 * 2 / 27,
    )
    assert result == pytest.approx(4.0, rel=1e-12)


def test_random_inputs_match_equation():
    rng = np.random.default_rng(12345)
    for _ in range(100):
        P, L, N, rho = (float(v) for v in 10 ** rng.uniform(-2, 3, size=4))
        # Po = P / (rho * N^3 * L^5), evaluated in log space
        expected = np.exp(np.log(P) - np.log(rho) - 3 * np.log(N) - 5 * np.log(L))
        result = Power_number(P=P, L=L, N=N, rho=rho)
        assert result == pytest.approx(expected, rel=1e-10, abs=0)


# LOOKS WRONG: the Notes give Po = Power / "Rotational inertia"; I would expect power divided by a characteristic inertial power (rho*N^3*D^5), because rotational inertia has units of kg*m^2 and the ratio would not be dimensionless.
# LOOKS WRONG: the equation uses D while the signature and parameter list use L; I would expect one symbol (or a statement that D = L), because D is never defined.
