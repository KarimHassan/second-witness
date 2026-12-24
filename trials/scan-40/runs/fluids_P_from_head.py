import numpy as np
import pytest

from fluids.core import P_from_head


def test_documented_example():
    # 800 * 9.80665 * 5 = 4000 * 9.80665 = 39226.6 Pa
    assert P_from_head(head=5.0, rho=800.0) == pytest.approx(39226.6, rel=1e-12)


def test_default_g_is_standard_gravity():
    # 1 * 9.80665 * 1 = 9.80665 Pa (value of g implied by the documented example)
    assert P_from_head(head=1.0, rho=1.0) == pytest.approx(9.80665, rel=1e-12)


def test_water_with_default_g():
    # 1000 * 9.80665 * 10 = 10000 * 9.80665 = 98066.5 Pa
    assert P_from_head(10.0, 1000.0) == pytest.approx(98066.5, rel=1e-12)


def test_explicit_g():
    # 1000 * 10 * 3 = 30000 Pa
    assert P_from_head(head=3.0, rho=1000.0, g=10.0) == pytest.approx(30000.0, rel=1e-12)


def test_positional_argument_order():
    # order is (head, rho, g): 900 * 2 * 7 = 12600 Pa
    assert P_from_head(7.0, 900.0, 2.0) == pytest.approx(12600.0, rel=1e-12)


def test_lunar_gravity():
    # 1000 * 1.62 * 2.5 = 2500 * 1.62 = 4050 Pa
    assert P_from_head(head=2.5, rho=1000.0, g=1.62) == pytest.approx(4050.0, rel=1e-12)


def test_gas_density():
    # 1.2 * 9.80665 * 100 = 120 * 9.80665 = 1176.798 Pa
    assert P_from_head(head=100.0, rho=1.2) == pytest.approx(1176.798, rel=1e-12)


def test_dense_fluid():
    # 13600 * 9.80665 * 0.76 = 10336 * 9.80665 = 101361.5344 Pa
    assert P_from_head(head=0.76, rho=13600.0) == pytest.approx(101361.5344, rel=1e-12)


def test_zero_head():
    # 1000 * 9.80665 * 0 = 0 Pa
    assert P_from_head(head=0.0, rho=1000.0) == pytest.approx(0.0, abs=1e-12)


def test_negative_head():
    # 1000 * 9.80665 * (-2) = -19613.3 Pa
    assert P_from_head(head=-2.0, rho=1000.0) == pytest.approx(-19613.3, rel=1e-12)


@pytest.mark.parametrize(
    "head, rho, g, expected",
    [
        (1e-6, 1000.0, 9.80665, 0.00980665),  # 1000 * 9.80665 * 1e-6 = 0.00980665
        (1e4, 1025.0, 9.80665, 100518162.5),  # 1025 * 9.80665 = 10051.81625; * 1e4 = 100518162.5
        (4.0, 850.0, 9.81, 33354.0),          # 850 * 9.81 = 8338.5; * 4 = 33354
    ],
)
def test_range_of_inputs(head, rho, g, expected):
    assert P_from_head(head=head, rho=rho, g=g) == pytest.approx(expected, rel=1e-12)


def test_linearity_over_several_heads():
    heads = [1.0, 2.0, 4.0]
    results = np.array([P_from_head(h, 500.0, 10.0) for h in heads])
    # 500 * 10 * [1, 2, 4] = [5000, 10000, 20000] Pa
    np.testing.assert_allclose(results, np.array([5000.0, 10000.0, 20000.0]), rtol=1e-12)
