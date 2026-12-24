import numpy as np
import pytest

from fluids.core import Fourier_mass


def test_documented_example():
    # 1e-9 * 1.5 / 2**2 = 1.5e-9 / 4 = 3.75e-10
    assert Fourier_mass(t=1.5, L=2, D=1e-9) == pytest.approx(3.75e-10, rel=1e-12, abs=0)


def test_positional_argument_order_is_t_L_D():
    # D*t/L^2 = 7 * 3 / 5**2 = 21 / 25 = 0.84
    assert Fourier_mass(3.0, 5.0, 7.0) == pytest.approx(0.84, rel=1e-12)


def test_keyword_arguments_in_any_order():
    # 7 * 3 / 5**2 = 0.84
    assert Fourier_mass(D=7.0, t=3.0, L=5.0) == pytest.approx(0.84, rel=1e-12)


def test_unit_inputs():
    # 1 * 1 / 1**2 = 1
    assert Fourier_mass(t=1.0, L=1.0, D=1.0) == pytest.approx(1.0, rel=1e-12)


def test_integer_inputs_use_true_division():
    # 1 * 1 / 2**2 = 0.25
    assert Fourier_mass(t=1, L=2, D=1) == pytest.approx(0.25, rel=1e-12)


def test_length_smaller_than_one():
    # 2e-9 * 100 / 0.001**2 = 2e-7 / 1e-6 = 0.2
    assert Fourier_mass(t=100.0, L=0.001, D=2e-9) == pytest.approx(0.2, rel=1e-12)


def test_large_fourier_number():
    # 2e-5 * 3600 / 0.01**2 = 0.072 / 1e-4 = 720
    assert Fourier_mass(t=3600.0, L=0.01, D=2e-5) == pytest.approx(720.0, rel=1e-12)


def test_linear_in_time():
    # base: 3 * 2 / 4**2 = 0.375; t tripled: 3 * 6 / 16 = 1.125
    assert Fourier_mass(t=2.0, L=4.0, D=3.0) == pytest.approx(0.375, rel=1e-12)
    assert Fourier_mass(t=6.0, L=4.0, D=3.0) == pytest.approx(1.125, rel=1e-12)


def test_linear_in_diffusivity():
    # D doubled from 3: 6 * 2 / 4**2 = 12 / 16 = 0.75
    assert Fourier_mass(t=2.0, L=4.0, D=6.0) == pytest.approx(0.75, rel=1e-12)


def test_inverse_square_in_length():
    # L doubled from 4: 3 * 2 / 8**2 = 6 / 64 = 0.09375
    assert Fourier_mass(t=2.0, L=8.0, D=3.0) == pytest.approx(0.09375, rel=1e-12)


def test_dimensionless_under_change_of_length_unit():
    # SI: 1e-9 * 50 / 0.02**2 = 5e-8 / 4e-4 = 1.25e-4
    # cm: 1e-5 * 50 / 2**2 = 5e-4 / 4 = 1.25e-4
    assert Fourier_mass(t=50.0, L=0.02, D=1e-9) == pytest.approx(1.25e-4, rel=1e-12, abs=0)
    assert Fourier_mass(t=50.0, L=2.0, D=1e-5) == pytest.approx(1.25e-4, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "t, L, D, expected",
    [
        (10.0, 0.5, 0.025, 1.0),    # 0.025 * 10 / 0.5**2 = 0.25 / 0.25 = 1
        (60.0, 0.1, 1e-6, 6e-3),    # 1e-6 * 60 / 0.1**2 = 6e-5 / 1e-2 = 6e-3
        (8.0, 10.0, 0.5, 0.04),     # 0.5 * 8 / 10**2 = 4 / 100 = 0.04
        (1e6, 100.0, 1e-9, 1e-7),   # 1e-9 * 1e6 / 100**2 = 1e-3 / 1e4 = 1e-7
    ],
)
def test_assorted_values(t, L, D, expected):
    assert Fourier_mass(t=t, L=L, D=D) == pytest.approx(expected, rel=1e-12, abs=0)


def test_numpy_scalar_inputs():
    # 7 * 3 / 5**2 = 0.84
    result = Fourier_mass(np.float64(3.0), np.float64(5.0), np.float64(7.0))
    assert np.isclose(result, 0.84, rtol=1e-12, atol=0.0)
