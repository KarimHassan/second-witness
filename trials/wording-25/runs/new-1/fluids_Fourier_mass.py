import numpy as np
import pytest

from fluids.core import Fourier_mass


def test_documented_example():
    # Fo = 1e-9 * 1.5 / 2**2 = 1.5e-9 / 4 = 3.75e-10
    result = Fourier_mass(t=1.5, L=2, D=1e-9)
    assert result == pytest.approx(3.75e-10, rel=1e-12, abs=0.0)


def test_unit_inputs_give_one():
    # Fo = 1 * 1 / 1**2 = 1
    assert Fourier_mass(t=1.0, L=1.0, D=1.0) == pytest.approx(1.0, rel=1e-12)


def test_distinct_values_identify_each_argument():
    # Fo = 7 * 3 / 5**2 = 21 / 25 = 0.84
    assert Fourier_mass(t=3.0, L=5.0, D=7.0) == pytest.approx(0.84, rel=1e-12)


def test_positional_argument_order_is_t_L_D():
    # t=3, L=5, D=7: Fo = 7 * 3 / 5**2 = 0.84
    assert Fourier_mass(3.0, 5.0, 7.0) == pytest.approx(0.84, rel=1e-12)


def test_integer_inputs_use_true_division():
    # Fo = 1 * 3 / 2**2 = 3 / 4 = 0.75
    assert Fourier_mass(t=3, L=2, D=1) == pytest.approx(0.75, rel=1e-12)


def test_length_below_one_metre():
    # Fo = 2e-9 * 3600 / 0.001**2 = 7.2e-6 / 1e-6 = 7.2
    result = Fourier_mass(t=3600.0, L=0.001, D=2e-9)
    assert result == pytest.approx(7.2, rel=1e-12)


def test_gas_phase_diffusivity():
    # Fo = 2e-5 * 10 / 0.05**2 = 2e-4 / 2.5e-3 = 0.08
    result = Fourier_mass(t=10.0, L=0.05, D=2e-5)
    assert result == pytest.approx(0.08, rel=1e-12)


def test_very_small_result_keeps_relative_accuracy():
    # Fo = 1e-14 * 0.01 / 10**2 = 1e-16 / 100 = 1e-18
    result = Fourier_mass(t=0.01, L=10.0, D=1e-14)
    assert result == pytest.approx(1e-18, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("factor", [0.1, 2.0, 10.0])
def test_linear_in_time(factor):
    # Base: Fo = 7 * 3 / 5**2 = 0.84; scaling t gives 0.84 * factor
    result = Fourier_mass(t=3.0 * factor, L=5.0, D=7.0)
    assert result == pytest.approx(0.84 * factor, rel=1e-12)


@pytest.mark.parametrize("factor", [0.1, 2.0, 10.0])
def test_linear_in_diffusivity(factor):
    # Base: Fo = 0.84; scaling D gives 0.84 * factor
    result = Fourier_mass(t=3.0, L=5.0, D=7.0 * factor)
    assert result == pytest.approx(0.84 * factor, rel=1e-12)


@pytest.mark.parametrize("factor", [0.1, 2.0, 10.0])
def test_inverse_square_in_length(factor):
    # Base: Fo = 0.84; scaling L gives 0.84 / factor**2
    result = Fourier_mass(t=3.0, L=5.0 * factor, D=7.0)
    assert result == pytest.approx(0.84 / factor**2, rel=1e-12)


def test_numpy_scalar_inputs():
    # Fo = 0.5 * 8 / 4**2 = 4 / 16 = 0.25
    result = Fourier_mass(t=np.float64(8.0), L=np.float64(4.0), D=np.float64(0.5))
    assert np.isclose(result, 0.25, rtol=1e-12, atol=0.0)
