import numpy as np
import pytest

from fluids.core import Fourier_mass


def test_documented_example():
    # Fo = 1e-9 * 1.5 / 2**2 = 1.5e-9 / 4 = 3.75e-10
    assert Fourier_mass(t=1.5, L=2, D=1e-9) == pytest.approx(3.75e-10, rel=1e-12, abs=0)


def test_unit_values():
    # Fo = 1 * 1 / 1**2 = 1
    assert Fourier_mass(t=1.0, L=1.0, D=1.0) == pytest.approx(1.0, rel=1e-12)


def test_distinct_values_detect_argument_roles():
    # Fo = D*t/L**2 = 7 * 3 / 5**2 = 21 / 25 = 0.84
    assert Fourier_mass(t=3.0, L=5.0, D=7.0) == pytest.approx(0.84, rel=1e-12)


def test_positional_order_is_t_L_D():
    # Fo = 7 * 3 / 5**2 = 0.84
    assert Fourier_mass(3.0, 5.0, 7.0) == pytest.approx(0.84, rel=1e-12)


def test_small_length():
    # Fo = 2e-9 * 100 / (1e-3)**2 = 2e-7 / 1e-6 = 0.2
    assert Fourier_mass(t=100.0, L=1e-3, D=2e-9) == pytest.approx(0.2, rel=1e-12)


def test_large_result():
    # Fo = 2e-5 * 3600 / (0.01)**2 = 0.072 / 1e-4 = 720
    assert Fourier_mass(t=3600.0, L=0.01, D=2e-5) == pytest.approx(720.0, rel=1e-12)


def test_integer_inputs_use_true_division():
    # Fo = 1 * 1 / 2**2 = 0.25
    assert Fourier_mass(t=1, L=2, D=1) == pytest.approx(0.25, rel=1e-12)


def test_linear_in_time():
    # Fo(t=4) = 3 * 4 / 2**2 = 3; Fo(t=8) = 3 * 8 / 2**2 = 6
    assert Fourier_mass(t=4.0, L=2.0, D=3.0) == pytest.approx(3.0, rel=1e-12)
    assert Fourier_mass(t=8.0, L=2.0, D=3.0) == pytest.approx(6.0, rel=1e-12)


def test_linear_in_diffusivity():
    # Fo(D=6) = 6 * 4 / 2**2 = 6
    assert Fourier_mass(t=4.0, L=2.0, D=6.0) == pytest.approx(6.0, rel=1e-12)


def test_inverse_square_in_length():
    # Fo(L=4) = 3 * 4 / 4**2 = 12 / 16 = 0.75
    assert Fourier_mass(t=4.0, L=4.0, D=3.0) == pytest.approx(0.75, rel=1e-12)


def test_parameter_sweep_matches_equation():
    for t in np.logspace(-2, 4, 4):
        for L in np.logspace(-4, 1, 4):
            for D in np.logspace(-11, -4, 4):
                # Fo = D*t/L**2, evaluated directly from the documented equation
                expected = float(D) * float(t) / (float(L) * float(L))
                result = Fourier_mass(t=float(t), L=float(L), D=float(D))
                assert result == pytest.approx(expected, rel=1e-12, abs=0)
