import numpy as np
import pytest

from fluids.core import Fourier_mass


def test_documented_example():
    # Fo = 1e-9 * 1.5 / 2**2 = 1.5e-9 / 4 = 3.75e-10
    assert Fourier_mass(t=1.5, L=2, D=1e-9) == pytest.approx(3.75e-10, rel=1e-12, abs=0)


def test_positional_argument_order_is_t_L_D():
    # t=7, L=5, D=3: Fo = 3 * 7 / 5**2 = 21 / 25 = 0.84
    assert Fourier_mass(7.0, 5.0, 3.0) == pytest.approx(0.84, rel=1e-12, abs=0)


def test_keyword_arguments_in_any_order():
    # Fo = 3 * 7 / 5**2 = 0.84
    assert Fourier_mass(D=3.0, L=5.0, t=7.0) == pytest.approx(0.84, rel=1e-12, abs=0)


def test_unit_values():
    # Fo = 1 * 1 / 1**2 = 1
    assert Fourier_mass(t=1.0, L=1.0, D=1.0) == pytest.approx(1.0, rel=1e-12, abs=0)


def test_integer_inputs_do_not_truncate():
    # Fo = 1 * 1 / 3**2 = 1/9
    assert Fourier_mass(t=1, L=3, D=1) == pytest.approx(1.0 / 9.0, rel=1e-12, abs=0)


def test_gas_phase_diffusion():
    # Fo = 2e-5 * 60 / 0.1**2 = 1.2e-3 / 1e-2 = 0.12
    assert Fourier_mass(t=60.0, L=0.1, D=2e-5) == pytest.approx(0.12, rel=1e-12, abs=0)


def test_liquid_phase_diffusion_small_length():
    # Fo = 1e-9 * 3600 / (1e-3)**2 = 3.6e-6 / 1e-6 = 3.6
    assert Fourier_mass(t=3600.0, L=1e-3, D=1e-9) == pytest.approx(3.6, rel=1e-12, abs=0)


def test_solid_diffusion_very_small_result():
    # Fo = 1e-14 * 10 / 2**2 = 1e-13 / 4 = 2.5e-14
    assert Fourier_mass(t=10.0, L=2.0, D=1e-14) == pytest.approx(2.5e-14, rel=1e-12, abs=0)


def test_large_result():
    # Fo = 1e-4 * 1e6 / (0.01)**2 = 100 / 1e-4 = 1e6
    assert Fourier_mass(t=1e6, L=0.01, D=1e-4) == pytest.approx(1e6, rel=1e-12, abs=0)


def test_linear_in_time():
    # base: 3 * 7 / 5**2 = 0.84; t tripled: 3 * 0.84 = 2.52
    assert Fourier_mass(t=21.0, L=5.0, D=3.0) == pytest.approx(2.52, rel=1e-12, abs=0)


def test_linear_in_diffusivity():
    # base: 3 * 7 / 5**2 = 0.84; D doubled: 2 * 0.84 = 1.68
    assert Fourier_mass(t=7.0, L=5.0, D=6.0) == pytest.approx(1.68, rel=1e-12, abs=0)


def test_inverse_square_in_length():
    # base: 3 * 7 / 5**2 = 0.84; L doubled: 0.84 / 4 = 0.21
    assert Fourier_mass(t=7.0, L=10.0, D=3.0) == pytest.approx(0.21, rel=1e-12, abs=0)


def test_invariant_under_length_unit_change():
    # m to cm: L * 100, D * 100**2; Fo = 3e4 * 7 / 500**2 = 210000 / 250000 = 0.84
    assert Fourier_mass(t=7.0, L=500.0, D=3e4) == pytest.approx(0.84, rel=1e-12, abs=0)


def test_matches_equation_over_range_of_magnitudes():
    for t in np.logspace(-3, 6, 4):
        for L in np.logspace(-6, 2, 5):
            for D in np.logspace(-14, -4, 6):
                # Fo = D * t / L**2, evaluated from the documented equation
                expected = float(D) * float(t) / (float(L) * float(L))
                result = Fourier_mass(float(t), float(L), float(D))
                assert result == pytest.approx(expected, rel=1e-12, abs=0)

# WORDING: "Calculates mass transfer Fourier number" is missing an article, and should read "Calculates the mass transfer Fourier number".
