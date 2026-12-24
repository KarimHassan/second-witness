import numpy as np
import pytest

from fluids.core import Fourier_mass


def test_documented_example():
    # D*t/L^2 = 1e-9*1.5/2^2 = 1.5e-9/4 = 3.75e-10
    assert Fourier_mass(t=1.5, L=2, D=1e-9) == pytest.approx(3.75e-10, rel=1e-12, abs=0)


def test_positional_argument_order():
    # signature is (t, L, D): D*t/L^2 = 7*3/5^2 = 21/25 = 0.84
    assert Fourier_mass(3.0, 5.0, 7.0) == pytest.approx(0.84, rel=1e-12)


def test_unit_length():
    # 0.25*8/1^2 = 2.0
    assert Fourier_mass(t=8.0, L=1.0, D=0.25) == pytest.approx(2.0, rel=1e-12)


def test_length_below_one():
    # 2e-9*100/(0.001)^2 = 2e-7/1e-6 = 0.2
    assert Fourier_mass(t=100.0, L=0.001, D=2e-9) == pytest.approx(0.2, rel=1e-12)


def test_integer_inputs():
    # 3*2/4^2 = 6/16 = 0.375
    assert Fourier_mass(t=2, L=4, D=3) == pytest.approx(0.375, rel=1e-12)


def test_large_values():
    # 1e-5*86400/10^2 = 0.864/100 = 0.00864
    assert Fourier_mass(t=86400.0, L=10.0, D=1e-5) == pytest.approx(0.00864, rel=1e-12)


def test_linear_in_time():
    # base: 2*3/2^2 = 1.5; doubling t gives 3.0
    assert Fourier_mass(t=3.0, L=2.0, D=2.0) == pytest.approx(1.5, rel=1e-12)
    assert Fourier_mass(t=6.0, L=2.0, D=2.0) == pytest.approx(3.0, rel=1e-12)


def test_linear_in_diffusivity():
    # 6*3/2^2 = 18/4 = 4.5, three times the value 1.5 at D=2
    assert Fourier_mass(t=3.0, L=2.0, D=6.0) == pytest.approx(4.5, rel=1e-12)


def test_inverse_square_in_length():
    # 2*3/4^2 = 6/16 = 0.375, one quarter of the value 1.5 at L=2
    assert Fourier_mass(t=3.0, L=4.0, D=2.0) == pytest.approx(0.375, rel=1e-12)


def test_unit_system_invariance():
    # SI: 1e-6*50/0.1^2 = 5e-5/0.01 = 0.005
    # cm: D = 1e-2 cm^2/s, L = 10 cm: 1e-2*50/10^2 = 0.005
    assert Fourier_mass(t=50.0, L=0.1, D=1e-6) == pytest.approx(0.005, rel=1e-12)
    assert Fourier_mass(t=50.0, L=10.0, D=1e-2) == pytest.approx(0.005, rel=1e-12)


def test_array_of_times():
    # D/L^2 = 4/2^2 = 1, so Fo equals t
    t = np.array([1.0, 2.5, 10.0])
    np.testing.assert_allclose(Fourier_mass(t=t, L=2.0, D=4.0), [1.0, 2.5, 10.0], rtol=1e-12)
