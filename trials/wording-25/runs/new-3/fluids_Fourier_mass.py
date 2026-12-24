import numpy as np
import pytest

from fluids.core import Fourier_mass


def check(actual, expected):
    # abs=0 so that very small Fourier numbers are compared only relatively
    assert actual == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_documented_example():
    # D*t/L^2 = 1e-9*1.5/2^2 = 1.5e-9/4 = 3.75e-10
    check(Fourier_mass(t=1.5, L=2, D=1e-9), 3.75e-10)


def test_positional_argument_order_is_t_L_D():
    # t=7, L=5, D=3: 3*7/5^2 = 21/25 = 0.84
    check(Fourier_mass(7.0, 5.0, 3.0), 0.84)


def test_keyword_order_does_not_matter():
    # 3*7/5^2 = 21/25 = 0.84
    check(Fourier_mass(D=3.0, L=5.0, t=7.0), 0.84)


def test_unit_inputs():
    # 1*1/1^2 = 1
    check(Fourier_mass(t=1.0, L=1.0, D=1.0), 1.0)


def test_integer_inputs_do_not_truncate():
    # 1*3/2^2 = 3/4 = 0.75
    check(Fourier_mass(t=3, L=2, D=1), 0.75)


def test_length_smaller_than_one():
    # 2e-9*10/(1e-3)^2 = 2e-8/1e-6 = 0.02
    check(Fourier_mass(t=10.0, L=1e-3, D=2e-9), 0.02)


def test_result_greater_than_one():
    # 2e-5*3600/0.1^2 = 0.072/0.01 = 7.2
    check(Fourier_mass(t=3600.0, L=0.1, D=2e-5), 7.2)


def test_very_small_result():
    # 1e-12*1e-3/10^2 = 1e-15/100 = 1e-17
    check(Fourier_mass(t=1e-3, L=10.0, D=1e-12), 1e-17)


def test_linear_in_time():
    # base = 4*3/2^2 = 3; tripling t gives 4*9/4 = 9
    check(Fourier_mass(t=3.0, L=2.0, D=4.0), 3.0)
    check(Fourier_mass(t=9.0, L=2.0, D=4.0), 9.0)


def test_linear_in_diffusivity():
    # base = 4*3/2^2 = 3; D times 5 gives 20*3/4 = 15
    check(Fourier_mass(t=3.0, L=2.0, D=20.0), 15.0)


def test_inverse_square_in_length():
    # 4*3/2^2 = 3; doubling L gives 4*3/4^2 = 0.75
    check(Fourier_mass(t=3.0, L=2.0, D=4.0), 3.0)
    check(Fourier_mass(t=3.0, L=4.0, D=4.0), 0.75)


def test_invariant_under_change_of_length_unit():
    # SI: 2e-9*50/0.01^2 = 1e-7/1e-4 = 1e-3
    # cm: L = 1 cm, D = 2e-5 cm^2/s: 2e-5*50/1^2 = 1e-3
    check(Fourier_mass(t=50.0, L=0.01, D=2e-9), 1e-3)
    check(Fourier_mass(t=50.0, L=1.0, D=2e-5), 1e-3)


@pytest.mark.parametrize(
    "t, L, D, expected",
    [
        (100.0, 0.5, 1e-5, 4e-3),    # 1e-5*100/0.25 = 1e-3/0.25 = 4e-3
        (60.0, 0.02, 1e-9, 1.5e-4),  # 1e-9*60/4e-4 = 6e-8/4e-4 = 1.5e-4
        (8.0, 4.0, 0.5, 0.25),       # 0.5*8/16 = 4/16 = 0.25
    ],
)
def test_assorted_values(t, L, D, expected):
    check(Fourier_mass(t=t, L=L, D=D), expected)


def test_numpy_scalar_inputs():
    # 0.5*8/4^2 = 4/16 = 0.25
    check(Fourier_mass(np.float64(8.0), np.float64(4.0), np.float64(0.5)), 0.25)
