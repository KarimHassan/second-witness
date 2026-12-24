import numpy as np
import pytest

from ht.conduction import S_isothermal_pipe_to_isothermal_pipe


def test_documented_example():
    # x = (4*1^2 - 0.1^2 - 0.2^2)/(2*0.1*0.2) = 3.95/0.04 = 98.75
    # S = 2*pi*1/acosh(98.75) = 1.188711034982268
    result = S_isothermal_pipe_to_isothermal_pipe(0.1, 0.2, 1, 1)
    assert result == pytest.approx(1.188711034982268, rel=1e-12)


def test_equal_diameters_exact_logarithm():
    # x = (4*1.25^2 - 1 - 1)/(2*1*1) = 4.25/2 = 2.125
    # acosh(2.125) = ln(2.125 + sqrt(2.125^2 - 1)) = ln(2.125 + 1.875) = ln(4)
    # S = 2*pi/ln(4)
    result = S_isothermal_pipe_to_isothermal_pipe(1.0, 1.0, 1.25, 1.0)
    assert result == pytest.approx(2 * np.pi / np.log(4), rel=1e-12)


def test_unequal_diameters_exact_logarithm():
    # W^2 = 2.5, x = (4*2.5 - 1 - 4)/(2*1*2) = 5/4 = 1.25
    # acosh(1.25) = ln(1.25 + 0.75) = ln(2)
    # S = 2*pi*3/ln(2)
    result = S_isothermal_pipe_to_isothermal_pipe(1.0, 2.0, np.sqrt(2.5), 3.0)
    assert result == pytest.approx(6 * np.pi / np.log(2), rel=1e-12)


def test_argument_equal_to_cosh_one():
    # choose W so that x = cosh(1): W^2 = (2*D1*D2*cosh(1) + D1^2 + D2^2)/4
    # then acosh(x) = 1 and S = 2*pi*L = 2*pi*5
    D1, D2 = 0.3, 0.7
    W = np.sqrt((2 * D1 * D2 * np.cosh(1.0) + D1**2 + D2**2) / 4)
    result = S_isothermal_pipe_to_isothermal_pipe(D1, D2, W, 5.0)
    assert result == pytest.approx(10 * np.pi, rel=1e-12)


def test_integer_inputs():
    # x = (4*2^2 - 1 - 1)/(2*1*1) = 7
    # S = 2*pi*1/acosh(7), acosh(7) = ln(7 + sqrt(48))
    result = S_isothermal_pipe_to_isothermal_pipe(1, 1, 2, 1)
    assert result == pytest.approx(2 * np.pi / np.log(7 + np.sqrt(48)), rel=1e-12)


def test_default_length_is_one():
    # x = 98.75, L = 1, S = 2*pi/acosh(98.75)
    result = S_isothermal_pipe_to_isothermal_pipe(0.1, 0.2, 1.0)
    assert result == pytest.approx(2 * np.pi / np.arccosh(98.75), rel=1e-12)


@pytest.mark.parametrize("L", [0.5, 2.0, 37.0, 1000.0])
def test_proportional_to_length(L):
    # S(L) = L * 2*pi/acosh(98.75)
    result = S_isothermal_pipe_to_isothermal_pipe(0.1, 0.2, 1.0, L)
    assert result == pytest.approx(L * 2 * np.pi / np.arccosh(98.75), rel=1e-12)


def test_symmetric_in_diameters():
    # D1 and D2 enter the equation symmetrically
    a = S_isothermal_pipe_to_isothermal_pipe(0.05, 0.4, 0.9, 3.0)
    b = S_isothermal_pipe_to_isothermal_pipe(0.4, 0.05, 0.9, 3.0)
    assert a == pytest.approx(b, rel=1e-12)


@pytest.mark.parametrize("k", [1e-3, 10.0, 1e3])
def test_geometric_scaling(k):
    # x is dimensionless, so scaling D1, D2, W, L by k scales S by k
    # base: S = 2*pi*1/acosh(98.75)
    result = S_isothermal_pipe_to_isothermal_pipe(0.1 * k, 0.2 * k, 1.0 * k, 1.0 * k)
    assert result == pytest.approx(k * 2 * np.pi / np.arccosh(98.75), rel=1e-11)


def test_large_separation_asymptote():
    # x = (4*1000^2 - 1 - 1)/2 = 1999999; acosh(x) ~ ln(2x) = ln(3999998)
    result = S_isothermal_pipe_to_isothermal_pipe(1.0, 1.0, 1000.0, 1.0)
    assert result == pytest.approx(2 * np.pi / np.log(3999998), rel=1e-10)


def test_decreases_with_separation():
    # x increases with W, so 2*pi/acosh(x) decreases
    values = [S_isothermal_pipe_to_isothermal_pipe(0.1, 0.2, W) for W in (0.16, 0.2, 0.5, 1.0, 10.0)]
    assert np.all(np.diff(values) < 0)


# NOT SETTLED: Touching pipes, W = (D1 + D2)/2, make acosh(1) = 0 and the documented S divide by zero; should the function raise an error, return infinity, or do something else?
