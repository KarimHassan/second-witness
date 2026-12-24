import numpy as np
import pytest

from ht.conduction import S_isothermal_pipe_to_isothermal_pipe


def test_documented_example():
    # x = (4*1^2 - 0.1^2 - 0.2^2)/(2*0.1*0.2) = 3.95/0.04 = 98.75
    # S = 2*pi*1/acosh(98.75) = 6.283185307/5.285712946 = 1.188711
    result = S_isothermal_pipe_to_isothermal_pipe(0.1, 0.2, 1, 1)
    assert result == pytest.approx(1.188711034982268, rel=1e-12)


def test_equal_unit_diameters():
    # x = (4*2^2 - 1 - 1)/(2*1*1) = 7
    # acosh(7) = ln(7 + sqrt(48)) = ln(7 + 4*sqrt(3))
    expected = 2 * np.pi / np.log(7 + 4 * np.sqrt(3))
    result = S_isothermal_pipe_to_isothermal_pipe(1.0, 1.0, 2.0, 1.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_unequal_diameters_with_length():
    # x = (4*2^2 - 1^2 - 2^2)/(2*1*2) = 11/4 = 2.75
    # S = 2*pi*3/ln(2.75 + sqrt(2.75^2 - 1))
    expected = 6 * np.pi / np.log(2.75 + np.sqrt(6.5625))
    result = S_isothermal_pipe_to_isothermal_pipe(1.0, 2.0, 2.0, 3.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_equal_diameters_constructed_to_give_pi_times_length():
    # With D1 = D2 = D and W = D*cosh(1): x = 2*cosh(1)^2 - 1 = cosh(2)
    # S = 2*pi*L/2 = pi*L = 4*pi
    result = S_isothermal_pipe_to_isothermal_pipe(0.5, 0.5, 0.5 * np.cosh(1.0), 4.0)
    assert result == pytest.approx(4 * np.pi, rel=1e-12)


def test_unequal_diameters_constructed_from_known_acosh():
    # Choose acosh(x) = 3, so 4*W^2 = D1^2 + D2^2 + 2*D1*D2*cosh(3)
    # S = 2*pi*5/3
    D1, D2 = 0.3, 0.8
    W = np.sqrt(D1**2 + D2**2 + 2 * D1 * D2 * np.cosh(3.0)) / 2
    result = S_isothermal_pipe_to_isothermal_pipe(D1, D2, W, 5.0)
    assert result == pytest.approx(10 * np.pi / 3, rel=1e-12)


def test_default_length_is_one():
    # x = 7, L = 1: S = 2*pi/ln(7 + 4*sqrt(3))
    expected = 2 * np.pi / np.log(7 + 4 * np.sqrt(3))
    result = S_isothermal_pipe_to_isothermal_pipe(1.0, 1.0, 2.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_proportional_to_length():
    # S is linear in L: S(L=25) = 25*S(L=1)
    unit = S_isothermal_pipe_to_isothermal_pipe(0.1, 0.2, 1.0, 1.0)
    long = S_isothermal_pipe_to_isothermal_pipe(0.1, 0.2, 1.0, 25.0)
    assert long == pytest.approx(25 * unit, rel=1e-12)


def test_symmetric_in_diameters():
    # D1 and D2 enter the equation symmetrically
    a = S_isothermal_pipe_to_isothermal_pipe(0.1, 0.7, 1.3, 2.0)
    b = S_isothermal_pipe_to_isothermal_pipe(0.7, 0.1, 1.3, 2.0)
    assert a == pytest.approx(b, rel=1e-12)


def test_cross_section_scale_invariance():
    # x depends only on ratios of D1, D2 and W, so scaling all by 1000 leaves S unchanged
    a = S_isothermal_pipe_to_isothermal_pipe(0.1, 0.2, 1.0, 3.0)
    b = S_isothermal_pipe_to_isothermal_pipe(100.0, 200.0, 1000.0, 3.0)
    assert a == pytest.approx(b, rel=1e-12)


def test_far_separation_asymptote():
    # x = 2*1000^2 - 1 = 1999999; acosh(x) ~ ln(2x) = ln(3999998)
    # the neglected term is of order 1/(4x^2) ~ 6e-14
    expected = 2 * np.pi / np.log(3999998.0)
    result = S_isothermal_pipe_to_isothermal_pipe(1.0, 1.0, 1000.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_nearly_touching_pipes():
    # x = (4*1.001^2 - 2)/2 = 2*1.002001 - 1 = 1.004002
    x = 1.004002
    expected = 2 * np.pi / np.log(x + np.sqrt(x**2 - 1))
    result = S_isothermal_pipe_to_isothermal_pipe(1.0, 1.0, 1.001)
    assert result == pytest.approx(expected, rel=1e-9)


def test_decreases_with_separation():
    # x grows with W, acosh is increasing, so S falls
    values = [S_isothermal_pipe_to_isothermal_pipe(0.1, 0.2, W) for W in (0.2, 0.5, 1.0, 5.0)]
    assert np.all(np.diff(values) < 0)


# LOOKS WRONG: "L can be set to 1 to obtain a dimensionless shape factor", I would expect S/L to be called the dimensionless factor, because setting L = 1 m leaves S in metres (only its numerical value equals S/L).
