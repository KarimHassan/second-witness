import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const


def test_returns_finite_float():
    result = laminar_Q_const()
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_matches_documented_value():
    # Documented equation: Nu = 4.354
    assert laminar_Q_const() == pytest.approx(4.354, rel=1e-12)


def test_matches_theoretical_value():
    # Fully developed laminar pipe flow with constant wall heat flux:
    # Nu = 48/11 = 4.363636...
    # This disagrees with the documented 4.354 by about 0.22%, so this test
    # and test_matches_documented_value cannot both pass.
    assert laminar_Q_const() == pytest.approx(48.0 / 11.0, rel=1e-3)


def test_matches_energy_equation_solution():
    # Radius R = 1, velocity shape u = 1 - r^2.
    # Energy equation: (1/r) d/dr(r dT/dr) = 4(1 - r^2)
    # Solution with T(0) = 0: T = r^2 - r^4/4, so dT/dr at the wall = 1
    P = np.polynomial.Polynomial
    r = P([0, 1])
    u = 1 - r**2
    T = r**2 - r**4 / 4
    # Bulk temperature: int(T u r dr) / int(u r dr) = (7/96)/(1/4) = 7/24
    T_bulk = (T * u * r).integ()(1.0) / (u * r).integ()(1.0)
    # Nu = (dT/dr at wall) * D / (T_wall - T_bulk) = 1*2/(3/4 - 7/24) = 48/11
    Nu = T.deriv()(1.0) * 2.0 / (T(1.0) - T_bulk)
    assert laminar_Q_const() == pytest.approx(Nu, rel=1e-3)


def test_repeated_calls_give_same_value():
    assert laminar_Q_const() == laminar_Q_const()


# LOOKS WRONG: Nu = 4.354 is stated as theoretically derived, I would expect 48/11 = 4.3636 (4.364), because that is the analytical solution for fully developed laminar pipe flow with constant heat flux.
# LOOKS WRONG: "Many sources round to 4.36, but [3] does not" presents 4.354 as the unrounded form of 4.36, but 4.354 rounds to 4.35, whereas 48/11 rounds to 4.36.
