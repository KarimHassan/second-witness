import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const

# Fully developed laminar pipe flow with uniform wall heat flux (R = 1, D = 2):
#   u/u_m = 2(1 - r^2)
#   (1/r) d/dr(r dT/dr) = C u/u_m, with dT/dr(1) = q/k = 1, so C = 2
#   T(r) = r^2 - r^4/4, taking T(0) = 0
#   T_wall = 3/4
#   T_bulk = 4 * integral_0^1 T (1 - r^2) r dr
#          = 4 * (1/4 - 5/24 + 1/32) = 7/24
#   Nu = (q/k) D / (T_wall - T_bulk) = 2 / (11/24) = 48/11 = 4.363636...
# The docstring's 4.354 disagrees with this derivation. The tests follow the
# derivation, so a return value of 4.354 fails.


def test_returns_float():
    assert isinstance(laminar_Q_const(), float)


def test_matches_analytical_solution():
    # 48/11 = 4.363636...; rel=1e-3 accepts the rounded values 4.36 and 4.364
    assert laminar_Q_const() == pytest.approx(48.0 / 11.0, rel=1e-3)


def test_matches_energy_equation_integration():
    Polynomial = np.polynomial.Polynomial
    r = Polynomial([0.0, 1.0])
    velocity = 2.0 * (1.0 - r**2)  # u/u_m
    temperature = r**2 - r**4 / 4.0

    T_wall = temperature(1.0)  # 1 - 1/4 = 3/4
    numerator = (velocity * temperature * r).integ()
    denominator = (velocity * r).integ()
    T_bulk = (numerator(1.0) - numerator(0.0)) / (denominator(1.0) - denominator(0.0))  # 7/24
    Nu = 2.0 / (T_wall - T_bulk)  # 2 / (11/24) = 48/11

    assert laminar_Q_const() == pytest.approx(Nu, rel=1e-3)


# LOOKS WRONG: the equation states Nu = 4.354, but I expect 48/11 = 4.3636, because that is the analytical result for fully developed laminar flow with constant heat flux.
# LOOKS WRONG: the notes say many sources round to 4.36, but 4.354 rounds to 4.35, so the two statements are inconsistent.
# LOOKS WRONG: 4.354 is attributed to [3] for fully developed flow; as I recall, VDI uses it as a term in a combined developing-flow correlation, so check it against the source's fully developed value of 48/11.
