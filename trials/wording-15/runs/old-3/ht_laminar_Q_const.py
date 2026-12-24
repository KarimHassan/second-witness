import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const


def test_returns_finite_float():
    Nu = laminar_Q_const()
    assert isinstance(Nu, float)
    assert np.isfinite(Nu)


def test_matches_documented_constant():
    # Documented equation: Nu = 4.354
    # This checks agreement with the docstring, not physical correctness.
    assert laminar_Q_const() == pytest.approx(4.354, rel=1e-12)


def test_matches_theoretical_solution():
    # Fully developed laminar pipe flow with uniform wall heat flux:
    # Nu = h*D/k = 48/11 = 4.363636...
    # This conflicts with the documented 4.354:
    # 4.363636 - 4.354 = 0.009636, about 0.22% of 48/11.
    assert laminar_Q_const() == pytest.approx(48.0 / 11.0, rel=1e-3)


def test_repeated_calls_give_same_value():
    values = np.array([laminar_Q_const() for _ in range(3)])
    assert np.all(values == values[0])


# LOOKS WRONG: Nu = 4.354 is stated as theoretically derived, but I would expect 48/11 = 4.3636, the analytical result for fully developed laminar flow with uniform heat flux (4.354 may follow the VDI correlation constant, but it is not the exact solution).
# LOOKS WRONG: "Many sources round to 4.36" presents 4.36 as a rounding of 4.354, but 4.354 rounds to 4.35, while 4.36 is the rounding of 48/11.
