import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const


def test_returns_finite_float():
    Nu = laminar_Q_const()
    assert isinstance(Nu, float)
    assert np.isfinite(Nu)


def test_repeated_calls_return_same_value():
    assert laminar_Q_const() == laminar_Q_const()


def test_agrees_with_analytical_solution_to_within_documented_discrepancy():
    # Fully developed laminar pipe flow with constant wall heat flux:
    # Nu = 48/11 = 4.363636...
    # The documented 4.354 differs by 0.009636, a relative 0.00221.
    # rel=0.0025 gives +/-0.010909, which admits both values.
    # This checks the magnitude only, not which constant is correct.
    assert laminar_Q_const() == pytest.approx(48.0 / 11.0, rel=0.0025)


def test_exceeds_constant_wall_temperature_value():
    # The constant wall temperature solution is Nu = 3.66 (to 3 figures);
    # the constant heat flux solution must be larger.
    assert laminar_Q_const() > 3.66


# NOT SETTLED: The documented Nu = 4.354 conflicts with the analytical result 48/11 = 4.3636, and 4.354 does not round to the 4.36 the notes mention; I would expect 48/11 (4.364), so is 4.354 a typo, or does [3] really give it, and which value should be returned?
