import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const


def test_returns_documented_value():
    # Documented equation: Nu = 4.354
    assert laminar_Q_const() == pytest.approx(4.354, rel=1e-12)


def test_matches_analytical_constant_heat_flux_solution():
    # Fully developed laminar pipe flow with uniform wall heat flux:
    # Nu = 48/11 = 4.363636...
    # This conflicts with the documented 4.354 (difference 0.009636),
    # so this test and the documented-value test cannot both pass.
    assert laminar_Q_const() == pytest.approx(48.0 / 11.0, abs=0.005)


def test_returns_finite_float():
    # The signature states that the result is a float
    Nu = laminar_Q_const()
    assert isinstance(Nu, float)
    assert np.isfinite(Nu)


def test_exceeds_constant_wall_temperature_value():
    # Uniform heat flux gives a higher Nu than uniform wall temperature:
    # 48/11 = 4.364 > 3.657
    assert laminar_Q_const() > 3.657


def test_repeated_calls_are_identical():
    # A theoretical constant must not change between calls
    values = np.array([laminar_Q_const() for _ in range(5)])
    assert np.all(values == values[0])


# LOOKS WRONG: Nu = 4.354 is stated, I would expect 48/11 = 4.3636, because that is the analytical result for fully developed laminar pipe flow with constant heat flux.
# LOOKS WRONG: "Many sources round to 4.36, but [3] does not" presents 4.354 as the unrounded value, but 4.354 rounds to 4.35, not 4.36; check the figure against [3] for a transcription error.
