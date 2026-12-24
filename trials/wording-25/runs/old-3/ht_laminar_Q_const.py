import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const


def test_returns_documented_value():
    # Documented equation: Nu = 4.354
    assert laminar_Q_const() == pytest.approx(4.354, rel=1e-12)


def test_matches_theoretical_constant_heat_flux_solution():
    # Fully developed laminar pipe flow with uniform wall heat flux:
    # Nu = 48/11 = 4.363636...
    # This conflicts with the documented 4.354, so both tests cannot pass.
    # The docstring calls the value theoretically derived, so it is checked here.
    # rel=2e-4 allows rounding to 4.364, but not 4.354.
    assert laminar_Q_const() == pytest.approx(48.0 / 11.0, rel=2e-4)


def test_returns_finite_float():
    # The signature declares a float; Nu = 4.354 is finite and positive
    result = laminar_Q_const()
    assert isinstance(result, float)
    assert np.isfinite(result)
    assert result > 0.0


def test_repeated_calls_are_identical():
    # A theoretical constant takes no inputs, so every call gives the same value
    results = np.array([laminar_Q_const() for _ in range(5)])
    assert np.all(results == results[0])


# LOOKS WRONG: Nu = 4.354 is stated as theoretically derived, but I expect 48/11 = 4.3636 (4.36 in Bergman et al.), because that is the analytical result for uniform heat flux; 4.354 may be a misprint carried over from a source.
# LOOKS WRONG: the Notes say VDI does not round to 4.36, implying 4.354 is a more precise value, but 4.354 does not round to 4.36 (it rounds to 4.35), so it is a different number and not extra precision.
