import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const

# NOTE: the documented constant (4.354) disagrees with the laminar,
# constant-heat-flux solution it describes (48/11 = 4.3636...). The two value
# tests below cannot both pass. A failure shows which value the code does not use.


def test_returns_real_finite_scalar():
    Nu = laminar_Q_const()
    assert isinstance(Nu, float)
    assert np.isfinite(Nu)


def test_matches_documented_equation():
    # Documented: Nu = 4.354
    assert laminar_Q_const() == pytest.approx(4.354, rel=1e-12)


def test_matches_analytical_constant_heat_flux_solution():
    # Fully developed laminar pipe flow, uniform wall heat flux:
    # Nu = h*D/k = 48/11 = 4.363636...
    # rel=1e-3 allows rounding to 4.364 or 4.36, but not 4.354
    # (|4.354 - 4.363636| / 4.363636 = 2.2e-3).
    assert laminar_Q_const() == pytest.approx(48.0 / 11.0, rel=1e-3)


def test_exceeds_constant_wall_temperature_value():
    # Uniform wall temperature gives Nu = 3.66; uniform heat flux is higher.
    assert laminar_Q_const() > 3.66


def test_repeated_calls_are_identical():
    # A theoretical constant must not vary between calls.
    assert laminar_Q_const() == laminar_Q_const()


# LOOKS WRONG: Nu = 4.354 is stated, but 48/11 = 4.364 is expected, because that is the analytical uniform-heat-flux result (and it rounds to the 4.36 the Notes mention, whereas 4.354 rounds to 4.35).

# WORDING: "fully thermally and hydraulically developed and flows" should be "fully thermally and hydraulically developed flows".
# WORDING: "Perry`s" should be "Perry's".
