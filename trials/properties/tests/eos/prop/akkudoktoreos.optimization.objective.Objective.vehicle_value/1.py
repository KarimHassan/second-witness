# INCOMPLETE: these tests do NOT show that Objective.vehicle_value is correct.
# The material provided does not say how to build a PlanningProblem (its fields,
# how a vehicle or its value steps are given) or what stored_energy_value returns.
# I had no way to read the source, and did not invent a constructor.
# Only the interface test runs. The behaviour tests are skipped until
# _objective_with_vehicle() is filled in from the real PlanningProblem definition.

import inspect

import numpy as np
import pytest

from akkudoktoreos.optimization.objective import Objective


def _objective_with_vehicle(value_steps):
    """Return an Objective whose vehicle 0 has the requested kind of value steps.

    value_steps is "none", "inactive" or "active".
    """
    pytest.skip("PlanningProblem construction is not documented in the material provided")


def test_vehicle_value_takes_one_vehicle_argument():
    # Documented signature: vehicle_value(self, vehicle: int) -> np.ndarray
    parameters = inspect.signature(Objective.vehicle_value).parameters
    assert list(parameters) == ["self", "vehicle"]


def test_vehicle_without_value_steps_has_no_rows():
    result = _objective_with_vehicle("none").vehicle_value(0)
    assert isinstance(result, np.ndarray)
    assert len(result) == 0  # documented: no value steps -> 0 rows


def test_vehicle_with_only_inactive_value_steps_has_no_rows():
    result = _objective_with_vehicle("inactive").vehicle_value(0)
    assert isinstance(result, np.ndarray)
    assert len(result) == 0  # documented: no active value steps -> 0 rows


def test_vehicle_with_active_value_steps_has_finite_rows():
    result = _objective_with_vehicle("active").vehicle_value(0)
    assert isinstance(result, np.ndarray)
    assert len(result) > 0  # "No rows without (active) value steps": active steps give rows
    assert np.all(np.isfinite(result))  # ordinary inputs, so every entry is a finite number


# NOT SETTLED: the documentation refers to stored_energy_value without giving it, so what do the rows and columns hold, and in which units and sign?
# NOT SETTLED: how does "the energy counts at vehicle_deadline" change the returned values, for example which prices or losses depend on that slot?
