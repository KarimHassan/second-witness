# WARNING: these tests do NOT show that vehicle_value computes correct values.
# The material provided does not say how to build a PlanningProblem with a vehicle
# and value steps, what stored_energy_value calculates, or what the returned columns are.
# Only the visible interface is checked. The behavioural tests are explicitly skipped.

import inspect

import numpy as np
import pytest

from akkudoktoreos.optimization.objective import Objective


def test_vehicle_value_takes_one_vehicle_argument():
    # Documented: vehicle_value(self, vehicle: int), so the parameters are self and vehicle.
    parameters = inspect.signature(Objective.vehicle_value).parameters
    assert list(parameters) == ["self", "vehicle"]


def test_vehicle_value_is_annotated_to_return_an_array():
    # Documented: -> np.ndarray. The annotation may be a type or a postponed string.
    annotation = inspect.signature(Objective.vehicle_value).return_annotation
    assert annotation is np.ndarray or str(annotation).endswith("ndarray")


def test_vehicle_value_has_no_rows_without_active_value_steps():
    pytest.skip(
        "NOT VERIFIED: needs a PlanningProblem with a vehicle without active value steps; "
        "its construction was not provided. Expected: result.shape[0] == 0."
    )


def test_vehicle_value_counts_energy_at_vehicle_deadline():
    pytest.skip(
        "NOT VERIFIED: needs the PlanningProblem constructor and the definition of "
        "stored_energy_value, neither of which was provided."
    )


# NOT SETTLED: the layout of the returned array is not given; what do its rows and columns hold, and in which units (Wh or percent, battery-side or AC, EUR or EUR/Wh)?
# NOT SETTLED: the valuation behind stored_energy_value is not given; is each step's value marginal or cumulative, and is energy counted from empty, minimum SoC or initial SoC?
