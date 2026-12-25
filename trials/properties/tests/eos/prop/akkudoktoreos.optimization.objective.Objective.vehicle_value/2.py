# IMPORTANT: these tests do NOT show that vehicle_value computes correct values.
# Only its declared interface is checked. The material provided does not describe
# how to build a PlanningProblem with vehicle value steps, what stored_energy_value
# calculates, or the layout of the returned array. A behavioural test would have to
# guess all three. The skipped test below keeps that gap visible in the pytest report.

import inspect

import numpy as np
import pytest

from akkudoktoreos.optimization.objective import Objective


def test_vehicle_value_takes_one_vehicle_index():
    # Documented: vehicle_value(self, vehicle), so 1 (self) + 1 (vehicle) = 2 parameters
    parameters = list(inspect.signature(Objective.vehicle_value).parameters)
    assert parameters == ["self", "vehicle"]


def test_vehicle_value_is_declared_to_return_an_array():
    # Documented return type: np.ndarray (may be stored as a string annotation)
    annotation = inspect.signature(Objective.vehicle_value).return_annotation
    assert annotation is np.ndarray or "ndarray" in str(annotation)


@pytest.mark.skip(
    reason="NOT VERIFIED: values, empty result and deadline handling of vehicle_value "
    "need the PlanningProblem definition and the stored_energy_value documentation"
)
def test_vehicle_value_behaviour():
    pass


# NOT SETTLED: "see stored_energy_value" is not accompanied by that definition, so what are the formula, columns and units (Wh basis, EUR sign) of the returned rows?
# NOT SETTLED: "The energy counts at vehicle_deadline" does not say how the deadline affects the result, so which stored energy and value steps apply at a deadline slot compared with the horizon end?
