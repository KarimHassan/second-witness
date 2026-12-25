# WARNING: A pass here is NOT evidence that vehicle_value returns correct values.
# These tests check only its declared interface. No numerical or "no rows" behaviour
# is tested, because the material provided does not say how to build a PlanningProblem
# with a vehicle, and does not define the array returned by stored_energy_value.

import inspect

import numpy as np  # noqa: F401  (the documented return type is numpy.ndarray)

from akkudoktoreos.optimization.objective import Objective


def test_vehicle_value_takes_one_vehicle_argument():
    # Documented signature: vehicle_value(self, vehicle: int)
    parameters = inspect.signature(Objective.vehicle_value).parameters
    assert list(parameters) == ["self", "vehicle"]


def test_vehicle_value_is_declared_to_return_an_array():
    # Documented return annotation: np.ndarray (it may be stored as a class or a string)
    annotation = inspect.signature(Objective.vehicle_value).return_annotation
    assert "ndarray" in str(annotation)


# NOT SETTLED: the return value is only described as "see stored_energy_value"; what are its rows and columns, units (Wh or %, AC or DC, EUR or EUR/Wh), reference point and calculation?
# NOT SETTLED: the inputs behind "(active) value steps" are not described; how is a PlanningProblem with a vehicle and its value steps built, and what makes a step active?
