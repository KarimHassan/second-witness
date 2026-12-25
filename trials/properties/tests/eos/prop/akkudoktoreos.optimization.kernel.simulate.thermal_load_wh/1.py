# WARNING: these tests do NOT show that thermal_load_wh computes correct values.
# The signature and docstring do not say how to build a PlanningProblem or a
# ThermalResult (fields, units, shapes), and the implementation was not provided.
# Any numerical test would rest on invented inputs, so the value check is
# reported as SKIPPED. A passing run only confirms the interface.

import inspect

import pytest

from akkudoktoreos.optimization.kernel.simulate import thermal_load_wh


def test_thermal_load_wh_is_callable():
    # The documentation presents it as a function.
    assert callable(thermal_load_wh)


def test_thermal_load_wh_takes_problem_and_result():
    # Taken directly from the documented signature: (problem, result).
    parameters = inspect.signature(thermal_load_wh).parameters
    assert list(parameters) == ["problem", "result"]


def test_thermal_load_wh_values_are_not_verified():
    # Still to be checked once the input types are documented:
    # one value per slot of the whole horizon, summed over all thermal devices, in Wh.
    pytest.skip(
        "NOT VERIFIED: PlanningProblem and ThermalResult are undocumented here, "
        "so no expected values can be derived."
    )


# NOT SETTLED: the fields, units and shapes of PlanningProblem and ThermalResult are not given; which of them hold the horizon, the slot length and each thermal device's electrical power or energy?
