import inspect

import pytest

from akkudoktoreos.optimization.kernel.simulate import thermal_load_wh

# THESE TESTS ARE NOT EVIDENCE THAT THE RETURNED VALUES ARE CORRECT.
# The documentation gives no fields or constructors for PlanningProblem or
# ThermalResult, so valid inputs and expected values cannot be derived from it.
# Guessed attribute names or mocks would only test those guesses.
# To test the values, the definitions of both input types are needed, including
# how device electricity, slot duration and horizon length are represented.


def test_signature_takes_problem_and_result():
    # Stated signature: thermal_load_wh(problem, result), so 2 parameters in this order.
    parameters = inspect.signature(thermal_load_wh).parameters
    assert list(parameters) == ["problem", "result"]


@pytest.mark.skip(reason="NOT VERIFIED: input types are undocumented, so no expected Wh values can be derived")
def test_load_is_total_of_all_thermal_devices_per_slot_over_whole_horizon():
    pass


# NOT SETTLED: the documentation does not say which fields of problem and result hold each thermal device's electricity, or whether they hold power or energy, so how is the per-slot Wh total obtained from them?
