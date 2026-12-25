# This file does NOT verify thermal_load_wh. Its one test is skipped, so a run of it
# is no evidence that the function is correct.
#
# The signature and docstring do not say what PlanningProblem or ThermalResult contain,
# or how to construct them. Without that, no input can be built and no expected value
# calculated without guessing field names and formulas.
#
# To write real tests, I need the definitions of PlanningProblem, ThermalResult and the
# types they contain, including field units. The function body is not needed.

import pytest

from akkudoktoreos.optimization.kernel.simulate import thermal_load_wh


def test_thermal_load_wh_not_verified():
    pytest.skip(
        "thermal_load_wh is unverified: the input type definitions and units were not provided"
    )


# NOT SETTLED: the inputs behind "electricity of all thermal devices per slot" are not defined here, so which fields of PlanningProblem and ThermalResult give each device's electricity, its unit (power or energy) and the slot duration?
# NOT SETTLED: "the whole horizon" does not say what a slot holds if ThermalResult covers only part of it, so should such slots be zero, or can a result never be partial?
