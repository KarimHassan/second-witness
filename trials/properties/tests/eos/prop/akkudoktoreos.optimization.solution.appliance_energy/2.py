# NOTE: These tests are NOT evidence that appliance_energy computes correct values.
#
# The signature and docstring do not say how to build a PlanningTask or a Plan:
# no fields, constructors, appliance power profile, slot length, cycle
# representation or run-in-progress representation are given. Any numeric test
# would rest on invented attribute names or behaviour, so none is written.
# The numerical check is marked as skipped so that it cannot be read as a pass.
#
# To write it, the definitions of PlanningTask and Plan (and of the types they
# contain) are needed. The function body is not needed.

import inspect

import pytest

from akkudoktoreos.optimization.solution import appliance_energy


def test_signature_matches_documentation():
    # Checks the interface only: the documented parameters are task, plan, index.
    assert list(inspect.signature(appliance_energy).parameters) == ["task", "plan", "index"]


@pytest.mark.skip(
    reason="Energy values are UNVERIFIED: PlanningTask and Plan definitions were not provided."
)
def test_energy_per_slot_of_planned_cycles_and_run_in_progress():
    pass


# NOT SETTLED: The documentation does not define the inputs that describe cycles, power profiles, slot length or a run in progress; which PlanningTask and Plan fields hold these, and in what units?
# NOT SETTLED: "A run in progress" has no stated time reference; does its remaining energy start in slot 0, and is it derived from elapsed time or from remaining energy?
