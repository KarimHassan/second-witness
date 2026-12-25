# NOT VERIFIED: these tests do not show that appliance_energy() computes correct energies.
# The signature and docstring do not say how to build a PlanningTask or a Plan
# (fields, units, how cycles and a run in progress are represented). The implementation
# was not shown. Building these inputs from invented field names would be guesswork,
# so no numerical behaviour is tested. Only the stated interface is checked.
# With the PlanningTask and Plan definitions, expected per-slot Wh values could be
# derived for planned cycles, a run in progress, both together and several appliances.

import inspect

import pytest

from akkudoktoreos.optimization.solution import appliance_energy


def test_appliance_energy_is_callable():
    assert callable(appliance_energy)


def test_appliance_energy_parameters_match_documented_signature():
    # Documented signature: (task, plan, index) -> three parameters in this order.
    assert list(inspect.signature(appliance_energy).parameters) == ["task", "plan", "index"]


def test_appliance_energy_values_per_slot():
    pytest.skip(
        "NOT VERIFIED: PlanningTask and Plan definitions are needed to test "
        "the energy [Wh] per slot from planned cycles and a run in progress."
    )


# NOT SETTLED: how the energy of a cycle or a run in progress is assigned to slots (power profile, slot duration, partial slots) is not stated; what calculation and units should give each slot's Wh?
# NOT SETTLED: the fields of PlanningTask and Plan and the meaning of index are not described; how are appliances, their planned cycles and a run in progress represented and selected?
