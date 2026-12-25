# WARNING: these tests are NOT evidence that appliance_energy returns correct values.
# Only the signature and a one-line description were provided. They do not say how
# PlanningTask or Plan are built, or where cycle power, duration, start slot, slot
# length and the run in progress are stored. No energy value can be derived without
# guessing those, so the numerical behaviour is left untested and reported as skipped.

import inspect

import pytest

from akkudoktoreos.optimization.solution import appliance_energy


def test_appliance_energy_is_callable():
    assert callable(appliance_energy)


def test_appliance_energy_parameters_match_documented_signature():
    parameters = inspect.signature(appliance_energy).parameters
    # Documented: appliance_energy(task, plan, index)
    assert list(parameters) == ["task", "plan", "index"]


def test_appliance_energy_has_no_documented_defaults():
    parameters = inspect.signature(appliance_energy).parameters
    # The documented signature gives none of the three arguments a default.
    assert all(p.default is inspect.Parameter.empty for p in parameters.values())


def test_appliance_energy_values_per_slot():
    pytest.skip(
        "NOT VERIFIED: energy per slot [Wh] needs the definitions of PlanningTask "
        "and Plan, including cycle power, timing and the run in progress."
    )


# NOT SETTLED: a planned cycle may share slots with a run in progress, so should their energies be added, or does one take precedence?
# NOT SETTLED: how a cycle or remaining run is spread over slots (especially a partly used slot) is unstated, so what energy in Wh belongs in each slot?
