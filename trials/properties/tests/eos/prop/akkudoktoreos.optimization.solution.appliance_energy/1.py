# No behavioural tests are written here, so this file is NOT evidence that
# appliance_energy is correct.
#
# The signature and one-line documentation do not say how to build a PlanningTask
# or a Plan: their constructors, the fields holding the appliance's load profile,
# the planned cycle starts, the run in progress and the slot length are all
# unknown. Any expected value would rest on invented field names.
#
# To write real tests, I need the definitions and documentation of PlanningTask,
# Plan and the types they contain (not the body of appliance_energy).

import pytest

from akkudoktoreos.optimization.solution import appliance_energy


def test_appliance_energy_behaviour_is_untested():
    """Report the gap as a skip, so the run cannot be read as a verification."""
    pytest.skip(
        "appliance_energy was not verified: the definitions of PlanningTask and Plan "
        "are needed to construct its inputs."
    )


# NOT SETTLED: a run in progress and a planned cycle may cover the same slot, so should their energies add, or does one take precedence (or is such a plan invalid)?
# NOT SETTLED: "index" is not defined, so does it select an appliance in the task's appliance list, and is that the same ordering the plan uses for its cycles?
