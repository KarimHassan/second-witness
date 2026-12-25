# NOTE: These tests do NOT show that initial_state is correct. No value is checked.
#
# The documentation gives the signature and return value of initial_state, but not
# how to build a PlanningProblem: its constructor, its battery and vehicle fields,
# or how each storage's starting charge is stored. I could not inspect the source.
# Inventing those names would make the tests rest on guesses, so the value test is
# skipped and reported as such.
#
# To complete it, supply the definition of PlanningProblem and of the battery and
# vehicle types it contains (fields, units and meaning). The test should then use
# at least two batteries and two vehicles, each with a different capacity and
# starting charge, so that wrong units, order or grouping would be detected.

import pytest

from akkudoktoreos.optimization.kernel.simulate import initial_state


def test_initial_state_returns_slot_0_charge_in_wh_batteries_then_vehicles():
    pytest.skip(
        "Correctness NOT verified: the PlanningProblem definition was not provided, "
        f"so no input for {initial_state.__name__} could be built without guessing."
    )


# NOT SETTLED: how each storage's starting charge is given in PlanningProblem (Wh, percent or fraction of which capacity) is not stated; which fields and conversion determine the returned Wh?
