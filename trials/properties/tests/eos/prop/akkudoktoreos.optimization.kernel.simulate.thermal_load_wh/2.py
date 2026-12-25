# No correctness tests could be written from the information provided. A skipped run
# of this file is NOT evidence that thermal_load_wh is correct.
#
# The signature names PlanningProblem and ThermalResult, but nothing given here says
# how to construct them, which fields hold the thermal devices and their electricity,
# or how long the horizon and its slots are. Building stand-ins would mean inventing
# those fields, and the expected values would rest on the invention.
#
# To write real tests, I need the definitions of PlanningProblem, ThermalResult and
# the types they contain, including field documentation and units. The body of
# thermal_load_wh is not needed.

import pytest

from akkudoktoreos.optimization.kernel.simulate import thermal_load_wh


@pytest.mark.skip(reason="Not verified: the input types and their fields were not documented")
def test_thermal_load_wh_sums_all_thermal_devices_per_slot():
    # Intended check, once the input types are known: for every slot of the horizon,
    # the output equals the sum of the electricity of each thermal device in Wh.
    assert callable(thermal_load_wh)


# NOT SETTLED: the input data is undocumented; which fields of PlanningProblem and ThermalResult give each thermal device's electricity, and is it stored as power [W] or energy per slot [Wh]?
# NOT SETTLED: "whole horizon" does not say how slots without a thermal result are filled; if the result can cover only part of the horizon, should the other slots be zero or something else?
