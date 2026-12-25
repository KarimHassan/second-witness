# These tests do NOT show that the simulation is correct.
# The documentation does not define the contents of `data` or any equation for the
# results, so no valid call or expected value can be derived from it without guessing.
# Only the documented interface is checked, and the gap is reported as a skipped test.
import inspect

import pytest

from akkudoktoreos.devices.models.thermal import run_thermal


def test_run_thermal_is_callable():
    # Documented as a function
    assert callable(run_thermal)


def test_run_thermal_parameters_match_documented_signature():
    # Names and order copied from the documented signature
    expected = [
        "data",
        "start_slot",
        "temperature0",
        "previous_share",
        "heat_w",
        "temperatures",
        "electric_wh",
        "share",
    ]
    assert list(inspect.signature(run_thermal).parameters) == expected


def test_run_thermal_simulation_results_are_not_verified():
    pytest.skip(
        "Simulation NOT verified: the layout of `data` and the formulas for "
        "temperatures, electric_wh, share and the return code are not documented."
    )


# NOT SETTLED: the layout of `data` is only given as "see D_*"; what are each array's index, shape, unit and meaning, including the number of temperatures n and the operating table?
# NOT SETTLED: no model is stated for the results; what are the slot duration and the equations giving temperatures, electric_wh and share from heat_w and previous_share, and is the returned 1-based slot counted from slot 0 or from start_slot?
