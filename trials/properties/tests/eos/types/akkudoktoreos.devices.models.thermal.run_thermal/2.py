# The documentation does not define the layout of `data` (only "see D_*"), the thermal
# equations or the operating table. No valid call can be built from it without guessing,
# so these tests are NOT evidence that run_thermal computes correct results.

import inspect

import pytest

from akkudoktoreos.devices.models.thermal import run_thermal


def test_run_thermal_has_documented_parameters_in_order():
    # Taken directly from the documented signature; checks the interface only.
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
    # Numba-compiled functions keep the Python original in `py_func`.
    function = getattr(run_thermal, "py_func", run_thermal)
    assert list(inspect.signature(function).parameters) == expected


def test_run_thermal_simulation_results_are_unverified():
    # Reported as a skip so that a passing run is not mistaken for a correctness check.
    pytest.skip(
        "Not verified: temperatures, electric_wh, share and the return code. "
        "The layout of data, the model equations and the operating table are not documented."
    )


# NOT SETTLED: the contents, order, shapes and units of `data`, and the equations for temperatures, share and electric energy (including slot duration), are not given; what are they?
# NOT SETTLED: "the 1-based slot" may count from the start of the horizon or from `start_slot`; which is returned when `start_slot` is greater than 0?
