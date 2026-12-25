# WARNING: these tests are NOT evidence that run_thermal is correct.
# They check only its documented interface and never run the simulation.
# `data` is documented only as "see D_*", and those definitions were not provided,
# so a valid input cannot be built without guessing its layout. To test the
# behaviour, supply the D_* definitions (index, meaning, unit and shape of each
# array) and the rules for run share, heat balance and electric energy.

import inspect

import pytest

from akkudoktoreos.devices.models.thermal import run_thermal


def test_run_thermal_is_callable():
    assert callable(run_thermal)


def test_parameters_match_documented_names_and_order():
    # Taken directly from the documented signature.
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


def test_simulated_values_are_not_verified():
    # Reported as a skip so that the gap is visible in the test run.
    pytest.skip(
        "NOT VERIFIED: temperatures, electric_wh, share and the return value are untested "
        "because the layout of `data` (D_*) was not provided."
    )


# NOT SETTLED: the layout of `data` and the rules turning heat_w into share, electric_wh and temperatures are not given; what are each D_* array's meaning, unit and shape, and which equations apply?
# NOT SETTLED: "the 1-based slot" could count from the start of the horizon or from start_slot; which is returned when start_slot > 0?
