# NOTE: These tests are NOT evidence that run_thermal computes correct results.
# Its numerical behaviour is untested. The documentation does not define the layout
# of `data` ("see D_*") or the thermal, electric or operating-table equations,
# so no valid input or expected value can be derived from it without guessing.

import inspect

import pytest

from akkudoktoreos.devices.models.thermal import run_thermal


def test_run_thermal_has_documented_parameters():
    # Checks the interface only: the eight parameters of the given signature, in order.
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


def test_run_thermal_behaviour_is_not_verified():
    # Reported as a skip so that a passing run is not mistaken for verification.
    pytest.skip(
        "run_thermal behaviour NOT verified: the layout of `data` and the model "
        "equations are not documented"
    )


# NOT SETTLED: the contents, order, shapes and units of `data` (D_*), and how temperatures, electric_wh and share follow from them, are not given; what are these definitions and equations?
# NOT SETTLED: "the 1-based slot" may count from the start of the horizon or from start_slot; which is it, and what do the result arrays hold from a failing slot onwards?
