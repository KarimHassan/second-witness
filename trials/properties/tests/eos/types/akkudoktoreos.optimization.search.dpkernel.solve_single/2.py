# NOTE: These tests do NOT show that solve_single is correct. No planning behaviour is tested.
# A call needs `kern`, documented only as "see K_*". The K_* definitions (order, shapes, dtypes,
# units) were not provided, nor was the meaning of the 4 columns of `values` and `chosen`.
# A call built on invented layouts could pass or fail for reasons unrelated to the function.
# To write behavioural tests, supply the K_* documentation and the action-column definitions.

import inspect

import pytest

from akkudoktoreos.optimization.search.dpkernel import solve_single


def test_parameters_match_documented_signature():
    # Interface check only: names and order as given in the documented signature.
    expected = (
        "kern storage batteries pv load price tariff available soc_path plan_grid "
        "plan_discharge plan_pv plan_export plan_vehicle nodes value_end values valid extra "
        "low_wh high_wh deadline penalty_target_wh penalty_per_wh vehicle_value "
        "import_penalty_per_wh soc_start flag_target_wh flag_last reserve_wh "
        "reserve_per_wh chosen"
    ).split()  # 32 names

    assert list(inspect.signature(solve_single).parameters) == expected


def test_planning_behaviour_is_unverified():
    pytest.skip(
        "NOT VERIFIED: returned value, chosen actions, inf for no admissible action, "
        "deadline, full-charge and reserve penalties. The kern layout (K_*) and the "
        "action columns are needed to construct a valid call."
    )


# NOT SETTLED: `kern` is described only as "see K_*"; what are its entries, in what order, with what shapes, dtypes and units?
# NOT SETTLED: what do the 4 columns of `values` (copied to `chosen`) mean, in what units and sign, and how do they enter the slot cost and state-of-charge change?
