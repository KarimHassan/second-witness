# NO BEHAVIOURAL VERIFICATION: these tests are not evidence that solve_single is correct.
# They check only its documented interface. No return value or output array is tested.
#
# Calling the function needs `kern` (documented only as "see K_*") and the meaning of
# the four columns of `values` and `chosen`. Neither was provided. A made-up kernel
# would test a guess, including in the "no admissible action returns inf" case.
# To write behavioural tests, supply the K_* definitions, the code or documentation
# that builds `kern`, and the column layouts.

import inspect

import pytest

from akkudoktoreos.optimization.search.dpkernel import solve_single


def test_parameters_match_documented_signature():
    # Names and order are copied from the documented signature.
    expected = (
        "kern storage batteries pv load price tariff available soc_path "
        "plan_grid plan_discharge plan_pv plan_export plan_vehicle nodes "
        "value_end values valid extra low_wh high_wh deadline "
        "penalty_target_wh penalty_per_wh vehicle_value import_penalty_per_wh "
        "soc_start flag_target_wh flag_last reserve_wh reserve_per_wh chosen"
    ).split()

    assert list(inspect.signature(solve_single).parameters) == expected


def test_value_and_chosen_actions_are_not_verified():
    pytest.skip(
        "NOT VERIFIED: the return value and `chosen` cannot be tested without "
        "the K_* kernel layout and the action column definitions."
    )


# LOOKS WRONG: `penalty_per_wh` and `reserve_per_wh` are given in [EUR], but I would expect [EUR/Wh], because each prices a missing Wh and `import_penalty_per_wh` uses [EUR/Wh].

# NOT SETTLED: the contents of `kern` and the four columns of `values` and `chosen` are not defined here; what are the K_* entries, their shapes and dtypes, and the meaning and units of each column?
# NOT SETTLED: the axis order of `available` and `soc_path` is not stated; are they indexed as (storage, slot) or (slot, storage)?
