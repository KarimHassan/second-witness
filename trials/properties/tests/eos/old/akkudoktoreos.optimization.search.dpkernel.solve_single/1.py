# No behavioral test of solve_single could be written from the documentation alone.
# THIS FILE IS NOT EVIDENCE THAT THE FUNCTION IS CORRECT: its only test is skipped.
#
# Every call needs inputs that the documentation does not define:
#   - kern: the order, shapes, dtypes and units of its arrays ("see K_*")
#   - values[..., 4] and chosen[..., 4]: the meaning of the four columns
#   - soc_path, available and the plan_* arrays: their axis order and shapes
# Invented layouts could produce failures or passes unrelated to the function,
# and compiled kernels may not check array bounds.
#
# With those definitions, these documented behaviors can be tested by hand calculation:
#   - a slot with no admissible action returns inf
#   - the return value is the cost of the chosen path plus the value of the end state
#   - MANDATORY actions are always tried
#   - no charging from high_wh upward, and low_wh is the lowest usable charge
#   - deadline, full charge and reserve shortfalls are penalized per missing Wh

import pytest

from akkudoktoreos.optimization.search.dpkernel import solve_single


def test_solve_single_behavior_needs_input_layout():
    pytest.skip(
        "Not tested: the layouts of kern, the action columns and the plan arrays "
        "are not documented. Correctness of solve_single is unverified."
    )


# NOT SETTLED: the layout of `kern` is not given; what are the order, shape, dtype, unit and meaning of each K_* array?
# NOT SETTLED: the array layouts are incomplete; what do the four columns of `values` and `chosen` hold, and what are the axis orders of `soc_path`, `available` and the `plan_*` arrays?
