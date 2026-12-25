# These tests are NOT evidence that solve_single computes correct plans or values.
# The documentation does not say how to build `kern` or what the four action columns mean,
# so no call can be made, and no expected value derived, without guessing.
import inspect

import pytest

from akkudoktoreos.optimization.search.dpkernel import solve_single


def test_signature_matches_documentation():
    # This checks the interface only, not behaviour.
    expected = [
        "kern", "storage", "batteries", "pv", "load", "price", "tariff", "available",
        "soc_path", "plan_grid", "plan_discharge", "plan_pv", "plan_export",
        "plan_vehicle", "nodes", "value_end", "values", "valid", "extra", "low_wh",
        "high_wh", "deadline", "penalty_target_wh", "penalty_per_wh", "vehicle_value",
        "import_penalty_per_wh", "soc_start", "flag_target_wh", "flag_last",
        "reserve_wh", "reserve_per_wh", "chosen",
    ]  # 32 names, copied in order from the documented signature
    assert list(inspect.signature(solve_single).parameters) == expected


@pytest.mark.skip(reason="NOT TESTED: the layout of `kern` is undocumented")
def test_slot_without_admissible_action_returns_inf():
    # Documented: with valid == 0 for every action of a slot, the result is inf.
    pass


@pytest.mark.skip(reason="NOT TESTED: `kern` and the action columns are undocumented")
def test_returned_value_is_cost_of_chosen_path():
    # Documented: the result is the cost to go of the path written into `chosen`,
    # starting from the true start state `soc_start`.
    pass


# NOT SETTLED: `kern` is only described as "see K_*"; what are the order, shapes, dtypes and meanings of its arrays, or which public function builds it?
# NOT SETTLED: what do the four columns of `values` and `chosen` hold, and what are the exact shapes and axis order of `available`, `soc_path` and the `plan_*` arrays?
