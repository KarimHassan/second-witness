# WARNING: these tests do NOT show that solve_single computes correct results.
# They never call it. A call needs `kern`, a tuple of constant arrays documented
# only as "see K_*". Its order, shapes and meanings were not provided, nor were
# the meanings of the four action columns. Any call would rest on guesses, so the
# plan, the returned value, the penalties and the `inf` case are all UNTESTED.
# A passing run is evidence only that the function imports and has this interface.

import inspect

from akkudoktoreos.optimization.search.dpkernel import solve_single

# Copied, in order, from the documented signature.
EXPECTED_PARAMETERS = [
    "kern", "storage", "batteries", "pv", "load", "price", "tariff", "available",
    "soc_path", "plan_grid", "plan_discharge", "plan_pv", "plan_export",
    "plan_vehicle", "nodes", "value_end", "values", "valid", "extra", "low_wh",
    "high_wh", "deadline", "penalty_target_wh", "penalty_per_wh", "vehicle_value",
    "import_penalty_per_wh", "soc_start", "flag_target_wh", "flag_last",
    "reserve_wh", "reserve_per_wh", "chosen",
]


def test_solve_single_is_callable():
    assert callable(solve_single)


def test_solve_single_parameters_match_documented_order():
    assert list(inspect.signature(solve_single).parameters) == EXPECTED_PARAMETERS


def test_solve_single_has_no_documented_defaults():
    parameters = inspect.signature(solve_single).parameters.values()
    assert all(p.default is inspect.Parameter.empty for p in parameters)


# NOT SETTLED: `kern` is documented only as "see K_*"; what are the index, shape, unit and meaning of each of its arrays, and how is a valid one built?
# NOT SETTLED: `values` and `chosen` have four columns with no stated meaning; what does each column hold, with what unit and sign?
