import pytest

from cellsim.cell.steady_state import IntracellularSteadyState

# No value of occupancy() is checked here, so this file is NOT evidence that the
# method is correct. The outline does not give the type or interface of `prior`
# (attribute or method names, units) or the binding model. Any stand-in object
# or expected number would be a guess, so the test is reported as skipped.


@pytest.mark.skip(
    reason="occupancy() is unverified: the interface of `prior` and the binding "
    "model are not documented"
)
def test_occupancy_uses_free_concentration():
    # Intended check, once `prior` is documented: with free_in_M far from
    # total_in_M, the result matches the occupancy at free_in_M, not total_in_M.
    assert callable(IntracellularSteadyState.occupancy)


# NOT SETTLED: the type of `prior` is not given, so which attributes or methods supply the affinity, and in what concentration unit?
# NOT SETTLED: "target occupancy" has no formula, so is it C/(C+Kd), a Hill form, or something else, and is it a fraction (0-1) or a percentage?
