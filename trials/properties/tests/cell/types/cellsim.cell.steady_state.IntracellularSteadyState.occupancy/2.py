# SCOPE: these tests do NOT verify the numerical value of occupancy().
# The material provided gives neither an occupancy formula nor the interface of
# `prior`. The only documented behaviour tested is that occupancy is taken at the
# FREE intracellular concentration, so other concentration fields must not matter.
# A mock stands in for `prior`, so passing is weak evidence of correctness.
# A skip means the mock could not stand in for `prior`.

from unittest.mock import MagicMock

import pytest

from cellsim.cell.steady_state import IntracellularSteadyState


def make_state(**changes):
    values = dict(
        free_in_M=2e-7,
        total_in_M=5e-6,
        sink_bound_M=4.8e-6,  # 5e-6 total - 2e-7 free = 4.8e-6
        C_out_M=1e-7,
        free_accumulation=2.0,  # 2e-7 / 1e-7 = 2
        total_accumulation=50.0,  # 5e-6 / 1e-7 = 50
        tau_perm_s=10.0,
        residual=0.0,
        inputs_calibrated=True,
        limiting_trust="test",
    )
    values.update(changes)
    return IntracellularSteadyState(**values)


def observe(state, prior):
    """Return the result and every recorded interaction with the mock prior."""
    prior.reset_mock()
    try:
        result = state.occupancy(prior)
    except (TypeError, AttributeError) as exc:
        pytest.skip(f"mock cannot stand in for prior: {exc!r}")
    return repr(result), repr(prior.mock_calls)


@pytest.mark.parametrize(
    "changes",
    [
        # Total raised tenfold: 5e-6 * 10 = 5e-5; free stays 2e-7.
        {"total_in_M": 5e-5},
        # Bound raised tenfold: 4.8e-6 * 10 = 4.8e-5; free stays 2e-7.
        {"sink_bound_M": 4.8e-5},
        # Outside concentration raised tenfold: 1e-7 * 10 = 1e-6.
        {"C_out_M": 1e-6},
        # Total accumulation raised tenfold: 50 * 10 = 500.
        {"total_accumulation": 500.0},
    ],
    ids=["total", "sink_bound", "outside", "total_accumulation"],
)
def test_occupancy_ignores_quantities_other_than_free_concentration(changes):
    prior = MagicMock()
    baseline = observe(make_state(), prior)
    changed = observe(make_state(**changes), prior)
    assert changed == baseline


# NOT SETTLED: `occupancy(prior)` does not define the type or interface of `prior`; which class is it, and which of its members supply the target's binding parameters?
# NOT SETTLED: "Target occupancy" has no formula or stated return scale; which binding model is used, and is the result a fraction from 0 to 1 or a percentage?
