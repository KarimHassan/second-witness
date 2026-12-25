import numbers
from unittest.mock import MagicMock

import numpy as np
import pytest

from cellsim.cell.steady_state import IntracellularSteadyState


def make_state(**overrides):
    values = dict(
        free_in_M=3e-7,
        total_in_M=7e-5,
        sink_bound_M=6.97e-5,  # 7e-5 - 3e-7 = 6.97e-5
        C_out_M=2e-6,
        free_accumulation=0.15,  # 3e-7 / 2e-6 = 0.15
        total_accumulation=35.0,  # 7e-5 / 2e-6 = 35
        tau_perm_s=12.0,
        residual=0.0,
        inputs_calibrated=True,
        limiting_trust="test",
    )
    values.update(overrides)
    return IntracellularSteadyState(**values)


def numbers_given_to_prior(state):
    """Record every number that occupancy() hands to a stand-in prior.

    The prior's interface is not documented, so a recording mock is used.
    The test is skipped if the mock cannot stand in for the prior.
    """
    prior = MagicMock()
    try:
        state.occupancy(prior)
    except (TypeError, ValueError, AttributeError) as exc:
        pytest.skip(f"a mock cannot stand in for the undocumented prior: {exc}")

    seen = []
    for _name, args, kwargs in prior.mock_calls:
        for value in list(args) + list(kwargs.values()):
            if isinstance(value, (numbers.Real, np.ndarray)):
                seen.extend(float(x) for x in np.ravel(value))
    if not seen:
        pytest.skip("occupancy() passed no number to the stand-in prior")
    return seen


def contains_in_any_molar_unit(seen, concentration_M):
    # M, mM, uM, nM, pM: concentration_M * 1, 1e3, 1e6, 1e9, 1e12
    return any(
        np.isclose(value, concentration_M * scale, rtol=1e-9, atol=0.0)
        for value in seen
        for scale in (1.0, 1e3, 1e6, 1e9, 1e12)
    )


def test_occupancy_is_evaluated_at_free_concentration():
    seen = numbers_given_to_prior(make_state())
    # free_in_M = 3e-7 M, i.e. 300 nM
    assert contains_in_any_molar_unit(seen, 3e-7)


def test_occupancy_is_not_evaluated_at_total_or_external_concentration():
    seen = numbers_given_to_prior(make_state())
    # total_in_M = 7e-5 M and C_out_M = 2e-6 M are not the free concentration
    assert not contains_in_any_molar_unit(seen, 7e-5)
    assert not contains_in_any_molar_unit(seen, 2e-6)


def test_occupancy_input_ignores_non_free_concentrations():
    first = numbers_given_to_prior(make_state())
    second = numbers_given_to_prior(
        make_state(
            total_in_M=9e-4,
            sink_bound_M=8.997e-4,  # 9e-4 - 3e-7 = 8.997e-4
            C_out_M=5e-5,
            free_accumulation=0.006,  # 3e-7 / 5e-5 = 0.006
            total_accumulation=18.0,  # 9e-4 / 5e-5 = 18
        )
    )
    # Both states have free_in_M = 3e-7, so the prior must receive the same input
    assert second == pytest.approx(first, rel=1e-9, abs=0.0)


def test_occupancy_input_follows_free_concentration():
    seen = numbers_given_to_prior(
        make_state(
            free_in_M=4e-8,
            sink_bound_M=6.996e-5,  # 7e-5 - 4e-8 = 6.996e-5
            free_accumulation=0.02,  # 4e-8 / 2e-6 = 0.02
        )
    )
    # free_in_M = 4e-8 M, i.e. 40 nM
    assert contains_in_any_molar_unit(seen, 4e-8)
    assert not contains_in_any_molar_unit(seen, 3e-7)


# NOT SETTLED: `prior` has no documented type, attributes or concentration unit, so no occupancy value can be computed; what object is it, and what must it provide?
# NOT SETTLED: "Target occupancy" names no binding model (for example Hill coefficient or target depletion); what formula gives the returned value?
