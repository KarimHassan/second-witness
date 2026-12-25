import inspect

import pytest

from akkudoktoreos.optimization.search.actions import slot_scale

# WARNING: these tests are NOT evidence that slot_scale computes correct values.
# The documentation does not say how to build a PlanningProblem or which of its
# fields determine the simulated part of slot 0. No numerical behaviour is run.


def test_slot_scale_signature_takes_only_problem():
    # Given signature: slot_scale(problem) -> one parameter, named "problem".
    # This checks the interface only, not the returned values.
    assert list(inspect.signature(slot_scale).parameters) == ["problem"]


def test_slot_scale_values():
    # Documented but unverified:
    #   result[0] is the simulated part of slot 0 (it may be below 1)
    #   result[1:] == 1, because only slot 0 can be below 1
    pytest.skip(
        "Not verified: PlanningProblem construction and the source of slot 0's "
        "simulated part are not documented."
    )


# NOT SETTLED: which PlanningProblem inputs set the simulated part of slot 0, and how is it calculated (for example, remaining time divided by slot duration)?
# NOT SETTLED: how is a valid PlanningProblem constructed, and does the result have one entry per slot of its planning horizon?
