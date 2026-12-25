# WARNING: these tests are NOT evidence that slot_scale computes correct values.
# The documentation does not say how to construct a PlanningProblem, or which of
# its fields determine the simulated part of slot 0. The implementation was not
# shown, and a stand-in object with invented attribute names would be a guess.
# Only the given signature is checked, and the behaviour test is marked skipped.

import inspect

import numpy as np
import pytest

from akkudoktoreos.optimization.search.actions import slot_scale


def test_slot_scale_takes_one_parameter_named_problem():
    # From "def slot_scale(problem: PlanningProblem)": 1 parameter, "problem"
    assert list(inspect.signature(slot_scale).parameters) == ["problem"]


def test_slot_scale_is_annotated_to_return_ndarray():
    # From "-> np.ndarray"; str() covers both class and postponed string annotations
    annotation = inspect.signature(slot_scale).return_annotation
    assert annotation is np.ndarray or "ndarray" in str(annotation)


@pytest.mark.skip(reason="UNTESTED: PlanningProblem construction is not documented")
def test_slot_scale_is_one_after_slot_zero():
    # Still to verify with a real PlanningProblem:
    #   one entry per slot
    #   result[1:] == 1.0       ("below 1 only for slot 0")
    #   result[0] <= 1.0        (a part of a slot cannot exceed the whole slot)
    pass


# NOT SETTLED: The fields of PlanningProblem that define the slots are not given; which fields set the slot count, slot duration and simulation start?
# NOT SETTLED: The simulated part of slot 0 has no formula; is it the remaining time in the slot divided by the slot duration, or is it rounded to some time step?
