import inspect

import numpy as np
import pytest

from akkudoktoreos.optimization.search.actions import slot_scale

# THESE TESTS DO NOT SHOW THAT slot_scale IS CORRECT.
# They check its declared interface only. The documentation does not say how to
# build a PlanningProblem or which of its values set the fraction of slot 0,
# so no numerical behaviour is tested here.


def test_slot_scale_takes_a_single_problem_argument():
    # Documented signature: slot_scale(problem)
    assert list(inspect.signature(slot_scale).parameters) == ["problem"]


def test_slot_scale_is_annotated_to_return_an_ndarray():
    # Documented return type: np.ndarray (a string if annotations are postponed)
    annotation = inspect.signature(slot_scale).return_annotation
    assert annotation in (np.ndarray, "np.ndarray")


def test_slot_scale_values():
    # Still to be checked: one value per slot, 1 for every slot after slot 0,
    # and the correct simulated fraction for slot 0.
    pytest.skip("NOT VERIFIED: PlanningProblem construction and slot-0 formula are not documented")


# NOT SETTLED: slot 0's simulated part has no formula or source values, so which PlanningProblem fields (start time, current time, slot length) determine it, and how?
# NOT SETTLED: PlanningProblem's constructor and slot count are not given, so how is a valid instance built and which field fixes the length of the returned array?
