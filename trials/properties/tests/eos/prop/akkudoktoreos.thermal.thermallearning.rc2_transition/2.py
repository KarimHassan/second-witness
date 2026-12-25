# Scope: the documentation gives neither the fields of RoomModel nor the layout of the returned array.
# These tests therefore check only general properties of an exact transition, not numerical correctness.
# A skip means a property could not be checked. Neither a skip nor a pass shows that the values are right.

import inspect

import numpy as np
import pytest

from akkudoktoreos.thermal import thermallearning
from akkudoktoreos.thermal.thermallearning import rc2_transition


def _model():
    # Keep declared defaults; set each required numeric field to an arbitrary positive value of 1.
    cls = thermallearning.RoomModel
    try:
        kwargs = {}
        for name, param in inspect.signature(cls).parameters.items():
            if param.default is not inspect.Parameter.empty:
                continue
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            kwargs[name] = 1 if param.annotation in (int, "int") else 1.0
        return cls(**kwargs)
    except (TypeError, ValueError) as error:
        pytest.skip(f"RoomModel cannot be built from the documented information: {error}")


def _square(seconds):
    result = rc2_transition(_model(), seconds)
    if result.ndim != 2 or result.shape[0] != result.shape[1]:
        pytest.skip("The documentation does not define how to compose a non-square result")
    return result


def test_returns_finite_real_array():
    # The signature promises an ndarray; a transition over a finite time is finite and real.
    result = rc2_transition(_model(), 1.0)
    assert isinstance(result, np.ndarray)
    assert result.size > 0
    assert np.isrealobj(result)
    assert np.all(np.isfinite(result))


def test_duration_changes_transition():
    # A room/mass system evolves over time, so 1 s and 2 s cannot give the same transition.
    model = _model()
    first = rc2_transition(model, 1.0)
    second = rc2_transition(model, 2.0)
    assert first.shape == second.shape
    assert not np.allclose(first, second, rtol=1e-12, atol=1e-12)


def test_same_arguments_give_same_result():
    # An exact transition is determined by the model and the duration.
    model = _model()
    first = rc2_transition(model, 1.5).copy()
    second = rc2_transition(model, 1.5)
    np.testing.assert_allclose(second, first, rtol=1e-12, atol=1e-12)


def test_consecutive_steps_compose():
    # For an exact time-invariant transition: M(1 + 2) = M(2) @ M(1).
    np.testing.assert_allclose(_square(3.0), _square(2.0) @ _square(1.0), rtol=1e-8, atol=1e-10)


def test_square_transition_has_positive_determinant():
    # A continuous linear evolution has det(exp(A*t)) = exp(trace(A)*t) > 0.
    sign, _ = np.linalg.slogdet(_square(1.0))
    assert sign == 1

# NOT SETTLED: the RoomModel parameters are not defined here; what are their names, meanings, units and valid ranges?
# NOT SETTLED: the returned layout is not defined; what are its shape, state order, input order and arrangement of state and input terms?
