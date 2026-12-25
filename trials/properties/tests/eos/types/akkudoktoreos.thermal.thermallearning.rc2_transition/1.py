import copy
import dataclasses

import numpy as np
import pytest

from akkudoktoreos.thermal import thermallearning

rc2_transition = thermallearning.rc2_transition

# Coverage is limited: the documentation gives neither the RoomModel fields nor the
# layout of the returned array, so no numerical value of the transition is verified.
# A passing or skipped run is not evidence that the equations are correct.


def _required_field_names(cls):
    if dataclasses.is_dataclass(cls):
        return [
            f.name
            for f in dataclasses.fields(cls)
            if f.init
            and f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        ]
    fields = getattr(cls, "model_fields", {})
    return [name for name, field in fields.items() if field.is_required()]


def _model():
    cls = thermallearning.RoomModel
    # Required parameters get the neutral positive value 1.0. If the model rejects
    # this, the test is skipped because valid parameters are not documented.
    try:
        return cls(**{name: 1.0 for name in _required_field_names(cls)})
    except (TypeError, ValueError) as error:
        pytest.skip(f"Cannot construct RoomModel from the documentation: {error}")


@pytest.mark.parametrize("seconds", [1.0, 60.0, 900.0, 3600.0])
def test_returns_finite_real_array(seconds):
    result = rc2_transition(_model(), seconds)
    # Signature: the return type is np.ndarray; a temperature transition is real.
    assert isinstance(result, np.ndarray)
    assert result.size > 0
    assert np.isrealobj(result)
    assert np.all(np.isfinite(result))


def test_same_inputs_give_same_transition():
    model = _model()
    first = rc2_transition(model, 900.0).copy()
    second = rc2_transition(model, 900.0)
    # A transition depends only on model and duration: second - first = 0.
    np.testing.assert_allclose(second, first, rtol=1e-12, atol=1e-12)


def test_does_not_mutate_model():
    model = _model()
    before = copy.deepcopy(vars(model)) if hasattr(model, "__dict__") else repr(model)
    rc2_transition(model, 900.0)
    after = vars(model) if hasattr(model, "__dict__") else repr(model)
    # Computing a transition does not change the parameters: after = before.
    assert repr(after) == repr(before)


@pytest.mark.parametrize("first,second", [(0.25, 0.75), (1.0, 2.0), (300.0, 600.0)])
def test_square_transition_composes_exactly(first, second):
    model = _model()
    step_first = rc2_transition(model, first)
    if step_first.ndim != 2 or step_first.shape[0] != step_first.shape[1]:
        pytest.skip("Return layout is undocumented; composition needs a square transition")
    step_second = rc2_transition(model, second)
    combined = rc2_transition(model, first + second)
    # Exact transition with held inputs: M(a+b) = M(b) @ M(a).
    np.testing.assert_allclose(combined, step_second @ step_first, rtol=1e-9, atol=1e-10)


# NOT SETTLED: the returned array's shape and ordering are not stated; which rows and columns hold room, mass, input watts and outdoor temperature, and is it [Ad | Bd] or an augmented matrix?
# NOT SETTLED: RoomModel's parameters, units and network topology are not given; what are its fields, and which differential equations do they define?
