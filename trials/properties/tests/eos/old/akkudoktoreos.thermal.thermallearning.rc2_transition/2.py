"""Limited interface checks for rc2_transition.

These tests DO NOT show that the transition is numerically correct. The
documentation gives no RoomModel fields, network equations or array layout,
so no expected value can be derived from it. The behavioural tests are skipped
if RoomModel cannot be built from its own defaults. A pass or a skip must not
be cited as evidence of correctness.
"""

import inspect

import numpy as np
import pytest

from akkudoktoreos.thermal import thermallearning
from akkudoktoreos.thermal.thermallearning import rc2_transition


def _default_model():
    model_class = getattr(thermallearning, "RoomModel", None)
    if model_class is None:
        pytest.skip("RoomModel is not available from the module; behaviour is untested")
    try:
        return model_class()
    except (TypeError, ValueError) as error:
        pytest.skip(f"RoomModel has no usable defaults; behaviour is untested: {error}")


def test_signature_has_documented_parameters():
    # Documented signature: (model, seconds)
    assert list(inspect.signature(rc2_transition).parameters) == ["model", "seconds"]


@pytest.mark.parametrize("seconds", [1.0, 900.0, 3600.0])
def test_returns_finite_real_ndarray(seconds):
    result = rc2_transition(_default_model(), seconds)

    # Documented return type: np.ndarray
    assert isinstance(result, np.ndarray)
    assert result.size > 0
    # A transition over a finite, positive duration has real, finite entries.
    assert np.isrealobj(result)
    assert np.all(np.isfinite(result))


def test_same_inputs_give_same_transition():
    model = _default_model()

    first = rc2_transition(model, 900.0).copy()
    second = rc2_transition(model, 900.0)

    # Same model and duration describe the same transition: second - first = 0
    np.testing.assert_allclose(second, first, rtol=1e-12, atol=1e-12)


# NOT SETTLED: the returned array's shape, state order and input columns are not given; what exactly is each row and column (for example [Ad | Bd] with states [room, mass] and inputs [watts, outdoor °C])?
# NOT SETTLED: RoomModel's parameters, units and heat-flow equations are not given; which resistances and capacitances does it hold, and which node receives the input watts and connects to outdoors?
