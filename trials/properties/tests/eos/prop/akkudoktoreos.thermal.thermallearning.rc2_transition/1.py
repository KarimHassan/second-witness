import inspect

import numpy as np
import pytest

from akkudoktoreos.thermal import thermallearning
from akkudoktoreos.thermal.thermallearning import rc2_transition


def _make_model():
    """Build a RoomModel without assuming its field names: defaults, else one common value."""
    cls = thermallearning.RoomModel
    required = [
        p.name
        for p in inspect.signature(cls).parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    last_error = None
    for value in (1.0, 0.1, 0.01, 1000.0, 1.0e6):
        try:
            return cls(**{name: value for name in required})
        except Exception as error:  # the model may validate its ranges
            last_error = error
    raise last_error


def _split(seconds):
    """Return (A, B) with next_state = A @ [two temperatures] + B @ [two inputs]."""
    result = np.asarray(rc2_transition(_make_model(), float(seconds)), dtype=float)
    # Two states plus two inputs: either [A | B] or the augmented square matrix.
    assert result.shape in ((2, 4), (4, 4))
    return result[:2, :2], result[:2, 2:4]


def _outdoor_and_watt_columns(seconds):
    """Identify the outdoor column without assuming the order of the two inputs."""
    a, b = _split(seconds)
    errors = [np.max(np.abs(a.sum(axis=1) + b[:, j] - 1.0)) for j in (0, 1)]
    outdoor = int(np.argmin(errors))
    return outdoor, 1 - outdoor


def _time_scale():
    """Find a duration with appreciable decay, independent of the model's parameters."""
    seconds = 1.0e-3
    for _ in range(60):
        a, _b = _split(seconds)
        if np.max(a.sum(axis=1)) < 0.5:
            return seconds
        seconds *= 2.0
    pytest.fail("the initial temperatures never decay")


def test_result_is_finite_real_array():
    result = rc2_transition(_make_model(), 3600.0)
    assert isinstance(result, np.ndarray)
    assert np.all(np.isfinite(result))
    assert np.isrealobj(result)


def test_zero_duration_is_identity():
    a, b = _split(0.0)
    # No elapsed time: next state = current state, so A = I.
    np.testing.assert_allclose(a, np.eye(2), atol=1e-12)
    # No elapsed time: inputs transfer no heat, so B = 0.
    np.testing.assert_allclose(b, np.zeros((2, 2)), atol=1e-12)


@pytest.mark.parametrize("fraction", [0.01, 0.3, 1.0, 3.0])
def test_uniform_temperature_without_power_is_equilibrium(fraction):
    seconds = fraction * _time_scale()
    a, b = _split(seconds)
    outdoor, _ = _outdoor_and_watt_columns(seconds)
    temperature = 17.0
    inputs = np.zeros(2)
    inputs[outdoor] = temperature
    next_state = a @ np.array([temperature, temperature]) + b @ inputs
    # No temperature difference and 0 W: no heat flows, so both stay at 17 degC.
    np.testing.assert_allclose(next_state, [17.0, 17.0], rtol=1e-9)


@pytest.mark.parametrize("first, second", [(0.1, 0.1), (0.2, 0.7), (1.0, 2.0)])
def test_exact_transition_composes(first, second):
    tau = _time_scale()
    a1, b1 = _split(first * tau)
    a2, b2 = _split(second * tau)
    a12, b12 = _split((first + second) * tau)
    # x2 = A2 (A1 x0 + B1 u) + B2 u, therefore A12 = A2 A1.
    np.testing.assert_allclose(a12, a2 @ a1, rtol=1e-8, atol=1e-12)
    # From the same expansion, B12 = A2 B1 + B2.
    np.testing.assert_allclose(b12, a2 @ b1 + b2, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("fraction", [0.01, 0.5, 2.0])
def test_temperature_response_is_bounded_and_monotone(fraction):
    seconds = fraction * _time_scale()
    a, b = _split(seconds)
    outdoor, _ = _outdoor_and_watt_columns(seconds)
    # Passive heat exchange: a warmer initial or outdoor temperature cannot cool a node.
    assert np.all(a >= -1e-12)
    assert np.all(b[:, outdoor] >= -1e-12)
    # Each new temperature is a weighted mean, so the weights total 1.
    np.testing.assert_allclose(a.sum(axis=1) + b[:, outdoor], [1.0, 1.0], rtol=1e-9)


def test_longer_duration_changes_transition():
    tau = _time_scale()
    a_short, b_short = _split(0.1 * tau)
    a_long, b_long = _split(tau)
    # More elapsed time means less memory of the initial temperatures.
    assert np.all(a_long.sum(axis=1) <= a_short.sum(axis=1) + 1e-12)
    assert not np.allclose(a_long, a_short)
    assert not np.allclose(b_long, b_short, atol=0.0)


def test_long_duration_forgets_initial_state_and_reaches_outdoor_temperature():
    seconds = 100.0 * _time_scale()
    a, b = _split(seconds)
    outdoor, _ = _outdoor_and_watt_columns(seconds)
    # A lossy thermal network decays to A = 0 as time grows.
    np.testing.assert_allclose(a, np.zeros((2, 2)), atol=1e-10)
    # Weights total 1 and A = 0, so each outdoor coefficient is 1 - 0 = 1.
    np.testing.assert_allclose(b[:, outdoor], [1.0, 1.0], rtol=1e-9)


def test_constant_power_has_finite_nonzero_steady_response():
    tau = _time_scale()
    _, watts = _outdoor_and_watt_columns(tau)
    _, b_late = _split(100.0 * tau)
    _, b_later = _split(200.0 * tau)
    gain = b_late[:, watts]
    assert np.all(np.isfinite(gain))
    assert np.any(np.abs(gain) > 0.0)
    # Losses balance constant power eventually, so doubling a very long time changes nothing.
    np.testing.assert_allclose(b_later[:, watts], gain, rtol=1e-8, atol=0.0)


# NOT SETTLED: the returned array's layout is not stated; is it [A | B] (2x4) or augmented (4x4), and in what state and input order?
# NOT SETTLED: "input watts" has no destination or sign stated; does positive power heat the room node, the mass node, or both?
