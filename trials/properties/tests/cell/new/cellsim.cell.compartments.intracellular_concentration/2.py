import inspect
import itertools
import math
import typing

import numpy as np
import pytest

from cellsim.cell.compartments import intracellular_concentration


def _build(cls):
    """Construct an input object from its own constructor, without assuming field names."""
    params = [
        p
        for p in inspect.signature(cls).parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    hints = typing.get_type_hints(cls.__init__)
    choices = []
    for p in params:
        if hints.get(p.name) is str:
            choices.append(["test"])
        else:
            choices.append([1.0, 0.5, 1e-4, 1e-12])
    error = None
    for values in itertools.product(*choices):
        try:
            return cls(**{p.name: v for p, v in zip(params, values)})
        except (TypeError, ValueError, AssertionError) as exc:
            error = exc
    raise RuntimeError(f"could not construct {cls.__name__}: {error}")


def _call(C_out, t):
    hints = typing.get_type_hints(intracellular_concentration)
    return intracellular_concentration(C_out, t, _build(hints["perm"]), _build(hints["geom"]))


def _half_time():
    """Find the time at which C_in/C_out = 0.5, so tests work on any time scale."""
    high = 1.0
    for _ in range(1000):
        if _call(1.0, high) >= 0.5:
            break
        high *= 2.0
    else:
        pytest.fail("C_in never reached half of C_out")
    for _ in range(1000):
        if _call(1.0, high / 2.0) < 0.5:
            break
        high /= 2.0
    else:
        pytest.fail("C_in does not fall below half of C_out at short times")
    low = high / 2.0
    for _ in range(80):
        mid = 0.5 * (low + high)
        if _call(1.0, mid) < 0.5:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def test_zero_time_gives_zero():
    # C_out * (1 - exp(-0/tau)) = 0.15 * (1 - 1) = 0
    assert _call(0.15, 0.0) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("C_out", [1e-6, 0.15, 2.0])
def test_infinite_time_gives_external_concentration(C_out):
    # C_out * (1 - exp(-inf)) = C_out * (1 - 0) = C_out
    assert _call(C_out, math.inf) == pytest.approx(C_out, rel=1e-12)


def test_zero_external_concentration_gives_zero():
    t = _half_time()
    # 0 * (1 - exp(-t/tau)) = 0
    assert _call(0.0, t) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("multiple", [0.01, 0.1, 0.5, 2.0, 3.0, 5.0, 10.0])
def test_follows_single_exponential_approach(multiple):
    t_half = _half_time()
    # exp(-t_half/tau) = 0.5, so C_in(m*t_half) = C_out * (1 - 0.5**m); C_out = 0.3
    expected = 0.3 * (1.0 - 0.5**multiple)
    assert _call(0.3, multiple * t_half) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("multiple", [0.2, 1.0, 4.0])
def test_proportional_to_external_concentration(multiple):
    t = multiple * _half_time()
    # tau does not depend on C_out, so C_in(3 * 0.1) = 3 * C_in(0.1)
    assert _call(0.3, t) == pytest.approx(3.0 * _call(0.1, t), rel=1e-12)


def test_increases_with_time_and_stays_within_bounds():
    t_half = _half_time()
    # 1 - exp(-t/tau) rises strictly from 0 towards 1 for tau > 0
    values = np.array([_call(0.15, m * t_half) for m in (0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0)])
    assert np.all(np.isfinite(values))
    assert np.all(np.diff(values) > 0)
    assert np.all(values >= 0.0)
    assert np.all(values <= 0.15)


# NOT SETTLED: how τ is calculated from `perm` and `geom` (e.g. V/(P·A), with which volume and which units of P, A and V) is not stated; what is the formula?
