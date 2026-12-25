import inspect
import math
import typing

import numpy as np
import pytest

from cellsim.cell.compartments import intracellular_concentration


def _build(cls):
    # The constructors are not documented, so every required numeric argument is set to 1.0.
    # No test depends on the resulting value of tau.
    kwargs = {
        name: 1.0
        for name, p in inspect.signature(cls).parameters.items()
        if p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }
    return cls(**kwargs)


def _inputs():
    hints = typing.get_type_hints(intracellular_concentration)
    return _build(hints["perm"]), _build(hints["geom"])


def _fraction(t_s):
    perm, geom = _inputs()
    # With C_out = 1 M the result equals 1 - exp(-t/tau)
    return intracellular_concentration(1.0, t_s, perm, geom)


def _half_time():
    # Solve 1 - exp(-t/tau) = 0.5 numerically, so no formula for tau is assumed
    lo, hi = 0.0, 1e-30
    for _ in range(400):
        if _fraction(hi) >= 0.5:
            break
        lo, hi = hi, hi * 2.0
    else:
        pytest.fail("concentration never reached half of C_out")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _fraction(mid) < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_zero_time_gives_zero():
    # C_out * (1 - exp(0)) = C_out * (1 - 1) = 0
    assert _fraction(0.0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("c_out", [1e-9, 1e-3, 0.15, 2.0])
def test_infinite_time_gives_external_concentration(c_out):
    perm, geom = _inputs()
    # C_out * (1 - exp(-inf)) = C_out * (1 - 0) = C_out
    result = intracellular_concentration(c_out, math.inf, perm, geom)
    assert result == pytest.approx(c_out, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("n", [0.01, 0.5, 1.0, 2.0, 3.0, 10.0])
def test_follows_single_exponential(n):
    t_half = _half_time()
    # exp(-t_half/tau) = 0.5, so at t = n*t_half: 1 - exp(-n*t_half/tau) = 1 - 0.5**n
    expected = 1.0 - 0.5 ** n
    assert _fraction(n * t_half) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("c_out", [1e-9, 1e-3, 0.15, 2.0])
def test_proportional_to_external_concentration(c_out):
    perm, geom = _inputs()
    t_half = _half_time()
    # C_out * (1 - exp(-t_half/tau)) = C_out * 0.5
    result = intracellular_concentration(c_out, t_half, perm, geom)
    assert result == pytest.approx(c_out * 0.5, rel=1e-8, abs=0.0)


def test_rises_monotonically_and_stays_within_bounds():
    t_half = _half_time()
    values = np.array([_fraction(k * t_half) for k in np.linspace(0.0, 20.0, 81)])
    # 1 - exp(-t/tau) increases with t and lies in [0, 1]
    assert np.all(np.diff(values) > 0.0)
    assert np.all(values >= 0.0)
    assert np.all(values <= 1.0)


# NOT SETTLED: τ is used but never defined, so its value is untested; how is it calculated from `perm` and `geom` (which permeability, area, volume and units)?
